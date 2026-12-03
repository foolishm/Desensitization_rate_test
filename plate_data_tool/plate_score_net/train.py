# -*- coding: utf-8 -*-
"""只用 640×360 的图训练一套分数图权重。

训练集和验证集里的图都是 640×360。
空标签的负样本保留。
权重只在 runs/score_640 里接着训。目录里还没有权重时随机初始化。
不读 runs/score_multi 的 best.pt 或 last.pt。
验证解码的最短边是 4 像素。每轮只写出 0.7、0.8、0.9 的精度、召回和 F1，并标出 F1 最高的阈值。best.pt 按这一档的 F1 留下，F1 相同才看验证损失。
标签是 13 列：类别、外接矩形、四个角点。
角点画进步长 4 的格子，损失用 plate_loss。不改网络结构。
自己采集的整图损失按网络图张数除以自己采集张数放大，使两组总权重相同。验证不乘这个系数。
"""

import os
import random
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plate_score_net import (
    PlateScoreNet,
    boxes_to_target,
    decode_plates,
    plate_loss,
    prepare_input,
)


_ROOT = os.path.dirname(os.path.abspath(__file__))
_DATASET = os.path.join(_ROOT, "train_data")
_OUT_DIR = os.path.join(_ROOT, "runs", "score_640")
_EPOCHS = 5
_BATCH = 4
_LR = 1e-3
_SEED = 0
# 交并比到 0.7 才算命中。牌心小框和整牌的交并比过不了这条线
_IOU = 0.7
_MIN_SHORT_SIDE = 4


def _epoch_count(text):
    """轮次必须是正整数。不合法时返回 0。"""
    count = 0
    stripped = str(text).strip()
    # 只接受正整数，0、小数和别的文字都不用
    if stripped.isdigit():
        count = int(stripped)
    if count < 1:
        count = 0
    return count


def _train_threads():
    """运算线程：留两个核给界面，最多 6 个。和检测工具的工作线程数一样。"""
    return max(1, min(6, (os.cpu_count() or 2) - 2))


# 同一轮里两档 F1 相同时，留更靠近检测工具出框分数的那一档
_SELECT_THRESHOLD = 0.8
# 只留 0.7、0.8、0.9。0.1 到 0.6 的框几乎都是误检，不再解码
_THRESHOLDS = (0.7, 0.8, 0.9)


def _samples(split, dataset):
    """一个划分里的图片和同名标签。标签可以是空文件。目录不存在时为空。"""
    image_dir = os.path.join(dataset, "images", split)
    label_dir = os.path.join(dataset, "labels", split)
    pairs = []
    if os.path.isdir(image_dir):
        for name in sorted(os.listdir(image_dir)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            pairs.append((
                os.path.join(image_dir, name),
                os.path.join(label_dir, stem + ".txt")))
    return pairs


def _read_rgb(path):
    """读成 RGB。中文路径不用 cv2.imread。"""
    data = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    rgb = None
    if bgr is not None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def _quads(path, width, height, scale):
    """13 列标签里的四个角点，换到网络输入的像素坐标。"""
    quads = []
    if os.path.isfile(path) and width > 0 and height > 0:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                # 类别 + 矩形 4 个数 + 8 个角点坐标
                if len(parts) < 13:
                    continue
                values = [float(item) for item in parts]
                corners = []
                index = 0
                while index < 4:
                    px = values[5 + index * 2] * width * scale
                    py = values[6 + index * 2] * height * scale
                    corners.append((px, py))
                    index += 1
                quads.append(corners)
    return quads


def _aabb(quad):
    """角点的外接矩形，用来和网络解出的正矩形算交并比。"""
    xs = [point[0] for point in quad]
    ys = [point[1] for point in quad]
    left = min(xs)
    top = min(ys)
    return (left, top, max(xs) - left, max(ys) - top)


def _iou(box_a, box_b):
    """两个 (x, y, w, h) 的交并比。没有面积时为 0。"""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    union = aw * ah + bw * bh - inter
    score = 0.0
    if union > 0.0:
        score = inter / union
    return score


def _match(preds, gts):
    """贪心配对。返回对上的标注数、预测数、标注总数。"""
    used = set()
    hit = 0
    for pred in preds:
        best = 0.0
        pick = -1
        index = 0
        while index < len(gts):
            if index not in used:
                score = _iou(pred, gts[index])
                if score > best:
                    best = score
                    pick = index
            index += 1
        if pick >= 0 and best >= _IOU:
            used.add(pick)
            hit += 1
    return hit, len(preds), len(gts)


def _source_stem(path):
    """文件名去掉缩小后缀。own00001_w640 和 own00001 算同一来源。"""
    stem = os.path.splitext(os.path.basename(path))[0]
    mark = stem.rfind("_w")
    # 只去掉宽度后缀，避免把 web 编号里的数字截掉
    if mark >= 0 and stem[mark + 2:].isdigit():
        stem = stem[:mark]
    return stem


def _own_weight(pairs):
    """自己采集的整图系数。网络图更多时，一组自己采集的总权重等于一组网络图。"""
    own = 0
    web = 0
    for image_path, _label_path in pairs:
        stem = _source_stem(image_path)
        if stem.startswith("own"):
            own += 1
        elif stem.startswith("web"):
            web += 1
    weight = 1.0
    # 张数已经不少于网络图时不再放大
    if own > 0 and web > own:
        weight = web / float(own)
    return weight


def _load_one(image_path, label_path):
    """读一张图和它的格子标注。读失败时返回 None。"""
    rgb = _read_rgb(image_path)
    sample = None
    if rgb is not None:
        tensor, scale, content_h, content_w = prepare_input(rgb)
        height, width = rgb.shape[0], rgb.shape[1]
        quads = _quads(label_path, width, height, scale)
        # 标注在送入网络的这张图上。prepare_input 再缩小时，框除回这张图的像素
        gts = []
        for quad in quads:
            box = _aabb(quad)
            if scale != 1.0:
                box = (box[0] / scale, box[1] / scale, box[2] / scale, box[3] / scale)
            gts.append(box)
        logits_h = tensor.shape[-2] // 4
        logits_w = tensor.shape[-1] // 4
        target = boxes_to_target(quads, logits_h, logits_w)
        sample = (tensor, target, (scale, content_w, content_h, gts))
    return sample


def _run_epoch(net, pairs, optimizer, epoch=0, own_weight=1.0):
    """一个 epoch。optimizer 为空时只做验证，不算梯度。训练和验证都在本行刷新已处理帧数。"""
    training = optimizer is not None
    if training:
        net.train()
        random.shuffle(pairs)
    else:
        net.eval()
    total = 0.0
    seen = 0
    counts = {}
    for threshold in _THRESHOLDS:
        counts[threshold] = [0, 0, 0]
    # 只读 640×360。仍按网络输入尺寸组批，补边后的形状不一致时不会被拼进同一批
    groups = {}
    pending = list(pairs)
    pending.append(None)
    for pair in pending:
        ready = []
        if pair is None:
            for shape in list(groups):
                ready.append(groups.pop(shape))
        else:
            sample = _load_one(pair[0], pair[1])
            if sample is None:
                continue
            shape = tuple(sample[0].shape)
            bucket = groups.get(shape)
            if bucket is None:
                bucket = []
                groups[shape] = bucket
            image_weight = 1.0
            # 只在训练时放大自己采集的图。验证仍按每张图 1 次计损失
            if training and _source_stem(pair[0]).startswith("own"):
                image_weight = own_weight
            bucket.append((sample[0], sample[1], sample[2], image_weight))
            if len(bucket) >= _BATCH:
                ready.append(groups.pop(shape))
        for samples in ready:
            images = torch.cat([item[0] for item in samples], dim=0)
            targets = torch.cat([item[1] for item in samples], dim=0)
            metas = [item[2] for item in samples]
            image_weight = [item[3] for item in samples]
            if training:
                optimizer.zero_grad()
                logits = net(images)
                loss = plate_loss(logits, targets, image_weight)
                loss.backward()
                optimizer.step()
            else:
                with torch.no_grad():
                    logits = net(images)
                    loss = plate_loss(logits, targets)
            total += float(loss.detach()) * images.shape[0]
            seen += images.shape[0]
            # 训练在反传后刷新。验证先把这批的几个阈值解码完再刷新
            if training:
                text = "epoch %d  trained %d/%d" % (epoch, seen, len(pairs))
            else:
                item = 0
                while item < images.shape[0]:
                    scale, content_w, content_h, gts = metas[item]
                    one = logits[item:item + 1]
                    for threshold in _THRESHOLDS:
                        plates = decode_plates(
                        one, threshold, scale, content_w, content_h, _MIN_SHORT_SIDE)
                        hit, pred_n, gt_n = _match(plates, gts)
                        bucket = counts[threshold]
                        bucket[0] += hit
                        bucket[1] += pred_n
                        bucket[2] += gt_n
                    item += 1
                text = "epoch %d  val %d/%d" % (epoch, seen, len(pairs))
            print("\r" + text + "\r", end="", flush=True)
    mean = total / float(seen) if seen else 0.0
    return mean, counts, seen


def _prf(hit, pred_n, gt_n):
    """精度、召回、F1。没有预测或没有标注时对应的一项是 0。"""
    precision = hit / float(pred_n) if pred_n else 0.0
    recall = hit / float(gt_n) if gt_n else 0.0
    score = 0.0
    if precision + recall > 0.0:
        score = 2.0 * precision * recall / (precision + recall)
    return precision, recall, score


def _f1_at(counts, threshold):
    """某一个阈值上的 F1。"""
    hit, pred_n, gt_n = counts[threshold]
    _precision, _recall, score = _prf(hit, pred_n, gt_n)
    return score


def _format_counts(counts, threshold):
    """一行验证数字：命中、预测框数、标注框数。"""
    hit, pred_n, gt_n = counts[threshold]
    precision, recall, score = _prf(hit, pred_n, gt_n)
    return "thr %.1f  P %.3f  R %.3f  hit %d/%d  pred %d  f1 %.3f" % (
        threshold, precision, recall, hit, gt_n, pred_n, score)


def _best_f1_threshold(counts):
    """本轮 F1 最高的阈值。打平时留更靠近 0.8 的那一档。"""
    chosen = _SELECT_THRESHOLD
    best = -1.0
    for threshold in _THRESHOLDS:
        score = _f1_at(counts, threshold)
        closer = abs(threshold - _SELECT_THRESHOLD) < abs(chosen - _SELECT_THRESHOLD)
        # 更高的 F1 优先；相同则更靠近 0.8
        if score > best or (score == best and closer):
            best = score
            chosen = threshold
    return chosen, best


def _threshold_lines(counts):
    """每一档一行。F1 最高的那档末尾标 best。"""
    chosen, _best = _best_f1_threshold(counts)
    lines = []
    for threshold in _THRESHOLDS:
        line = _format_counts(counts, threshold)
        # 这一档就是本轮效果最好的阈值
        if threshold == chosen:
            line += "  best"
        lines.append(line)
    return lines


def _load_previous(net):
    """只读 runs/score_640 里的 best.pt，没有再看 last.pt。不读 score_multi。都没有就保持随机初始化。"""
    loaded = None
    path = ""
    for name in ("best.pt", "last.pt"):
        candidate = os.path.join(_OUT_DIR, name)
        if os.path.isfile(candidate):
            path = candidate
            break
    if path:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        state = loaded.get("model", loaded) if isinstance(loaded, dict) else loaded
        net.load_state_dict(state)
        loaded = dict(loaded) if isinstance(loaded, dict) else {"model": state}
        loaded["path"] = path
    return loaded


def main():
    # 网络用多线程算。留两个核给界面，读图不再另开一池和它抢核
    torch.set_num_threads(_train_threads())
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    random.seed(_SEED)
    torch.manual_seed(_SEED)
    dataset = _DATASET
    epochs = _EPOCHS
    # 第一个参数是数据目录，空着就用默认训练集
    if len(sys.argv) > 1 and sys.argv[1].strip():
        dataset = sys.argv[1]
    # 第二个参数是本次训练轮次，不传时仍是默认 5 轮
    if len(sys.argv) > 2:
        epochs = _epoch_count(sys.argv[2])
    train_pairs = []
    val_pairs = []
    # 轮次不合法时不读数据，也不动已有权重
    if epochs > 0:
        train_pairs = _samples("train", dataset)
        val_pairs = _samples("val", dataset)
    else:
        print("bad epochs")
    print("data %s" % dataset)
    # 没有训练图就停，避免空数据把 best.pt 盖掉
    if epochs > 0 and not train_pairs:
        print("no train images")
    # 轮次和训练图都有效才开始，避免空跑把 best.pt 盖掉
    if epochs > 0 and train_pairs:
        os.makedirs(_OUT_DIR, exist_ok=True)
        net = PlateScoreNet()
        previous = _load_previous(net)
        params = sum(item.numel() for item in net.parameters())
        optimizer = torch.optim.Adam(net.parameters(), lr=_LR)
        own_weight = _own_weight(train_pairs)
        print("train %d  val %d  epochs %d  params %d  device cpu  threads %d" % (
            len(train_pairs), len(val_pairs), epochs, params, torch.get_num_threads()))
        print("own_weight %.3f" % own_weight)
        log_path = os.path.join(_OUT_DIR, "results.txt")
        best_f1 = None
        best_loss = None
        # 轮次只在这一次训练里从 1 计，不读权重文件里记下的编号
        epoch = 1
        if previous is not None:
            same_split = (
                previous.get("train_count") == len(train_pairs)
                and previous.get("val_count") == len(val_pairs))
            saved_grid = tuple(previous.get("thresholds") or ())
            resumed_thr = None
            # 图片数量变了，旧 F1 是另一份数据上的，不能拿来决定要不要覆盖 best.pt
            # 文件里的 f1 已是当前这组阈值里的最高值时，直接接着比
            if (
                same_split
                and previous.get("f1") is not None
                and saved_grid == _THRESHOLDS
            ):
                best_f1 = float(previous["f1"])
                resumed_thr = float(previous.get("threshold", _SELECT_THRESHOLD))
                if previous.get("val_loss") is not None:
                    best_loss = float(previous["val_loss"])
            # 旧文件的阈值列表和现在不一致时，先按 0.7、0.8、0.9 算出最高 F1 再接着比
            elif same_split and val_pairs:
                print("score best.pt", flush=True)
                base_loss, base_counts, _base_seen = _run_epoch(net, val_pairs, None, 1)
                resumed_thr, best_f1 = _best_f1_threshold(base_counts)
                if previous.get("val_loss") is not None:
                    best_loss = float(previous["val_loss"])
                else:
                    best_loss = base_loss
            # 数据划分变了时没有可比较的 F1
            if best_f1 is None:
                print("resume %s  best_f1 -" % previous.get("path"))
            else:
                print("resume %s  best_thr %.1f  best_f1 %.3f" % (
                    previous.get("path"), resumed_thr, best_f1))
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write("resume %s\n" % previous.get("path"))
        end_epoch = epoch + epochs - 1
        while epoch <= end_epoch:
            train_loss, _, train_seen = _run_epoch(
                net, train_pairs, optimizer, epoch, own_weight)
            val_loss, counts, val_seen = _run_epoch(net, val_pairs, None, epoch)
            best_thr, f1 = _best_f1_threshold(counts)
            line = "epoch %d  train %.4f (%d)  val %.4f (%d)  best_thr %.1f f1 %.3f" % (
                epoch, train_loss, train_seen, val_loss, val_seen,
                best_thr, f1)
            lines = [line] + _threshold_lines(counts)
            for item in lines:
                print(item, flush=True)
            with open(log_path, "a", encoding="utf-8") as handle:
                for item in lines:
                    handle.write(item + "\n")
            state = {
                "model": net.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "f1": f1,
                "threshold": best_thr,
                "thresholds": list(_THRESHOLDS),
                "min_short_side": _MIN_SHORT_SIDE,
                "train_count": len(train_pairs),
                "val_count": len(val_pairs),
            }
            torch.save(state, os.path.join(_OUT_DIR, "last.pt"))
            # 各阈值里最高的 F1 更高就留下。相同才改用更低的验证损失
            better = best_f1 is None or f1 > best_f1
            if best_f1 is not None and f1 == best_f1 and (best_loss is None or val_loss < best_loss):
                better = True
            if better:
                best_f1 = f1
                best_loss = val_loss
                torch.save(state, os.path.join(_OUT_DIR, "best.pt"))
            epoch += 1
        print("best_f1 %.3f  saved %s" % (best_f1, _OUT_DIR))
    return


if __name__ == "__main__":
    main()
