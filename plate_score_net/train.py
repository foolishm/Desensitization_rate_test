# -*- coding: utf-8 -*-
"""只用 640×360 的图训练一套分数图权重。

训练集和验证集只留宽 640、高 360 的图。文件名带 _w640 但高度不是 360 的不读。
空标签的负样本保留。
权重只在 runs/score_640 里接着训。目录里还没有权重时随机初始化。
不读 runs/score_multi 的 best.pt 或 last.pt。
验证解码的最短边是 4 像素，阈值和这个下限一起写进权重。
标签是 13 列：类别、外接矩形、四个角点。
角点画进步长 4 的格子，损失用 plate_loss。不改网络结构。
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
_IOU = 0.3
_WIDTH = 640
_HEIGHT = 360
_MIN_SHORT_SIDE = 4
_THRESHOLDS = (0.2, 0.35, 0.5, 0.65, 0.8)


def _image_size(path):
    """图片宽和高。读失败时返回 (0, 0)，调用方会丢掉这张。"""
    width = 0
    height = 0
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    # 读不出来就当 0，后面和 640×360 对不上
    if image is not None:
        height = int(image.shape[0])
        width = int(image.shape[1])
    return width, height


def _keep_640(path):
    """只留正好 640×360 的图。文件名带 _w640 但高度不是 360 的也丢掉。"""
    width, height = _image_size(path)
    keep = width == _WIDTH and height == _HEIGHT
    return keep


def _samples(split):
    """一个划分里要参与这次 640 训练的图片和同名标签。标签可以是空文件。"""
    image_dir = os.path.join(_DATASET, "images", split)
    label_dir = os.path.join(_DATASET, "labels", split)
    pairs = []
    for name in sorted(os.listdir(image_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        image_path = os.path.join(image_dir, name)
        if not _keep_640(image_path):
            continue
        pairs.append((image_path, os.path.join(label_dir, stem + ".txt")))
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


def _run_epoch(net, pairs, optimizer, epoch=0):
    """一个 epoch。optimizer 为空时只做验证，不算梯度。训练时刷新已训练帧数。"""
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
            bucket.append(sample)
            if len(bucket) >= _BATCH:
                ready.append(groups.pop(shape))
        for samples in ready:
            images = torch.cat([item[0] for item in samples], dim=0)
            targets = torch.cat([item[1] for item in samples], dim=0)
            metas = [item[2] for item in samples]
            if training:
                optimizer.zero_grad()
                logits = net(images)
                loss = plate_loss(logits, targets)
                loss.backward()
                optimizer.step()
            else:
                with torch.no_grad():
                    logits = net(images)
                    loss = plate_loss(logits, targets)
            total += float(loss.detach()) * images.shape[0]
            seen += images.shape[0]
            # 这一批已经反传，回到本行覆盖已经训练的帧数
            if training:
                text = "epoch %d  trained %d/%d" % (epoch, seen, len(pairs))
                print("\r" + text, end="", flush=True)
            # 训练时不解码。验证时用同一张分数图试几个阈值
            if not training:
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
    mean = total / float(seen) if seen else 0.0
    # 进度一直占着同一行，这一轮结束再换行，汇总才不会贴在进度后面
    if training:
        print("", flush=True)
    return mean, counts, seen


def _best_threshold(counts):
    """验证集上 F1 最高的阈值。召回和精度都是 0 时沿用 0.5。"""
    chosen = 0.5
    best = -1.0
    for threshold in _THRESHOLDS:
        hit, pred_n, gt_n = counts[threshold]
        precision = hit / float(pred_n) if pred_n else 0.0
        recall = hit / float(gt_n) if gt_n else 0.0
        score = 0.0
        if precision + recall > 0.0:
            score = 2.0 * precision * recall / (precision + recall)
        if score > best:
            best = score
            chosen = threshold
    return chosen, best


def _format_counts(counts, threshold):
    """一行验证数字：命中、预测框数、标注框数。"""
    hit, pred_n, gt_n = counts[threshold]
    precision = hit / float(pred_n) if pred_n else 0.0
    recall = hit / float(gt_n) if gt_n else 0.0
    return "thr %.2f  P %.3f  R %.3f  hit %d/%d  pred %d" % (
        threshold, precision, recall, hit, gt_n, pred_n)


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
    random.seed(_SEED)
    torch.manual_seed(_SEED)
    train_pairs = _samples("train")
    val_pairs = _samples("val")
    os.makedirs(_OUT_DIR, exist_ok=True)
    net = PlateScoreNet()
    previous = _load_previous(net)
    params = sum(item.numel() for item in net.parameters())
    optimizer = torch.optim.Adam(net.parameters(), lr=_LR)
    print("data %s" % _DATASET)
    print("train %d  val %d  params %d  device cpu" % (len(train_pairs), len(val_pairs), params))
    log_path = os.path.join(_OUT_DIR, "results.txt")
    best_loss = None
    epoch = 1
    if previous is not None:
        epoch = int(previous.get("epoch") or 0) + 1
        same_split = (
            previous.get("train_count") == len(train_pairs)
            and previous.get("val_count") == len(val_pairs))
        # 图片数量变了，旧验证损失是另一份数据上的，不能拿来决定要不要覆盖 best.pt
        if same_split and previous.get("val_loss") is not None:
            best_loss = float(previous["val_loss"])
        print("resume %s  epoch %d  best_val %s" % (
            previous.get("path"), epoch - 1,
            "%.4f" % best_loss if best_loss is not None else "-"))
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write("resume %s\n" % previous.get("path"))
    end_epoch = epoch + _EPOCHS - 1
    while epoch <= end_epoch:
        train_loss, _, train_seen = _run_epoch(net, train_pairs, optimizer, epoch)
        val_loss, counts, val_seen = _run_epoch(net, val_pairs, None)
        threshold, f1 = _best_threshold(counts)
        line = "epoch %d  train %.4f (%d)  val %.4f (%d)  %s  f1 %.3f" % (
            epoch, train_loss, train_seen, val_loss, val_seen,
            _format_counts(counts, threshold), f1)
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        state = {
            "model": net.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "threshold": threshold,
            "min_short_side": _MIN_SHORT_SIDE,
            "train_count": len(train_pairs),
            "val_count": len(val_pairs),
        }
        torch.save(state, os.path.join(_OUT_DIR, "last.pt"))
        if best_loss is None or val_loss < best_loss:
            best_loss = val_loss
            torch.save(state, os.path.join(_OUT_DIR, "best.pt"))
        epoch += 1
    print("best_val_loss %.4f  saved %s" % (best_loss, _OUT_DIR))
    return


if __name__ == "__main__":
    main()
