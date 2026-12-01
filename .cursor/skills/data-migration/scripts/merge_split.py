# -*- coding: utf-8 -*-
"""把采集目录里还没按比例分过的图缩到 640×360，再并入训练集和验证集。

只处理 plate_data_tool/dataset 里的帧。训练目录里的 CRPD 不动。
不删除整个训练目录，不调用 prepare_crpd640.py，不启动训练。
"""

import argparse
import os
import random
import sys

import cv2
import numpy as np


_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "..", "..", ".."))
_DATASET = os.path.join(_REPO, "plate_data_tool", "dataset")
_TRAIN = os.path.join(_REPO, "plate_data_tool", "plate_score_net", "train_data")
_WIDTH = 640
_HEIGHT = 360
_SPLITS = ("train", "val")
# 重新导出时，旧的 _w640 创建时间会早于新写下的原图和其他宽度
_OLDER_SECONDS = 2.0


def _split_stem(stem):
    """原图名，以及文件名里的宽度档。没有档位时宽度为 0。"""
    base = stem
    width = 0
    mark = stem.rfind("_w")
    # 只认 _w 后面全是数字的档位，避免把普通下划线拆开
    if mark >= 0 and stem[mark + 2 :].isdigit():
        base = stem[:mark]
        width = int(stem[mark + 2 :])
    return base, width


def _read_bgr(path):
    """读出 BGR。中文路径不用 cv2.imread。读失败时返回 None。"""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image


def _write_jpg(path, image):
    """写出 jpg。中文路径不用 cv2.imwrite。"""
    ok = False
    encoded_ok, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    )
    # 编码失败就不写，避免留下空文件
    if encoded_ok:
        encoded.tofile(path)
        ok = True
    return ok


def _write_text(path, text):
    """写出标签。空字符串表示这一帧没有牌。"""
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return


def _read_text(path):
    """读出标签文本。文件不存在时当作没有牌。"""
    text = ""
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    return text


def _resize_to_train(image):
    """缩到宽 640。已经是 640×360 则原样返回。不能用的图返回 None。"""
    resized = None
    height, width = image.shape[:2]
    # 比目标宽才缩小，不放大
    if width > _WIDTH and width > 0:
        target_h = max(1, int(height * _WIDTH / float(width)))
        resized = cv2.resize(
            image, (_WIDTH, target_h), interpolation=cv2.INTER_AREA
        )
    elif width == _WIDTH and height == _HEIGHT:
        resized = image
    # 缩完必须正好是训练要读的 640×360，其他高度训练会丢掉
    if resized is not None:
        out_h, out_w = resized.shape[:2]
        if out_w != _WIDTH or out_h != _HEIGHT:
            resized = None
    return resized


def _dataset_items():
    """采集目录里的原图。同一帧同时在训练和验证里时记为冲突。"""
    found = {}
    conflicts = []
    for split in _SPLITS:
        image_dir = os.path.join(_DATASET, "images", split)
        label_dir = os.path.join(_DATASET, "labels", split)
        # 这一划分还没有目录就跳过
        if not os.path.isdir(image_dir):
            continue
        for name in os.listdir(image_dir):
            stem, ext = os.path.splitext(name)
            # 只认图片，标签文件名与图片主名相同
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            base, width = _split_stem(stem)
            # 采集目录只拿原图，缩小图是训练目录的副本
            if width != 0:
                continue
            item = {
                "base": base,
                "image": os.path.join(image_dir, name),
                "label": _read_text(os.path.join(label_dir, base + ".txt")),
            }
            # 同一帧出现在两个划分，后面不猜该进哪边
            if base in found:
                conflicts.append(base)
            else:
                found[base] = item
    for base in conflicts:
        if base in found:
            del found[base]
    return found, conflicts


def _training_index(bases):
    """这些采集帧在训练目录里的全部副本。"""
    index = {base: [] for base in bases}
    for split in _SPLITS:
        image_dir = os.path.join(_TRAIN, "images", split)
        label_dir = os.path.join(_TRAIN, "labels", split)
        # 划分目录不存在就没有副本
        if not os.path.isdir(image_dir):
            continue
        for name in os.listdir(image_dir):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            base, width = _split_stem(stem)
            # 不是这批采集帧的，例如 CRPD，不纳入
            if base not in index:
                continue
            image_path = os.path.join(image_dir, name)
            index[base].append(
                {
                    "split": split,
                    "width": width,
                    "image": image_path,
                    "label": os.path.join(label_dir, stem + ".txt"),
                    "ctime": os.path.getctime(image_path),
                }
            )
    return index


def _copies_of(records, width):
    """某一宽度档的副本。0 表示不带档位的原图。"""
    chosen = []
    for record in records:
        if record["width"] == width:
            chosen.append(record)
    return chosen


def _classify(items, index):
    """分成已并入、就地刷新、参加本次划分。不写文件。"""
    groups = {
        "skip": [],
        "label_sync": [],
        "refresh": [],
        "new": [],
        "both_splits": [],
    }
    for base in sorted(items):
        records = index.get(base, [])
        w640 = _copies_of(records, _WIDTH)
        splits = []
        for record in w640:
            if record["split"] not in splits:
                splits.append(record["split"])
        extras = []
        for record in records:
            # 原图和其他宽度都不是训练要留的那一份
            if record["width"] != _WIDTH:
                extras.append(record)
        kind = "new"
        # 同一帧的 _w640 同时在训练集和验证集，先停下
        if len(splits) > 1:
            kind = "both_splits"
        elif len(splits) == 1 and not extras:
            kind = "skip"
            # 采集标签改过、训练目录还是旧文本时，只改标签，不换划分
            if _read_text(w640[0]["label"]) != items[base]["label"]:
                kind = "label_sync"
        elif len(splits) == 1 and extras:
            oldest_extra = min(record["ctime"] for record in extras)
            # 旧的 _w640 比这次多写出来的副本更早，说明是覆盖更新
            if w640[0]["ctime"] + _OLDER_SECONDS < oldest_extra:
                kind = "refresh"
        groups[kind].append(base)
    return groups


def _parse_ratio(text):
    """解析训练集:验证集。两边都得是正整数。失败时返回 (0, 0)。"""
    train_parts = 0
    val_parts = 0
    pieces = text.split(":")
    # 只接受「训练:验证」两段
    if len(pieces) == 2 and pieces[0].isdigit() and pieces[1].isdigit():
        train_parts = int(pieces[0])
        val_parts = int(pieces[1])
    if train_parts <= 0 or val_parts <= 0:
        train_parts = 0
        val_parts = 0
    return train_parts, val_parts


def _val_names(names, train_parts, val_parts, rng):
    """这一类里按比例抽出进验证集的文件名。先排序再打乱，结果可重复。"""
    ordered = sorted(names)
    rng.shuffle(ordered)
    count = len(ordered) * val_parts // (train_parts + val_parts)
    return ordered[:count]


def _positive(label):
    """标签里有框就是正样本。空文件是负样本。"""
    return bool(label.strip())


def _scaled(item):
    """读采集图并缩成训练尺寸。失败时图像为 None。"""
    image = _read_bgr(item["image"])
    scaled = None
    # 读不出来就不能缩放，调用方不会删已有文件
    if image is not None:
        scaled = _resize_to_train(image)
    return scaled


def _place(base, label, image, split):
    """写入该划分的 _w640 图片和标签。"""
    stem = "%s_w%d" % (base, _WIDTH)
    image_dir = os.path.join(_TRAIN, "images", split)
    label_dir = os.path.join(_TRAIN, "labels", split)
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)
    ok = _write_jpg(os.path.join(image_dir, stem + ".jpg"), image)
    # 图写成功才写标签，避免只剩一个 txt
    if ok:
        _write_text(os.path.join(label_dir, stem + ".txt"), label)
    return ok


def _delete_record(record):
    """删掉这一份图片和同名标签。"""
    if os.path.isfile(record["image"]):
        os.remove(record["image"])
    if os.path.isfile(record["label"]):
        os.remove(record["label"])
    return


def _delete_others(records, keep_split):
    """删掉除指定划分里 _w640 以外的副本。"""
    for record in records:
        drop = True
        # 留下刚写入的那一份
        if record["split"] == keep_split and record["width"] == _WIDTH:
            drop = False
        if drop:
            _delete_record(record)
    return


def _apply(items, index, groups, train_parts, val_parts, seed):
    """刷新、划分并落盘。返回计数。"""
    counts = {
        "skip": len(groups["skip"]),
        "label_sync": 0,
        "refresh": 0,
        "reject": 0,
        "unread": 0,
        "train_pos": 0,
        "train_neg": 0,
        "val_pos": 0,
        "val_neg": 0,
        "both_splits": len(groups["both_splits"]),
    }
    for base in groups["label_sync"]:
        record = _copies_of(index[base], _WIDTH)[0]
        _write_text(record["label"], items[base]["label"])
        counts["label_sync"] += 1
    for base in groups["refresh"]:
        scaled = _scaled(items[base])
        record = _copies_of(index[base], _WIDTH)[0]
        # 新图缩不成 640×360 时保留原来的 _w640，只去掉多写的宽度
        if scaled is None and _read_bgr(items[base]["image"]) is None:
            counts["unread"] += 1
        elif scaled is None:
            counts["reject"] += 1
            _delete_others(index[base], record["split"])
        else:
            wrote = _place(base, items[base]["label"], scaled, record["split"])
            if wrote:
                _delete_others(index[base], record["split"])
                counts["refresh"] += 1
            else:
                counts["unread"] += 1
    pos = []
    neg = []
    ready = {}
    for base in groups["new"]:
        scaled = _scaled(items[base])
        # 读失败和尺寸不合分别计数，都不进入划分
        if scaled is None and _read_bgr(items[base]["image"]) is None:
            counts["unread"] += 1
        elif scaled is None:
            counts["reject"] += 1
            _delete_others(index.get(base, []), "")
        else:
            ready[base] = scaled
            if _positive(items[base]["label"]):
                pos.append(base)
            else:
                neg.append(base)
    rng = random.Random(seed)
    val_pos = set(_val_names(pos, train_parts, val_parts, rng))
    val_neg = set(_val_names(neg, train_parts, val_parts, rng))
    for base, scaled in ready.items():
        split = "train"
        # 正样本和负样本各自按比例抽出的那部分进验证集
        if base in val_pos or base in val_neg:
            split = "val"
        wrote = _place(base, items[base]["label"], scaled, split)
        if wrote:
            _delete_others(index.get(base, []), split)
            if split == "val" and base in val_pos:
                counts["val_pos"] += 1
            elif split == "val":
                counts["val_neg"] += 1
            elif base in val_pos or _positive(items[base]["label"]):
                counts["train_pos"] += 1
            else:
                counts["train_neg"] += 1
        else:
            counts["unread"] += 1
    return counts


def _print_counts(counts, train_parts, val_parts):
    """打印这次并入的数量。"""
    print("ratio %d:%d" % (train_parts, val_parts))
    print(
        "skip %d  label_sync %d  refresh %d"
        % (counts["skip"], counts["label_sync"], counts["refresh"])
    )
    print(
        "new train pos %d neg %d  val pos %d neg %d"
        % (
            counts["train_pos"],
            counts["train_neg"],
            counts["val_pos"],
            counts["val_neg"],
        )
    )
    print(
        "reject %d  unread %d  both_splits %d"
        % (counts["reject"], counts["unread"], counts["both_splits"])
    )
    return


def main():
    """解析比例并执行。比例不合法时不改文件。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratio", default="9:1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train_parts, val_parts = _parse_ratio(args.ratio)
    # 比例写错就不动训练目录
    if train_parts == 0 or val_parts == 0:
        print("ratio must look like 9:1")
        code = 1
    else:
        items, conflicts = _dataset_items()
        index = _training_index(items)
        groups = _classify(items, index)
        counts = _apply(items, index, groups, train_parts, val_parts, args.seed)
        counts["both_splits"] += len(conflicts)
        _print_counts(counts, train_parts, val_parts)
        code = 0
    return code


if __name__ == "__main__":
    sys.exit(main())
