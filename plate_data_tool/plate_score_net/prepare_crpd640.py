# -*- coding: utf-8 -*-
"""删掉现有 train_data，把 datasets 里的 CRPD 做成只含 640 宽的训练集。

比 640 宽的图缩到 640，文件名以 _w640 结尾。不放大。
原图宽不超过 640 的原样放进来，不改名加档位。
更宽的原图不保存。空标签写成空文件，当作负样本。
test 不写入。标签改成 13 列，牌号丢掉。
"""

import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import annotate  # noqa: E402


_ROOT = os.path.dirname(os.path.abspath(__file__))
_DATASETS = os.path.join(os.path.dirname(os.path.dirname(_ROOT)), "datasets")
_DST = os.path.join(_ROOT, "train_data")
_WIDTH = 640
_SPLITS = ("train", "val")


def _read_bgr(path):
    """读出 BGR。中文路径不用 cv2.imread。读失败时返回 None。"""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image


def _write_jpg(path, image):
    """写出 jpg。中文路径不用 cv2.imwrite。"""
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError(path)
    encoded.tofile(path)
    return


def _quads(path):
    """CRPD 一行前 8 个数是四个角点的像素坐标。没有有效行时返回空列表。"""
    quads = []
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) < 8:
                    continue
                try:
                    numbers = [float(parts[index]) for index in range(8)]
                except ValueError:
                    continue
                points = []
                index = 0
                while index < 4:
                    points.append((numbers[index * 2], numbers[index * 2 + 1]))
                    index += 1
                quads.append(points)
    return quads


def _label_text(width, height, quads):
    """13 列标签。没有框时是空字符串，表示这张图没有牌。"""
    lines = annotate.label_lines(width, height, quads)
    text = "\n".join(lines)
    if text:
        text += "\n"
    return text


def _reset_training():
    """删掉旧的 train_data，只留下 train / val 两个空目录。"""
    if os.path.isdir(_DST):
        shutil.rmtree(_DST)
    for split in _SPLITS:
        os.makedirs(os.path.join(_DST, "images", split))
        os.makedirs(os.path.join(_DST, "labels", split))
    return


def _sources():
    """datasets 里每个 images/train 和 images/val。test 不收。"""
    found = []
    if os.path.isdir(_DATASETS):
        for dirpath, dirnames, _filenames in os.walk(_DATASETS):
            dirnames.sort()
            split = os.path.basename(dirpath)
            if split not in _SPLITS:
                continue
            # 只收 images/train、images/val，跳过别的名叫 train 的目录
            if os.path.basename(os.path.dirname(dirpath)) != "images":
                continue
            group = os.path.basename(os.path.dirname(os.path.dirname(dirpath)))
            found.append((split, group, dirpath))
    found.sort()
    return found


def _export_dir(split, group, image_dir, counts):
    """把一个 images 目录写成 640 训练图。"""
    label_dir = os.path.join(os.path.dirname(os.path.dirname(image_dir)), "labels", split)
    names = sorted(os.listdir(image_dir))
    for name in names:
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        image = _read_bgr(os.path.join(image_dir, name))
        if image is None:
            counts["bad"] += 1
            continue
        height, width = image.shape[:2]
        quads = _quads(os.path.join(label_dir, stem + ".txt"))
        text = _label_text(width, height, quads)
        if width > _WIDTH:
            image = annotate.resize_to_width(image, _WIDTH)
            out_stem = "%s_%s_w%d" % (group, stem, _WIDTH)
            counts["w640"] += 1
        else:
            out_stem = "%s_%s" % (group, stem)
            counts["narrow"] += 1
        if not text:
            counts["empty"] += 1
        image_path = os.path.join(_DST, "images", split, out_stem + ".jpg")
        label_path = os.path.join(_DST, "labels", split, out_stem + ".txt")
        _write_jpg(image_path, image)
        with open(label_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        counts[split] += 1
        done = counts["train"] + counts["val"]
        if done % 500 == 0:
            print("wrote %d" % done, flush=True)
    return


def main():
    counts = {"train": 0, "val": 0, "w640": 0, "narrow": 0, "empty": 0, "bad": 0}
    _reset_training()
    sources = _sources()
    print("sources %d" % len(sources), flush=True)
    for split, group, image_dir in sources:
        _export_dir(split, group, image_dir, counts)
    print(
        "train %d  val %d  w640 %d  narrow %d  empty %d  bad %d" % (
            counts["train"], counts["val"], counts["w640"],
            counts["narrow"], counts["empty"], counts["bad"]),
        flush=True)
    return


if __name__ == "__main__":
    main()
