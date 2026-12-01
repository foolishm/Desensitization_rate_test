# -*- coding: utf-8 -*-
"""确认一帧时，只写出勾选过的缩小图，并且不放大。"""

import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate


def _frame(width, height):
    image = np.zeros((height, width, 3), np.uint8)
    image[:, :] = (30, 80, 140)
    return image


def _box():
    return [((10, 10), (110, 10), (110, 40), (10, 40))]


def main():
    ok = True
    root = tempfile.mkdtemp(prefix="plate_scales_")
    dataset = os.path.join(root, "dataset")
    train = os.path.join(root, "train")
    try:
        wide = _frame(1280, 720)
        written = annotate.export_frame(
            "train", "sample_000001", wide, _box(), [640], dataset, train)
        ok = ok and os.path.isfile(written)
        scaled = os.path.join(train, "images", "train", "sample_000001_w640.jpg")
        label = os.path.join(train, "labels", "train", "sample_000001_w640.txt")
        original = os.path.join(train, "images", "train", "sample_000001.jpg")
        ok = ok and os.path.isfile(scaled) and os.path.isfile(label) and not os.path.isfile(original)
        data = np.fromfile(scaled, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        ok = ok and image is not None and image.shape[1] == 640 and image.shape[0] == 360
        # 720P 不放大到 1920，宽已经是 1280 时也不另存一份
        wider = os.path.join(train, "images", "train", "sample_000001_w1920.jpg")
        same = os.path.join(train, "images", "train", "sample_000001_w1280.jpg")
        annotate.export_frame(
            "train", "sample_000001", wide, _box(), [640, 1280, 1920], dataset, train)
        ok = ok and os.path.isfile(scaled) and not os.path.isfile(wider) and not os.path.isfile(same)
        ok = ok and 2560 not in annotate.SCALE_WIDTHS and 3840 not in annotate.SCALE_WIDTHS
        # 比目标窄的图不另存
        narrow = annotate.export_frame(
            "train", "tiny_000001", _frame(320, 180), [], [640, 1280], dataset, train)
        tiny_scaled = os.path.join(train, "images", "train", "tiny_000001_w640.jpg")
        ok = ok and os.path.isfile(narrow) and not os.path.isfile(tiny_scaled)
        # 取消勾选后，这一帧已有的缩小图删掉
        annotate.export_frame("train", "sample_000001", wide, _box(), [], dataset, train)
        ok = ok and not os.path.isfile(scaled)
        ok = ok and not os.path.isfile(original)
        # 换到验证集时，训练集里的原图和缩小图一起删
        annotate.export_frame("val", "sample_000001", wide, _box(), [640], dataset, train)
        train_left = os.path.join(train, "images", "train", "sample_000001.jpg")
        val_scaled = os.path.join(train, "images", "val", "sample_000001_w640.jpg")
        val_original = os.path.join(train, "images", "val", "sample_000001.jpg")
        ok = ok and not os.path.isfile(train_left) and os.path.isfile(val_scaled)
        ok = ok and not os.path.isfile(val_original)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
