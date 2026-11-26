# -*- coding: utf-8 -*-
"""把 plate_data_tool 已导出的原图，按采集时勾选的宽度再做一份训练数据。

采集窗口确认时已经会写入同样的缩小图。这个脚本用来把已有原图整批补齐。
只缩小、不放大。原图不比目标宽时不另存。已经带 _w宽度 的文件不再缩小。

归一化标签按宽、高各自的比例缩放后数值不变，缩小图沿用同一份 txt。
输出在 plate_score_net/train_data，划分与原来的 train / val 相同。
"""

import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plate_data_tool"))
import annotate  # noqa: E402


_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_ROOT), "plate_data_tool", "dataset")
_DST = os.path.join(_ROOT, "train_data")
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


def _reset_dir(path):
    """清空目录里的文件。目录不存在时创建。不删除子目录。"""
    os.makedirs(path, exist_ok=True)
    for name in os.listdir(path):
        file_path = os.path.join(path, name)
        if os.path.isfile(file_path):
            os.remove(file_path)
    return


def _is_scaled_name(stem):
    """采集时写出的缩小图，文件名以 _w宽度 结尾。不再对它做第二次缩小。"""
    marked = False
    for width in annotate.SCALE_WIDTHS:
        if stem.endswith("_w%d" % width):
            marked = True
    return marked


def _copy_label(src_label, dst_label):
    """标签原样复制。源文件不存在时写成空文件，表示这一帧没有牌。"""
    if os.path.isfile(src_label):
        shutil.copyfile(src_label, dst_label)
    else:
        with open(dst_label, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("")
    return


def _export_split(split):
    """写出一个划分的原图和各档缩小图。返回各档新增张数。"""
    src_images = os.path.join(_SRC, "images", split)
    src_labels = os.path.join(_SRC, "labels", split)
    dst_images = os.path.join(_DST, "images", split)
    dst_labels = os.path.join(_DST, "labels", split)
    _reset_dir(dst_images)
    _reset_dir(dst_labels)
    widths = annotate.load_scale_widths()
    counts = {"orig": 0}
    for width in annotate.SCALE_WIDTHS:
        counts[width] = 0
    names = sorted(os.listdir(src_images))
    for name in names:
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".jpg", ".jpeg", ".png") or _is_scaled_name(stem):
            continue
        src_image = os.path.join(src_images, name)
        src_label = os.path.join(src_labels, stem + ".txt")
        image = _read_bgr(src_image)
        if image is None:
            continue
        shutil.copyfile(src_image, os.path.join(dst_images, stem + ".jpg"))
        _copy_label(src_label, os.path.join(dst_labels, stem + ".txt"))
        counts["orig"] += 1
        for width in widths:
            resized = annotate.resize_to_width(image, width)
            if resized is None:
                continue
            out_stem = "%s_w%d" % (stem, width)
            _write_jpg(os.path.join(dst_images, out_stem + ".jpg"), resized)
            _copy_label(src_label, os.path.join(dst_labels, out_stem + ".txt"))
            counts[width] += 1
    return counts


def main():
    if not os.path.isdir(os.path.join(_SRC, "images", "train")):
        raise SystemExit("找不到标注导出目录：%s" % _SRC)
    print("src %s" % _SRC)
    print("dst %s" % _DST)
    for split in _SPLITS:
        counts = _export_split(split)
        parts = ["orig %d" % counts["orig"]]
        for width in annotate.SCALE_WIDTHS:
            parts.append("w%d %d" % (width, counts[width]))
        print(split + "  " + "  ".join(parts))
    return


if __name__ == "__main__":
    main()
