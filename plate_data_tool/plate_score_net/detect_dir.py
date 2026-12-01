# -*- coding: utf-8 -*-
"""给数据集里的图写上车牌框。已有标签按检测结果覆盖。

目录和训练数据一样：images/train、images/val，标签写到 labels 的同一划分。
比 640 宽的图先缩到宽 640 再送进网络，框映回原图。不放大。
权重用 runs/score_640 的 best.pt，没有则用 last.pt。
"""

import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import annotate
from plate_score_net import PlateScoreNet, decode_plates, prepare_input


_ROOT = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR = os.path.join(_ROOT, "runs", "score_640")
_SCORE_WIDTH = 640
_SPLITS = ("train", "val")


def _pending(root, split):
    """一个划分里的图片和标签路径。已有标签也会重写。"""
    image_dir = os.path.join(root, "images", split)
    label_dir = os.path.join(root, "labels", split)
    pairs = []
    if os.path.isdir(image_dir):
        for name in sorted(os.listdir(image_dir)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            label = os.path.join(label_dir, stem + ".txt")
            pairs.append((os.path.join(image_dir, name), label))
    return pairs


def _read_bgr(path):
    """读成 BGR。中文路径不用 cv2.imread。读失败时返回 None。"""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image


def _view(image):
    """宽于 640 时缩到 640。返回画面和相对原图的宽、高比例。"""
    height, width = image.shape[:2]
    view = image
    sx = 1.0
    sy = 1.0
    if width > _SCORE_WIDTH and _SCORE_WIDTH > 0:
        target_h = max(1, int(height * _SCORE_WIDTH / float(width)))
        view = cv2.resize(image, (_SCORE_WIDTH, target_h), interpolation=cv2.INTER_AREA)
        sx = _SCORE_WIDTH / float(width)
        sy = target_h / float(height)
    return view, sx, sy


def _map_box(box, sx, sy, width, height):
    """把缩放画面上的框映回原图。没有面积时返回 None。"""
    x, y, w, h = box
    mapped = None
    if sx > 0.0 and sy > 0.0:
        x0 = int(round(x / sx))
        y0 = int(round(y / sy))
        x1 = int(round((x + w) / sx))
        y1 = int(round((y + h) / sy))
        if x0 < 0:
            x0 = 0
        if y0 < 0:
            y0 = 0
        if x1 > width:
            x1 = width
        if y1 > height:
            y1 = height
        if x1 > x0 and y1 > y0:
            mapped = (x0, y0, x1 - x0, y1 - y0)
    return mapped


def _quad(box):
    """外接矩形的四个角。"""
    x, y, w, h = box
    return ((x, y), (x + w, y), (x + w, y + h), (x, y + h))


def _load_net():
    """读 best.pt，没有则读 last.pt。都没有时 loaded 为 None。"""
    net = PlateScoreNet()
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
        if not isinstance(loaded, dict):
            loaded = {"model": state}
        loaded["path"] = path
    net.eval()
    return net, loaded


def _boxes(net, image, threshold, min_side):
    """原图上的车牌四边形。"""
    height, width = image.shape[:2]
    view, sx, sy = _view(image)
    rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    tensor, scale, content_h, content_w = prepare_input(rgb)
    with torch.no_grad():
        logits = net(tensor)
    plates = decode_plates(logits, threshold, scale, content_w, content_h, min_side)
    quads = []
    for plate in plates:
        mapped = _map_box(plate, sx, sy, width, height)
        if mapped is not None:
            quads.append(_quad(mapped))
    return quads


def _write_split(net, root, split, threshold, min_side, stats):
    """给一个划分里的图写标签。已有文件按这次检测结果覆盖。"""
    pairs = _pending(root, split)
    total = len(pairs)
    index = 0
    labeled = 0
    empty = 0
    for image_path, label_path in pairs:
        index += 1
        image = _read_bgr(image_path)
        # 读失败不写标签，下次还可以再测
        if image is None:
            stats["bad"] += 1
        else:
            height, width = image.shape[:2]
            quads = _boxes(net, image, threshold, min_side)
            text = annotate._label_text(width, height, quads)
            os.makedirs(os.path.dirname(label_path), exist_ok=True)
            with open(label_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            if text:
                labeled += 1
            else:
                empty += 1
        print("\rdetect %s %d/%d" % (split, index, total), end="", flush=True)
    if total:
        print("", flush=True)
    print("%s labeled %d  empty %d  new %d" % (split, labeled, empty, total), flush=True)
    stats["labeled"] += labeled
    stats["empty"] += empty
    return


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else ""
    ready = bool(root) and os.path.isdir(root)
    net = None
    loaded = None
    if not ready:
        print("missing dataset", flush=True)
    else:
        net, loaded = _load_net()
        if loaded is None:
            print("missing weights", flush=True)
        else:
            threshold = float(loaded.get("threshold", 0.5))
            min_side = int(loaded.get("min_short_side", 4))
            print("weights %s" % loaded.get("path"), flush=True)
            print("threshold %.2f  min_side %d" % (threshold, min_side), flush=True)
            print("data %s" % root, flush=True)
            stats = {"labeled": 0, "empty": 0, "bad": 0}
            for split in _SPLITS:
                _write_split(net, root, split, threshold, min_side, stats)
            print(
                "done labeled %d  empty %d  bad %d" % (
                    stats["labeled"], stats["empty"], stats["bad"]),
                flush=True)
    return


if __name__ == "__main__":
    main()
