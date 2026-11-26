# -*- coding: utf-8 -*-
"""自建分数图的 ONNX 推理。不依赖 torch。框坐标在送入本模块的画面上。"""

import cv2
import numpy as np


_LONG_SIDE = 1920
_STRIDE = 4
# 当前 plate_score.onnx 是按宽 640 训的。短边下限由参数页传入
SCORE_INPUT_WIDTH = 640


def _find(parent, node):
    """找到根，并把路径上的节点直接接到根上。"""
    root = node
    while parent[root] != root:
        root = parent[root]
    while parent[node] != root:
        nxt = parent[node]
        parent[node] = root
        node = nxt
    return root


def _component_boxes(mask):
    """mask 为 bool 的 H×W。返回格子坐标下的 (x, y, w, h)。"""
    height = len(mask)
    width = len(mask[0]) if height else 0
    labels = [[0] * width for _ in range(height)]
    parent = [0]
    next_id = 1
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1))
    for row in range(height):
        for col in range(width):
            if not mask[row][col]:
                continue
            friends = []
            for dy, dx in neighbors:
                ny = row + dy
                nx = col + dx
                if ny < 0 or nx < 0 or nx >= width or not mask[ny][nx]:
                    continue
                friends.append(labels[ny][nx])
            if not friends:
                parent.append(next_id)
                labels[row][col] = next_id
                next_id += 1
                continue
            root = _find(parent, friends[0])
            labels[row][col] = root
            for friend in friends[1:]:
                other = _find(parent, friend)
                if other != root:
                    parent[other] = root
    bounds = {}
    for row in range(height):
        for col in range(width):
            label = labels[row][col]
            if label == 0:
                continue
            root = _find(parent, label)
            box = bounds.get(root)
            if box is None:
                bounds[root] = [col, row, col, row]
            else:
                box[0] = min(box[0], col)
                box[1] = min(box[1], row)
                box[2] = max(box[2], col)
                box[3] = max(box[3], row)
    boxes = []
    for left, top, right, bottom in bounds.values():
        boxes.append((left, top, right - left + 1, bottom - top + 1))
    return boxes


def prepare_score(frame_bgr):
    """BGR 画面变成 1×3×H×W。长边超过 1920 才缩小，高宽补到 4 的倍数。

    返回 (blob, scale, content_width, content_height)。
    scale 是网络图相对传入画面的缩放比。
    """
    height, width = frame_bgr.shape[:2]
    scale = 1.0
    image = frame_bgr
    long_side = max(height, width)
    if long_side > _LONG_SIDE:
        scale = _LONG_SIDE / float(long_side)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        height, width = new_h, new_w
    content_h, content_w = height, width
    pad_h = (_STRIDE - height % _STRIDE) % _STRIDE
    pad_w = (_STRIDE - width % _STRIDE) % _STRIDE
    if pad_h or pad_w:
        image = cv2.copyMakeBorder(
            image, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0))
    rgb = image[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    return blob, scale, content_w, content_h


def _tight_grid(score, gx, gy, gw, gh, threshold):
    """连通域里只留高分格子。格子中心才是牌面，外接矩形再收进半个步长。"""
    patch = score[gy:gy + gh, gx:gx + gw]
    core = max(float(threshold), 0.99)
    ys, xs = np.where(patch >= core)
    # 高分核为空时仍用原来的连通域
    if xs.size:
        gx = gx + int(xs.min())
        gy = gy + int(ys.min())
        gw = int(xs.max() - xs.min()) + 1
        gh = int(ys.max() - ys.min()) + 1
    x = gx * _STRIDE
    y = gy * _STRIDE
    w = gw * _STRIDE
    h = gh * _STRIDE
    pad = _STRIDE // 2
    # 格子边比牌边向外扩了半格，收进去才贴住车牌
    if w > _STRIDE and h > _STRIDE:
        x += pad
        y += pad
        w -= _STRIDE
        h -= _STRIDE
    return x, y, w, h


def boxes_from_logits(logits, threshold, scale, content_width, content_height, min_short_side):
    """分数图还原成传入画面上的 (x, y, w, h)。短边小于 min_short_side 的框丢掉。"""
    # 裁剪后再做 sigmoid，避免很大的负数把 exp 溢出
    clipped = np.clip(logits[0, 0], -50.0, 50.0)
    score = 1.0 / (1.0 + np.exp(-clipped))
    mask = (score >= float(threshold)).tolist()
    boxes = []
    for gx, gy, gw, gh in _component_boxes(mask):
        x, y, w, h = _tight_grid(score, gx, gy, gw, gh, threshold)
        x2 = min(x + w, content_width)
        y2 = min(y + h, content_height)
        x = max(0, x)
        y = max(0, y)
        w = x2 - x
        h = y2 - y
        if w <= 0 or h <= 0:
            continue
        # 下限是网络输入上的像素，要在除回缩放比之前判断
        if w < min_short_side or h < min_short_side:
            continue
        if scale != 1.0:
            x = x / scale
            y = y / scale
            w = w / scale
            h = h / scale
        boxes.append((x, y, w, h))
    return boxes
