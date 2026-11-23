# -*- coding: utf-8 -*-
"""分数图过阈值，8 邻域连通域取外接矩形，乘 4 回到网络输入像素。"""

import torch


_STRIDE = 4
_MIN_SHORT_SIDE = 12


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
    """mask 为 bool 的 H×W。返回格子坐标下的 (x, y, w, h) 列表。"""
    height = len(mask)
    width = len(mask[0]) if height else 0
    labels = [[0] * width for _ in range(height)]
    parent = [0]
    next_id = 1
    # 只和扫描顺序上已经走过的邻居合并，避免重复建号
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1))
    for row in range(height):
        for col in range(width):
            # 低于阈值的格子不进任何域
            if not mask[row][col]:
                continue
            friends = []
            for dy, dx in neighbors:
                ny = row + dy
                nx = col + dx
                # 越界或邻居不是高分格子则跳过
                if ny < 0 or nx < 0 or nx >= width or not mask[ny][nx]:
                    continue
                friends.append(labels[ny][nx])
            # 周围还没有高分格子，新开一个域
            if not friends:
                parent.append(next_id)
                labels[row][col] = next_id
                next_id += 1
                continue
            root = _find(parent, friends[0])
            labels[row][col] = root
            for friend in friends[1:]:
                other = _find(parent, friend)
                # 两个邻居属于不同的域时合并
                if other != root:
                    parent[other] = root
    boxes = []
    bounds = {}
    for row in range(height):
        for col in range(width):
            label = labels[row][col]
            # 背景号不统计
            if label == 0:
                continue
            root = _find(parent, label)
            box = bounds.get(root)
            # 这个域的第一格，记下左上角
            if box is None:
                bounds[root] = [col, row, col, row]
            else:
                box[0] = min(box[0], col)
                box[1] = min(box[1], row)
                box[2] = max(box[2], col)
                box[3] = max(box[3], row)
    for left, top, right, bottom in bounds.values():
        boxes.append((left, top, right - left + 1, bottom - top + 1))
    return boxes


def decode_plates(logits, threshold, scale=1.0, content_width=None, content_height=None, min_short_side=None):
    """返回解码帧上的 [(x, y, w, h), ...]。threshold 由验证集选定。

    scale 是网络输入相对解码帧的缩放比。未缩小时为 1。
    content_width / content_height 是补齐到 4 的倍数之前的网络输入宽高。
    min_short_side 缺省是 12。640 这套权重传 4，短边只有大约 6 像素的远牌才不会被丢掉。
    """
    score = torch.sigmoid(logits.detach())
    # 去掉 batch 和通道，得到一张分数图
    if score.dim() == 4:
        score = score[0, 0]
    elif score.dim() == 3:
        score = score[0]
    mask_tensor = (score >= threshold).cpu()
    grid_h, grid_w = mask_tensor.shape
    mask = mask_tensor.tolist()
    limit_w = grid_w * _STRIDE
    limit_h = grid_h * _STRIDE
    # 右下补边不属于原图，框不能伸进补边
    if content_width is not None:
        limit_w = content_width
    if content_height is not None:
        limit_h = content_height
    plates = []
    for gx, gy, gw, gh in _component_boxes(mask):
        x = gx * _STRIDE
        y = gy * _STRIDE
        w = gw * _STRIDE
        h = gh * _STRIDE
        x2 = min(x + w, limit_w)
        y2 = min(y + h, limit_h)
        x = max(0, x)
        y = max(0, y)
        w = x2 - x
        h = y2 - y
        short_side = _MIN_SHORT_SIDE if min_short_side is None else min_short_side
        # 缺省丢掉短边不足 12 的碎域。640 权重把下限降到 4，一格 4 像素的远牌要留下
        if w < short_side or h < short_side:
            continue
        # 输入缩小过时，除回缩放比，坐标回到解码帧
        if scale != 1.0:
            x = int(round(x / scale))
            y = int(round(y / scale))
            w = int(round(w / scale))
            h = int(round(h / scale))
        plates.append((int(x), int(y), int(w), int(h)))
    return plates
