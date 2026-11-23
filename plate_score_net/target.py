# -*- coding: utf-8 -*-
"""把车牌框画到步长 4 的格子上。格子中心落在框内则为正样本。"""

import torch


_STRIDE = 4


def _mark_quad(target, corners, center_x, center_y):
    """四个角围成的区域里，格子中心标成 1。"""
    yy = center_y.view(-1, 1).float()
    xx = center_x.view(1, -1).float()
    crosses = []
    count = len(corners)
    index = 0
    while index < count:
        x1, y1 = corners[index]
        x2, y2 = corners[(index + 1) % count]
        cross = (x2 - x1) * (yy - y1) - (y2 - y1) * (xx - x1)
        crosses.append(cross)
        index += 1
    stacked = torch.stack(crosses, dim=0)
    # 凸四边形内的点，相对每条边的叉积同号
    inside = (stacked >= 0).all(dim=0) | (stacked <= 0).all(dim=0)
    target[0, 0][inside] = 1.0
    return


def boxes_to_target(boxes, grid_height, grid_width):
    """boxes 为 (x, y, w, h) 或四个角点。返回 1×1×grid_height×grid_width。"""
    target = torch.zeros(1, 1, grid_height, grid_width)
    row = torch.arange(grid_height)
    col = torch.arange(grid_width)
    # 格子 (i, j) 盖住原图 [4j, 4j+4) × [4i, 4i+4)，中心取 4j+2、4i+2
    center_y = row * _STRIDE + _STRIDE // 2
    center_x = col * _STRIDE + _STRIDE // 2
    for box in boxes:
        # 四个角点是可倾斜的矩形
        if len(box) == 4 and isinstance(box[0], (list, tuple)):
            _mark_quad(target, box, center_x, center_y)
        else:
            x, y, w, h = box
            # 宽或高不是正数的正矩形不参与标注
            if w > 0 and h > 0:
                inside_y = (center_y >= y) & (center_y < y + h)
                inside_x = (center_x >= x) & (center_x < x + w)
                target[0, 0][inside_y[:, None] & inside_x[None, :]] = 1.0
    return target
