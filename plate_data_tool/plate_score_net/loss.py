# -*- coding: utf-8 -*-
"""按张计算的加权二元交叉熵。正样本权重为负正比，上限 100。

高于出框阈值、又不贴着车牌的格子用同一个上限，避免水印被路面格子冲掉。
"""

import torch
import torch.nn.functional as F


_POS_WEIGHT_CAP = 100.0
# 分数到了这个值，检测才会出框
_HARD_NEG_THRESHOLD = 0.8


def _near_plate(positive):
    """正样本向外扩一格。紧贴车牌的负样本留在这里面。"""
    mask = positive.float()
    squeezed = False
    # max_pool 要 NCHW。单张图进来是 1×H×W
    if mask.dim() == 3:
        mask = mask.unsqueeze(0)
        squeezed = True
    near = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1) > 0.5
    if squeezed:
        near = near.squeeze(0)
    return near


def _one_image_loss(logits, target):
    """logits、target 形状都是 1×H×W 或 1×1×H×W。没有正样本时，只有高分格子被加重。"""
    positive = target > 0.5
    n_pos = int(positive.sum().item())
    weight = torch.ones_like(target)
    # 有车牌时放大牌内格子，避免被路面格子淹没
    if n_pos > 0:
        n_neg = int(target.numel()) - n_pos
        pos_weight = n_neg / float(n_pos)
        # 上限 100，一块很小的牌不会把整张损失占满
        if pos_weight > _POS_WEIGHT_CAP:
            pos_weight = _POS_WEIGHT_CAP
        weight = torch.where(positive, weight.new_tensor(pos_weight), weight)
    # 已经会出框、又不是车牌的格子，按认错一块牌加权
    hard = logits.detach().sigmoid() >= _HARD_NEG_THRESHOLD
    hard = hard & ~positive
    # 空图没有车牌，高分格子都加重。有牌时紧贴牌边的格子仍是 1
    if n_pos > 0:
        hard = hard & ~_near_plate(positive)
    weight = torch.where(hard, weight.new_tensor(_POS_WEIGHT_CAP), weight)
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    loss = (raw * weight).sum() / weight.sum()
    return loss


def plate_loss(logits, target):
    """logits、target 为 N×1×H×W。每张图单独加权，再对图像取平均。"""
    # 单张未带 batch 维时补上，方便和 forward 的输出对齐
    if logits.dim() == 3:
        logits = logits.unsqueeze(0)
        target = target.unsqueeze(0)
    total = logits.new_zeros(())
    count = logits.shape[0]
    for index in range(count):
        total = total + _one_image_loss(logits[index], target[index])
    loss = total / count
    return loss
