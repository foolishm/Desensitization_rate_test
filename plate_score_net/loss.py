# -*- coding: utf-8 -*-
"""按张计算的加权二元交叉熵。正样本权重为负正比，上限 100。"""

import torch
import torch.nn.functional as F


_POS_WEIGHT_CAP = 100.0


def _one_image_loss(logits, target):
    """logits、target 形状都是 1×H×W 或 1×1×H×W。没有正样本时权重全是 1。"""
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
