# -*- coding: utf-8 -*-
"""按张计算的加权二元交叉熵。正样本权重为负正比，上限 100。

牌内低于出框阈值的格子，以及高于出框阈值又不贴着车牌的格子，权重都是 200。
"""

import torch
import torch.nn.functional as F


_POS_WEIGHT_CAP = 100.0
# 分数到了这个值，检测才会出框
_HARD_NEG_THRESHOLD = 0.8
# 站错出框阈值的格子：牌内过低，或牌外已经会出框。牌边外侧一格不用
_HARD_NEG_WEIGHT = 200.0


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
    score = logits.detach().sigmoid()
    # 牌内还没过出框阈值的格子单独加重。已经过阈值的牌心仍用正样本权重
    if n_pos > 0:
        low = positive & (score < _HARD_NEG_THRESHOLD)
        weight = torch.where(low, weight.new_tensor(_HARD_NEG_WEIGHT), weight)
    # 已经会出框、又不是车牌的格子，用来压误检
    hard = score >= _HARD_NEG_THRESHOLD
    hard = hard & ~positive
    # 空图没有车牌，高分格子都加重。有牌时紧贴牌边的格子仍是 1
    if n_pos > 0:
        hard = hard & ~_near_plate(positive)
    weight = torch.where(hard, weight.new_tensor(_HARD_NEG_WEIGHT), weight)
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    loss = (raw * weight).sum() / weight.sum()
    return loss


def plate_loss(logits, target, image_weight=None):
    """logits、target 为 N×1×H×W。每张图单独加权，再按 image_weight 平均。

    image_weight 为空时每张图是 1。自己采集的图可以大于 1，用来抵消网络图的张数。
    """
    # 单张未带 batch 维时补上，方便和 forward 的输出对齐
    if logits.dim() == 3:
        logits = logits.unsqueeze(0)
        target = target.unsqueeze(0)
    total = logits.new_zeros(())
    weight_sum = logits.new_zeros(())
    count = logits.shape[0]
    index = 0
    while index < count:
        factor = 1.0
        # 调用方按来源传入整图系数。不传时仍是每张图相同
        if image_weight is not None:
            factor = float(image_weight[index])
        total = total + _one_image_loss(logits[index], target[index]) * factor
        weight_sum = weight_sum + factor
        index += 1
    loss = total / weight_sum
    return loss
