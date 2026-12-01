# -*- coding: utf-8 -*-
"""把 RGB 帧变成网络输入。保持宽高比，长边超过 1920 才缩小。"""

import torch
import torch.nn.functional as F


_LONG_SIDE = 1920
_STRIDE = 4


def _pad_to_stride(tensor):
    """右下补 0，使高宽能被 4 整除。返回补后的张量和补边前的高宽。"""
    _, _, height, width = tensor.shape
    pad_h = ( _STRIDE - height % _STRIDE) % _STRIDE
    pad_w = (_STRIDE - width % _STRIDE) % _STRIDE
    # 已经整除时不再补
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h))
    return tensor, height, width


def prepare_input(rgb):
    """rgb 为 uint8 的 H×W×3，通道顺序 RGB。

    返回 (tensor, scale, content_height, content_width)。
    tensor 为 1×3×H×W，已除以 255。scale 是网络图相对解码帧的缩放比。
    """
    # 调用方传入 H×W×3 的张量或数组。数组在这里转成张量
    if not torch.is_tensor(rgb):
        rgb = torch.as_tensor(rgb)
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    long_side = max(height, width)
    scale = 1.0
    tensor = rgb.detach().permute(2, 0, 1).unsqueeze(0).float().div(255.0)
    # 长边超过 1920 时按同一比例缩小，不拉成正方形
    if long_side > _LONG_SIDE:
        scale = _LONG_SIDE / float(long_side)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        tensor = F.interpolate(tensor, size=(new_h, new_w), mode="bilinear", align_corners=False)
    tensor, content_h, content_w = _pad_to_stride(tensor)
    return tensor, scale, content_h, content_w


def scale_boxes(boxes, scale):
    """标注在解码帧上。图像缩小后，框乘同一缩放比才能对上网络像素。"""
    scaled = []
    # 未缩小时原样返回，避免 1.0 乘法带来的小数
    if scale == 1.0:
        scaled = list(boxes)
    else:
        for x, y, w, h in boxes:
            scaled.append((x * scale, y * scale, w * scale, h * scale))
    return scaled
