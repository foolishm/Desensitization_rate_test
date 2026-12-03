# -*- coding: utf-8 -*-
"""核对网络形状、标注格子、损失反传和解码。不读取项目里的视频。"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plate_score_net import (
    PlateScoreNet,
    boxes_to_target,
    decode_plates,
    plate_loss,
    prepare_input,
    scale_boxes,
)


def _check_shapes():
    net = PlateScoreNet()
    net.eval()
    cases = (
        (1080, 1920, 270, 480),
        (720, 1280, 180, 320),
        (576, 704, 144, 176),
    )
    with torch.no_grad():
        for height, width, out_h, out_w in cases:
            image = torch.zeros(1, 3, height, width)
            logits = net(image)
            # 文档里的输出按宽×高写，张量是高×宽
            if tuple(logits.shape) != (1, 1, out_h, out_w):
                raise SystemExit("shape %s -> %s" % ((height, width), tuple(logits.shape)))
    return


def _check_target_and_decode():
    # 64×48 上放一块 48×19 的牌，中心落在框内的格子应是 12×5
    target = boxes_to_target([(8, 8, 48, 19)], 12, 16)
    count = int(target.sum().item())
    if count != 60:
        raise SystemExit("positive cells %s" % count)
    logits = torch.full((1, 1, 12, 16), -8.0)
    logits[target > 0.5] = 8.0
    plates = decode_plates(logits, 0.5)
    # 0.5 只用于这组人造 logits，不是检测阈值
    if plates != [(8, 8, 48, 20)]:
        raise SystemExit("decode %s" % (plates,))
    speck = torch.full((1, 1, 12, 16), -8.0)
    speck[0, 0, 0, 0] = 8.0
    # 一格只有 4 像素，缺省短边不够 12，应丢掉
    if decode_plates(speck, 0.5) != []:
        raise SystemExit("speck kept")
    # 640 权重把下限降到 4，这一格要留下
    if decode_plates(speck, 0.5, min_short_side=4) != [(0, 0, 4, 4)]:
        raise SystemExit("640 speck %s" % (decode_plates(speck, 0.5, min_short_side=4),))
    return


def _check_border_weight():
    """牌内低于 0.8 的格子权重 200，已经过 0.8 的正样本权重是负正比。"""
    logits = torch.tensor([[[[-2.0, 2.0], [-8.0, -8.0]]]])
    target = torch.zeros_like(logits)
    target[0, 0, 0, 0] = 1.0
    target[0, 0, 0, 1] = 1.0
    loss = plate_loss(logits, target)
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    # 两正两负，正样本权重是 1。低于 0.8 的那一格改成 200
    weight = torch.tensor([[[[200.0, 1.0], [1.0, 1.0]]]])
    expect = (raw * weight).sum() / weight.sum()
    if abs(float(loss) - float(expect)) > 1e-5:
        raise SystemExit("border weight %s %s" % (float(loss), float(expect)))
    return


def _check_loss_step():
    net = PlateScoreNet()
    # 全黑图对卷积核的梯度是 0，这里用中间亮度才能看到权重被更新
    rgb = torch.full((64, 64, 3), 128, dtype=torch.uint8)
    tensor, scale, content_h, content_w = prepare_input(rgb)
    boxes = scale_boxes([(8, 8, 48, 19)], scale)
    logits = net(tensor)
    target = boxes_to_target(boxes, logits.shape[-2], logits.shape[-1])
    loss = plate_loss(logits, target)
    loss.backward()
    grad = net.conv1.weight.grad
    # 有标注时第 1 层卷积核应得到梯度
    if grad is None or float(grad.abs().sum()) == 0.0:
        raise SystemExit("no grad")
    if scale != 1.0 or content_h != 64 or content_w != 64:
        raise SystemExit("prepare %s %s %s" % (scale, content_h, content_w))
    return


def _check_downscale():
    rgb = torch.zeros(1000, 2000, 3, dtype=torch.uint8)
    tensor, scale, content_h, content_w = prepare_input(rgb)
    # 长边 2000 缩到 1920，短边按比例
    if content_w != 1920 or abs(scale - 1920 / 2000.0) > 1e-9:
        raise SystemExit("scale %s size %s %s" % (scale, content_h, content_w))
    if tensor.shape[-1] % 4 != 0 or tensor.shape[-2] % 4 != 0:
        raise SystemExit("pad %s" % (tuple(tensor.shape),))
    return


def main():
    _check_shapes()
    _check_target_and_decode()
    _check_border_weight()
    _check_loss_step()
    _check_downscale()
    print("ok")
    return


if __name__ == "__main__":
    main()
