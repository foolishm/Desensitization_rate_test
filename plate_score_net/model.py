# -*- coding: utf-8 -*-
"""车牌分数图网络。不读牌号，最后一层输出每个格子的 logits。"""

import torch
from torch import nn


class PlateScoreNet(nn.Module):
    """七层 3×3 加一层 1×1。总步长 4，感受野约 47 像素。"""

    def __init__(self):
        super(PlateScoreNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1)
        self.conv6 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1)
        self.conv7 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1)
        # 第 8 层只出 logits，不接 ReLU
        self.conv8 = nn.Conv2d(16, 1, kernel_size=1, stride=1, padding=0)

    def forward(self, image):
        """image 为 N×3×H×W，数值已除以 255。返回 N×1×(H/4)×(W/4) 的 logits。"""
        x = torch.relu(self.conv1(image))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = torch.relu(self.conv5(x))
        x = torch.relu(self.conv6(x))
        x = torch.relu(self.conv7(x))
        logits = self.conv8(x)
        return logits
