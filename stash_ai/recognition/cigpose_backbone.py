"""CSPNeXt-L P5 inference for the CIGPose COCO checkpoint.

Adapted from OpenMMLab MMDetection v3.3.0 (Apache-2.0). See THIRD_PARTY_NOTICES.md.
Only the final feature map is needed. BatchNorm uses stored evaluation statistics.
"""
from collections import OrderedDict

import torch
from torch import nn


def conv(inputs, outputs, kernel, stride=1, groups=1):
    return nn.Sequential(OrderedDict(
        conv=nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False),
        bn=nn.BatchNorm2d(outputs),
        activate=nn.SiLU()))


class Block(nn.Module):
    def __init__(self, width, residual):
        super().__init__()
        self.residual = residual
        self.conv1 = conv(width, width, 3)
        self.conv2 = nn.Sequential(OrderedDict(
            depthwise_conv=conv(width, width, 5, groups=width),
            pointwise_conv=conv(width, width, 1)))

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        return x + out if self.residual else out


class ChannelAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Conv2d(width, width, 1)
        self.act = nn.Hardsigmoid()

    def forward(self, x):
        return x * self.act(self.fc(x.mean((2, 3), keepdim=True)))


class CrossStage(nn.Module):
    def __init__(self, width, depth, residual):
        super().__init__()
        self.main_conv = conv(width, width // 2, 1)
        self.short_conv = conv(width, width // 2, 1)
        self.blocks = nn.Sequential(*(Block(width // 2, residual) for _ in range(depth)))
        self.attention = ChannelAttention(width)
        self.final_conv = conv(width, width, 1)

    def forward(self, x):
        features = torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), dim=1)
        return self.final_conv(self.attention(features))


class SpatialPyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = conv(1024, 512, 1)
        self.poolings = nn.ModuleList(nn.MaxPool2d(k, 1, k // 2) for k in (5, 9, 13))
        self.conv2 = conv(2048, 1024, 1)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [pool(x) for pool in self.poolings], dim=1))


class CSPNeXt(nn.Sequential):
    def __init__(self):
        super().__init__(OrderedDict(
            stem=nn.Sequential(conv(3, 32, 3, 2), conv(32, 32, 3), conv(32, 64, 3)),
            stage1=nn.Sequential(conv(64, 128, 3, 2), CrossStage(128, 3, True)),
            stage2=nn.Sequential(conv(128, 256, 3, 2), CrossStage(256, 6, True)),
            stage3=nn.Sequential(conv(256, 512, 3, 2), CrossStage(512, 6, True)),
            stage4=nn.Sequential(conv(512, 1024, 3, 2), SpatialPyramid(), CrossStage(1024, 3, False))))
