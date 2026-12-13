"""Inference-only CIGPose-L, COCO17, 384 by 288.

Adapted from 53mins/CIGPose and OpenMMLab MMPose (Apache-2.0).
See THIRD_PARTY_NOTICES.md. No training framework or dynamic model imports.
"""
from itertools import permutations
import math

import torch
from torch import nn
from torch.nn import functional as F

from .cigpose_backbone import CSPNeXt

SKELETON = ((0, 1), (0, 2), (1, 2), (2, 4), (3, 1), (4, 6), (3, 5), (5, 6), (6, 8),
            (8, 10), (5, 7), (7, 9), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (14, 12), (14, 16))
GROUPS = ((0, 1, 2, 3, 4), (5, 7, 9), (6, 8, 10), (11, 12), (11, 13, 15), (12, 14, 16))


class ScaleNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = width ** -.5
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x):
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True) * self.scale
        return x / norm.clamp_min(1e-5) * self.g


class GatedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = ScaleNorm(256)
        self.uv = nn.Linear(256, 1152, bias=False)
        self.gamma = nn.Parameter(torch.ones(2, 128))
        self.beta = nn.Parameter(torch.zeros(2, 128))
        self.o = nn.Linear(512, 256, bias=False)
        self.res_scale = nn.Module()
        self.res_scale.scale = nn.Parameter(torch.ones(256))

    def forward(self, x):
        u, v, base = F.silu(self.uv(self.ln(x))).split((512, 512, 128), dim=-1)
        q, k = (base.unsqueeze(2) * self.gamma + self.beta).unbind(2)
        kernel = F.relu(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(128)).square()
        return x * self.res_scale.scale + self.o(u * torch.bmm(kernel, v))


class EdgeConv(nn.Module):
    def __init__(self, width, edges):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2 * width, width, 1, bias=False),
                                  nn.BatchNorm2d(width), nn.SiLU())
        self.register_buffer('edges', torch.tensor(list(edges)).T.contiguous(), persistent=False)

    def forward(self, x):
        # Keep the batch dimension separate so different people never share edges.
        row, col = self.edges
        source = x.index_select(1, row)
        features = torch.cat((source, x.index_select(1, col) - source), dim=-1)
        messages = self.conv(features.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
        return messages.new_zeros(x.shape).index_add_(1, row, messages)


class GroupAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_down_linear = nn.Linear(256, 64)
        self.bn_down = nn.BatchNorm1d(64)
        self.edge_conv_groups = EdgeConv(64, permutations(range(len(GROUPS)), 2))
        self.aggregate_linear = nn.Linear(64, 256)
        # Pool each group, then average the two memberships of each hip.
        membership = torch.tensor([[int(j in group) for j in range(17)] for group in GROUPS],
                                  dtype=torch.float32)
        self.register_buffer('pool', membership / membership.sum(1, keepdim=True), persistent=False)
        self.register_buffer('expand', (membership / membership.sum(0)).T, persistent=False)

    def forward(self, x):
        down = F.silu(self.bn_down(self.conv_down_linear(x.flatten(0, 1)))).view(len(x), 17, 64)
        groups = self.edge_conv_groups(self.pool @ down)
        weights = self.aggregate_linear(groups).sigmoid()
        return x * (self.expand @ weights)


class JointGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_input = nn.Linear(256, 256)
        self.bn_input = nn.BatchNorm1d(256)
        edges = [edge for a, b in SKELETON for edge in ((a, b), (b, a))]
        self.edgeconv_layers = nn.ModuleList([EdgeConv(256, edges)])
        self.bn_layers = nn.ModuleList([nn.BatchNorm1d(256)])
        self.attention_modules = nn.ModuleList([GroupAttention()])

    def forward(self, x):
        skip = F.silu(self.bn_input(self.conv_input(x.flatten(0, 1)))).view_as(x)
        edges = self.edgeconv_layers[0](skip)
        features = self.bn_layers[0](edges.flatten(0, 1)).view_as(x)
        return F.silu(skip + self.attention_modules[0](features))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.final_layer = nn.Conv2d(1024, 17, 7, padding=3)
        self.mlp_pre_gau = nn.Sequential(ScaleNorm(108), nn.Linear(108, 256, bias=False))
        self.gau = GatedAttention()
        self.initial_pred_x = nn.Linear(256, 576)
        self.initial_pred_y = nn.Linear(256, 768)
        self.cim = nn.Module()
        self.cim.canonical_features = nn.Embedding(17, 256)
        self.gcn = JointGraph()
        self.cls_gx = nn.Linear(256, 576)
        self.cls_gy = nn.Linear(256, 768)
        # The checkpoint also stores the inherited, unused RTMCC predictors.
        self.mlp = nn.Sequential(ScaleNorm(108), nn.Linear(108, 256, bias=False))
        self.cls_x = nn.Linear(256, 576, bias=False)
        self.cls_y = nn.Linear(256, 768, bias=False)

    def forward(self, features):
        x = self.gau(self.mlp_pre_gau(self.final_layer(features).flatten(2)))
        # Published evaluation uses exactly one intervention per person and view.
        peak_x = self.initial_pred_x(x).float().softmax(-1).amax(-1)
        peak_y = self.initial_pred_y(x).float().softmax(-1).amax(-1)
        index = (1 - (peak_x + peak_y) * .5).topk(1, dim=1).indices
        canonical = self.cim.canonical_features(index).to(x.dtype)
        graph = self.gcn(x.scatter(1, index.unsqueeze(-1).expand_as(canonical), canonical))
        return self.cls_gx(graph), self.cls_gy(graph)


class CIGPoseL(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = CSPNeXt()
        self.head = Head()

    def forward(self, inputs):
        return self.head(self.backbone(inputs))
