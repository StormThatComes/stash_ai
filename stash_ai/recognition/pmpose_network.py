"""Inference-only PMPose B/L/H with strict upstream state dictionaries.

Architecture follows Miroslav Purkrabek's PMPose MultiHead (GPL-3.0) and
OpenMMLab's ViT/FFN (Apache-2.0). See THIRD_PARTY_NOTICES.md. Training,
OpenMMLab registries and segmentation are deliberately outside this adapter.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        batch, count, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, count, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
        return self.proj(x.transpose(1, 2).reshape(batch, count, width))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.attn = Attention(width, heads)
        self.ffn = nn.Module()
        self.ffn.layers = nn.Sequential(nn.Sequential(nn.Linear(width, 4 * width), nn.GELU()), nn.Linear(4 * width, width))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn.layers(self.ln2(x))


class Backbone(nn.Module):
    def __init__(self, spec):
        super().__init__()
        width = spec.width
        self.patch_embed = nn.Module()
        self.patch_embed.projection = nn.Conv2d(3, width, kernel_size=16, stride=16, padding=2)
        self.pos_embed = nn.Parameter(torch.zeros(1, 192, width))
        self.layers = nn.Sequential(*(Block(width, spec.heads) for _ in range(spec.depth)))
        self.ln1 = nn.LayerNorm(width, eps=1e-6)

    def forward(self, x):
        x = self.patch_embed.projection(x).flatten(2).transpose(1, 2)
        x = self.ln1(self.layers(x + self.pos_embed))
        return x.transpose(1, 2).reshape(x.shape[0], x.shape[-1], 16, 12)


def sparsemax(x):
    """Euclidean projection onto the probability simplex, per heatmap."""
    x = x - x.amax(dim=-1, keepdim=True)
    ordered = x.sort(dim=-1, descending=True).values
    cumulative = ordered.cumsum(-1) - 1
    rank = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    count = (ordered * rank > cumulative).sum(-1, keepdim=True)
    threshold = cumulative.gather(-1, count - 1) / count
    return (x - threshold).clamp(0., 1.)


def scalar_head(width, *, error=False):
    layers = []
    for kernel in ((4, 3), (2, 2), (2, 2)):
        layers.extend((nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width),
                       nn.MaxPool2d(kernel), nn.ReLU()))
    layers.extend((nn.Conv2d(width, 23, 1), nn.ReLU() if error else nn.Sigmoid()))
    return nn.Sequential(*layers)


class Head(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose2d(width, 256, 4, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU())
        self.final_layer = nn.Conv2d(256, 23, 1)
        self.probability_layers = scalar_head(width)
        self.visibility_layers = scalar_head(width)
        self.oks_layers = scalar_head(width)
        # Retain the frozen, unused error head for strict checkpoint validation.
        self.error_layers = scalar_head(width, error=True)

    def forward(self, x):
        heatmaps = self.final_layer(self.deconv_layers(x))[:, :17]
        heatmaps = sparsemax(heatmaps.flatten(2) / .5).reshape(-1, 17, 64, 48)
        return (heatmaps, self.oks_layers(x)[:, :17, 0, 0],
                self.probability_layers(x)[:, :17, 0, 0], self.visibility_layers(x)[:, :17, 0, 0])


class PMPoseNetwork(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.backbone, self.head = Backbone(spec), Head(spec.width)

    def forward(self, x):
        return self.head(self.backbone(x))
