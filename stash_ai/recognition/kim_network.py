"""Native PyTorch port of Kim et al. (2018), from their pinned TensorFlow checkpoint.

Upstream HyeongseokSon1/deep_blur_detection_and_classification, revision
0c21f4ec96cf0d26d5e803a2ed23eb732327da05. See THIRD_PARTY_NOTICES.md.
"""
# SPDX-License-Identifier: AGPL-3.0-only
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# Layer, TensorFlow kernel shape, filter and bias byte offsets. The immutable
# checkpoint bytes are SHA-256 verified before any of these views are created.
LAYERS = (
    ('f0/c1', (1, 1, 64, 64), 0, 16384),
    ('f1_2/c1', (1, 1, 128, 128), 16640, 82176),
    ('f2_3/c1', (1, 1, 256, 256), 82688, 344832),
    ('f3_4/c1', (1, 1, 512, 512), 345856, 1394432),
    ('u1/c1', (3, 3, 64, 64), 1396480, 1543936),
    ('u1/c2', (3, 3, 64, 64), 1544192, 1691648),
    ('u1/c5', (1, 1, 64, 3), 1691904, 1692672),
    ('u1/d', (3, 3, 64, 128), 1692940, 1692684),
    ('u2/c1', (3, 3, 128, 128), 1987852, 2577676),
    ('u2/c2', (3, 3, 128, 128), 2578188, 3168012),
    ('u2/d', (3, 3, 128, 256), 3169036, 3168524),
    ('u3/c1', (3, 3, 256, 256), 4350232, 6709528),
    ('u3/c2', (3, 3, 256, 256), 6710552, 9069848),
    ('u3/c3', (3, 3, 256, 256), 9070872, 11430168),
    ('u3/d', (3, 3, 256, 512), 11432216, 11431192),
    ('u34/c1', (3, 3, 512, 512), 16153892, 25591076),
    ('u4/c2', (3, 3, 512, 512), 25593124, 35030308),
    ('u4/c3', (3, 3, 512, 512), 35032356, 44469540),
    ('u4/d', (3, 3, 512, 512), 44473636, 44471588),
    ('conv1_1', (3, 3, 3, 64), 53916976, 53923888),
    ('conv1_2', (3, 3, 64, 64), 53924144, 54071600),
    ('conv2_1', (3, 3, 64, 128), 54071856, 54366768),
    ('conv2_2', (3, 3, 128, 128), 54367280, 54957104),
    ('conv3_1', (3, 3, 128, 256), 54957616, 56137264),
    ('conv3_2', (3, 3, 256, 256), 56138288, 58497584),
    ('conv3_3', (3, 3, 256, 256), 58498608, 60857904),
    ('conv3_4', (3, 3, 256, 256), 60858928, 63218224),
    ('conv4_1', (3, 3, 256, 512), 63219248, 67937840),
    ('conv4_2', (3, 3, 512, 512), 67939888, 77377072),
    ('conv4_3', (3, 3, 512, 512), 77379120, 86816304),
    ('conv4_4', (3, 3, 512, 512), 86818352, 96255536),
    ('conv5_1', (3, 3, 512, 512), 96257584, 105694768),
    ('conv5_2', (3, 3, 512, 512), 105696816, 115134000),
    ('conv5_3', (3, 3, 512, 512), 115136048, 124573232),
    ('conv5_4', (3, 3, 512, 512), 124575280, 134012464),
)


def load(verified, device):
    layers = nn.ModuleDict()
    for name, shape, kernel_offset, bias_offset in LAYERS:
        k, _, input_channels, output_channels = shape
        if name.endswith('/d'):
            layer = nn.ConvTranspose2d(output_channels, input_channels, k, stride=2, device='meta')
        else:
            layer = nn.Conv2d(input_channels, output_channels, k, padding=k // 2, device='meta')
        weights = np.frombuffer(verified, dtype='<f4', count=int(np.prod(shape)),
                                offset=kernel_offset).reshape(shape)
        bias = np.frombuffer(verified, dtype='<f4', count=layer.out_channels, offset=bias_offset)
        layer.weight = nn.Parameter(torch.from_numpy(weights.copy()).permute(3, 2, 0, 1), requires_grad=False)
        layer.bias = nn.Parameter(torch.from_numpy(bias.copy()), requires_grad=False)
        layers[name] = layer
    return BlurDetector(layers).to(device=device, memory_format=torch.channels_last).eval()


class BlurDetector(nn.Module):
    """Input is RGB float32 in [0, 255] with height and width divisible by 16."""

    decoder = (
        (4, "f3_4", ("u34/c1", "u4/c2", "u4/c3")),
        (3, "f2_3", ("u3/c1", "u3/c2", "u3/c3")),
        (2, "f1_2", ("u2/c1", "u2/c2")),
        (1, "f0", ("u1/c1", "u1/c2")),
    )

    def __init__(self, layers):
        super().__init__()
        self.layers = layers
        self.register_buffer("bgr_mean", torch.tensor([103.939, 116.779, 123.68], dtype=torch.float32).reshape(1, 3, 1, 1))

    def forward(self, rgb):
        x = rgb[:, [2, 1, 0]] - self.bgr_mean
        features = []
        for stage, count in enumerate((2, 2, 4, 4, 4), start=1):
            if stage > 1:
                x = F.max_pool2d(x, 2)
            for block in range(1, count + 1):
                x = F.relu(self.layers[f"conv{stage}_{block}"](x))
            features.append(x)
        for stage, skip, conv_names in self.decoder:
            # TensorFlow SAME transpose convolution trims the last row and column here.
            up = self.layers[f"u{stage}/d"](x)[:, :, :-1, :-1]
            x = F.relu(up + self.layers[f"{skip}/c1"](features[stage - 1]))
            for name in conv_names:
                x = F.relu(self.layers[name](x))
        return self.layers["u1/c5"](x).softmax(dim=1)
