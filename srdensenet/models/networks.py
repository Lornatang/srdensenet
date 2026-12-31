# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import math
from typing import Any

import torch
from torch import nn

from srdensenet.config import SUPPORTED_SCALES

__all__ = [
    "SRDenseNet",
    "srdensenet_x2",
    "srdensenet_x3",
    "srdensenet_x4",
    "srdensenet_x8",
]


class _DenseConvBlock(nn.Module):
    """Apply eight densely connected 3x3 convolutions and concatenate their outputs."""

    def __init__(self, in_channels: int, growth_channels: int) -> None:
        """Build eight convolution branches with growing input widths.

        Args:
            in_channels (int): Number of incoming feature channels.
            growth_channels (int): Output channels of each convolution branch.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, growth_channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.conv2 = nn.Conv2d(growth_channels, growth_channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.conv3 = nn.Conv2d(growth_channels * 2, growth_channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.conv4 = nn.Conv2d(growth_channels * 3, growth_channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.conv5 = nn.Conv2d(growth_channels * 4, growth_channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.conv6 = nn.Conv2d(growth_channels * 5, growth_channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.conv7 = nn.Conv2d(growth_channels * 6, growth_channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.conv8 = nn.Conv2d(growth_channels * 7, growth_channels, (3, 3), stride=(1, 1), padding=(1, 1))
        self.relu = nn.ReLU(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate the outputs of all eight branches.

        Args:
            x (torch.Tensor): NCHW features from the previous block.

        Returns:
            torch.Tensor: Concatenated branch outputs in channel order.
        """
        out1 = self.relu(self.conv1(x))
        out2 = self.relu(self.conv2(out1))
        out3 = self.relu(self.conv3(torch.cat([out1, out2], 1)))
        out4 = self.relu(self.conv4(torch.cat([out1, out2, out3], 1)))
        out5 = self.relu(self.conv5(torch.cat([out1, out2, out3, out4], 1)))
        out6 = self.relu(self.conv6(torch.cat([out1, out2, out3, out4, out5], 1)))
        out7 = self.relu(self.conv7(torch.cat([out1, out2, out3, out4, out5, out6], 1)))
        out8 = self.relu(self.conv8(torch.cat([out1, out2, out3, out4, out5, out6, out7], 1)))
        return torch.cat([out1, out2, out3, out4, out5, out6, out7, out8], 1)


class _UpsampleBlock(nn.Module):
    """Upsample with one transposed convolution and ReLU."""

    def __init__(self, channels: int, upscale_factor: int) -> None:
        """Build a transposed convolution with edge padding and output padding.

        Args:
            channels (int): Number of feature channels.
            upscale_factor (int): Integer spatial magnification.
        """
        super().__init__()
        self.upsample_block = nn.Sequential(
            nn.ConvTranspose2d(channels, channels, 3, stride=upscale_factor, padding=1, output_padding=upscale_factor - 1),
            nn.ReLU(True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Magnify the feature map.

        Args:
            x (torch.Tensor): NCHW features at the current resolution.

        Returns:
            torch.Tensor: Upsampled features.
        """
        return self.upsample_block(x)


class SRDenseNet(nn.Module):
    """Reconstruct luminance with the SRDenseNet dense skip-connection network.

    The default construction matches the published eight-block, 16-growth-channel
    architecture. The state-dict uses the conv1, dcb1..8, conv2, upsampling and
    conv3 namespaces.

    Attributes:
        architecture (dict[str, int]): Network dimensions saved with exported weights.
        receptive_field_radius (int): Spatial radius of the convolution stack.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        upscale_factor: int = 4,
        channels: int = 128,
        growth_channels: int = 16,
        num_blocks: int = 8,
    ) -> None:
        """Register the dense trunk, fusion and transposed-convolution upsampling.

        Args:
            in_channels (int): Number of luminance input channels.
            out_channels (int): Number of reconstructed luminance channels.
            upscale_factor (int): Integer upscaling factor of 2, 3, 4 or 8.
            channels (int): Width of the first convolution and dense trunk base.
            growth_channels (int): Output channels of each dense convolution branch.
            num_blocks (int): Number of dense convolution blocks.

        Raises:
            ValueError: If the scale is unsupported or a channel width is not positive.
        """
        super().__init__()
        if type(upscale_factor) is not int or upscale_factor not in SUPPORTED_SCALES:
            raise ValueError(f"upscale_factor must be one of {SUPPORTED_SCALES}")
        for name, value in dict(
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            growth_channels=growth_channels,
            num_blocks=num_blocks,
        ).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.architecture = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            upscale_factor=upscale_factor,
            channels=channels,
            growth_channels=growth_channels,
            num_blocks=num_blocks,
        )
        self.receptive_field_radius = 8 * num_blocks + 2
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, channels, (3, 3), stride=(1, 1), padding=(1, 1)), nn.ReLU(True))
        for index in range(num_blocks):
            # Store each block under dcbN for stable state-dict namespaces.
            in_width = channels + index * 8 * growth_channels
            setattr(self, f"dcb{index + 1}", nn.Sequential(_DenseConvBlock(in_width, growth_channels)))
        fusion_in = channels + num_blocks * 8 * growth_channels
        fusion_channels = channels * 2
        self.conv2 = nn.Conv2d(fusion_in, fusion_channels, (1, 1), stride=(1, 1), padding=(0, 0))
        upsampling = []
        if upscale_factor == 3:
            upsampling.append(_UpsampleBlock(fusion_channels, 3))
        else:
            for _ in range(int(math.log2(upscale_factor))):
                upsampling.append(_UpsampleBlock(fusion_channels, 2))
        self.upsampling = nn.Sequential(*upsampling)
        self.conv3 = nn.Conv2d(fusion_channels, out_channels, (3, 3), stride=(1, 1), padding=(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map low-resolution luminance to high-resolution luminance.

        Args:
            x (torch.Tensor): NCHW luminance batch with the configured input channel count.

        Returns:
            torch.Tensor: Unclipped high-resolution luminance predictions.

        Raises:
            ValueError: If the input layout does not match the network.
        """
        if x.ndim != 4 or x.size(1) != self.architecture["in_channels"]:
            raise ValueError("Expected an NCHW batch with the configured channel count")
        out = self.conv1(x)
        features = out
        for index in range(self.architecture["num_blocks"]):
            block = getattr(self, f"dcb{index + 1}")
            features = torch.cat([features, block(features)], 1)
        out = torch.relu(self.conv2(features))
        out = self.upsampling(out)
        return self.conv3(out)


def srdensenet_x2(**kwargs: Any) -> SRDenseNet:
    """Build the 2x SRDenseNet with optional constructor overrides.

    Args:
        **kwargs (Any): Additional SRDenseNet constructor arguments.

    Returns:
        SRDenseNet: Network configured for 2x upsampling.
    """
    return SRDenseNet(upscale_factor=2, **kwargs)


def srdensenet_x3(**kwargs: Any) -> SRDenseNet:
    """Build the 3x SRDenseNet with optional constructor overrides.

    Args:
        **kwargs (Any): Additional SRDenseNet constructor arguments.

    Returns:
        SRDenseNet: Network configured for 3x upsampling.
    """
    return SRDenseNet(upscale_factor=3, **kwargs)


def srdensenet_x4(**kwargs: Any) -> SRDenseNet:
    """Build the 4x SRDenseNet with optional constructor overrides.

    Args:
        **kwargs (Any): Additional SRDenseNet constructor arguments.

    Returns:
        SRDenseNet: Network configured for 4x upsampling.
    """
    return SRDenseNet(upscale_factor=4, **kwargs)


def srdensenet_x8(**kwargs: Any) -> SRDenseNet:
    """Build the 8x SRDenseNet with optional constructor overrides.

    Args:
        **kwargs (Any): Additional SRDenseNet constructor arguments.

    Returns:
        SRDenseNet: Network configured for 8x upsampling.
    """
    return SRDenseNet(upscale_factor=8, **kwargs)
