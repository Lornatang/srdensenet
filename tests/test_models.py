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
from collections.abc import Callable

import pytest
import torch

from srdensenet.models.networks import SRDenseNet, srdensenet_x2, srdensenet_x3, srdensenet_x4, srdensenet_x8


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_model_scales_and_gradients(scale: int) -> None:
    """Map LR luminance to the exact integer multiple with finite gradients.

    Args:
        scale (int): Isotropic magnification factor.
    """
    torch.manual_seed(1729)
    model = SRDenseNet(channels=8, growth_channels=2, num_blocks=2, upscale_factor=scale)
    x = torch.rand(2, 1, 5, 6, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 1, 5 * scale, 6 * scale)
    y.mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_default_architecture_shapes_and_namespaces() -> None:
    """Expose the default layer shapes, namespaces and parameter count."""
    model = SRDenseNet()
    keys = model.state_dict()
    assert len(keys) == 138 and sum(p.numel() for p in model.parameters()) == 2_659_585
    assert model.architecture == {
        "in_channels": 1,
        "out_channels": 1,
        "upscale_factor": 4,
        "channels": 128,
        "growth_channels": 16,
        "num_blocks": 8,
    }
    assert model.receptive_field_radius == 66
    assert keys["conv1.0.weight"].shape == (128, 1, 3, 3)
    assert keys["dcb1.0.conv1.weight"].shape == (16, 128, 3, 3)
    assert keys["dcb8.0.conv8.weight"].shape == (16, 112, 3, 3)
    assert keys["conv2.weight"].shape == (256, 1152, 1, 1)
    assert keys["upsampling.0.upsample_block.0.weight"].shape == (256, 256, 3, 3)
    assert keys["upsampling.1.upsample_block.0.weight"].shape == (256, 256, 3, 3)
    assert keys["conv3.weight"].shape == (1, 256, 3, 3)
    for name in (
        "conv1.0.bias",
        "dcb1.0.conv8.bias",
        "dcb8.0.conv1.weight",
        "conv2.bias",
        "upsampling.0.upsample_block.0.bias",
        "conv3.bias",
    ):
        assert name in keys


@pytest.mark.parametrize("scale,blocks,stride", [(2, 1, 2), (3, 1, 3), (4, 2, 2), (8, 3, 2)])
def test_upsampling_structure(scale: int, blocks: int, stride: int) -> None:
    """Use transposed-convolution blocks matching each supported factor.

    Args:
        scale (int): Upscaling factor.
        blocks (int): Number of transposed convolution blocks.
        stride (int): Stride of each block; every block uses a 3x3 kernel.
    """
    model = SRDenseNet(channels=4, growth_channels=1, num_blocks=1, upscale_factor=scale)
    assert len(model.upsampling) == blocks
    for block in model.upsampling:
        conv = block.upsample_block[0]
        assert conv.kernel_size == (3, 3) and conv.stride == (stride, stride)
        assert conv.padding == (1, 1) and conv.output_padding == (stride - 1, stride - 1)


@pytest.mark.parametrize(
    "kwargs",
    [{"upscale_factor": 5}, {"upscale_factor": True}, {"channels": 0}, {"growth_channels": 0}, {"num_blocks": 0}, {"in_channels": 0}],
)
def test_reject_invalid_constructor(kwargs: dict) -> None:
    """Reject unsupported scales and nonpositive widths.

    Args:
        kwargs (dict): Invalid constructor arguments.
    """
    with pytest.raises(ValueError):
        SRDenseNet(**kwargs)


@pytest.mark.parametrize("image", [torch.rand(1, 3, 8, 8), torch.rand(1, 1, 8), torch.rand(1, 1, 8, 8, 1)])
def test_reject_invalid_input_layout(image: torch.Tensor) -> None:
    """Reject non-NCHW or wrong-channel inputs before the convolution stack.

    Args:
        image (torch.Tensor): Invalid network input.
    """
    with pytest.raises(ValueError, match="NCHW"):
        SRDenseNet(channels=8, growth_channels=2, num_blocks=1)(image)


@pytest.mark.parametrize("factory,scale", [(srdensenet_x2, 2), (srdensenet_x3, 3), (srdensenet_x4, 4), (srdensenet_x8, 8)])
def test_legacy_factory_names_and_scale(factory: Callable[..., torch.nn.Module], scale: int) -> None:
    """Keep the original srdensenet_xN factory names and default channels.

    Args:
        factory (Callable[..., torch.nn.Module]): Model constructor for this scale.
        scale (int): Upscaling factor under test.
    """
    model = factory()
    assert isinstance(model, SRDenseNet) and model.architecture["upscale_factor"] == scale
    assert model.architecture["in_channels"] == model.architecture["out_channels"] == 1
    assert model.architecture["channels"] == 128 and model.architecture["num_blocks"] == 8
    override = factory(channels=4, growth_channels=1, num_blocks=1)
    assert override.architecture["channels"] == 4 and override.architecture["upscale_factor"] == scale


def test_state_dict_round_trip() -> None:
    """Restore every parameter and preserve deterministic predictions."""
    torch.manual_seed(11)
    model = SRDenseNet(channels=8, growth_channels=2, num_blocks=2, upscale_factor=2).eval()
    restored = SRDenseNet(channels=8, growth_channels=2, num_blocks=2, upscale_factor=2).eval()
    x = torch.rand(1, 1, 6, 7)
    with torch.inference_mode():
        expected = model(x)
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)
