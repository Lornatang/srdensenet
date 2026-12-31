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
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from srdensenet.utils.image import (
    bgr_to_tensor,
    bicubic_downsample,
    bicubic_resize,
    bicubic_upsample,
    replace_luma,
    rgb_to_y,
    rgb_to_ycbcr,
    save_image,
    tensor_to_bgr,
    ycbcr_to_rgb,
)


def test_bgr_file_and_array_round_trip(tmp_path: Path) -> None:
    """Keep RGB model inputs and OpenCV BGR outputs consistent.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
    """
    image = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(12, 8, 3)
    path = tmp_path / "nested" / "image.png"
    save_image(path, image)
    tensor = bgr_to_tensor(path)
    assert tensor.shape == (3, 12, 8)
    torch.testing.assert_close(tensor, bgr_to_tensor(image), rtol=0, atol=0)
    np.testing.assert_array_equal(tensor_to_bgr(tensor), cv2.imread(str(path)))


@pytest.mark.parametrize("image", [np.zeros((5, 7), np.uint8), np.zeros((5, 7, 3), np.float32)])
def test_reject_invalid_bgr_arrays(image: np.ndarray) -> None:
    """Reject grayscale and floating point inputs before inference.

    Args:
        image (np.ndarray): Array with an unsupported dtype or channel count.
    """
    with pytest.raises(ValueError, match="BGR"):
        bgr_to_tensor(image)


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_bicubic_downsample_matches_individual_images(scale: int) -> None:
    """Keep batched antialiased downsampling independent per image.

    Args:
        scale (int): Reduction factor.
    """
    gt = torch.rand(2, 3, 96, 96)
    lr = bicubic_downsample(gt, scale)
    assert lr.shape == (2, 3, 96 // scale, 96 // scale)
    torch.testing.assert_close(lr, torch.stack([bicubic_downsample(image, scale) for image in gt]))


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_downsampling_preserves_constants_and_clamps(scale: int) -> None:
    """Keep constant luminance exact and clamp bicubic overshoot to [0, 1].

    Args:
        scale (int): Reduction factor.
    """
    flat = torch.full((1, 3, 96, 96), 0.7)
    torch.testing.assert_close(bicubic_downsample(flat, scale), torch.full((1, 3, 96 // scale, 96 // scale), 0.7), atol=1e-6, rtol=0)
    image = torch.zeros(3, 96, 96)
    image[:, :, 48:] = 1.0
    lr = bicubic_downsample(image, scale)
    assert lr.min() >= 0 and lr.max() <= 1


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_bicubic_upsample_shapes(scale: int) -> None:
    """Return exact scale-factor shapes for batched and single images.

    Args:
        scale (int): Magnification factor.
    """
    lr = torch.rand(2, 3, 11, 13)
    up = bicubic_upsample(lr, scale)
    assert up.shape == (2, 3, 11 * scale, 13 * scale)
    assert up.min() >= 0 and up.max() <= 1
    torch.testing.assert_close(bicubic_upsample(lr[0], scale), up[0])


def test_bicubic_resize_and_scale_validation() -> None:
    """Reject malformed sizes, layouts and non-integer factors."""
    with pytest.raises(ValueError):
        bicubic_resize(torch.rand(3, 8, 8), (0, 8))
    with pytest.raises(ValueError):
        bicubic_resize(torch.rand(8), (8, 8))
    with pytest.raises(ValueError, match="divisible"):
        bicubic_downsample(torch.rand(1, 3, 10, 12), 4)
    for scale in (0, -1, 2.0, True):
        with pytest.raises(ValueError):
            bicubic_upsample(torch.rand(3, 8, 8), scale)
        with pytest.raises(ValueError):
            bicubic_downsample(torch.rand(3, 8, 8), scale)


def test_rgb_to_y_uses_limited_bt601_range() -> None:
    """Map black and white to 16 and 235 on the 8-bit scale."""
    black, white = torch.zeros(1, 3, 4, 5), torch.ones(1, 3, 4, 5)
    torch.testing.assert_close(rgb_to_y(black), torch.full((1, 1, 4, 5), 16 / 255), rtol=0, atol=1e-7)
    torch.testing.assert_close(rgb_to_y(white), torch.full((1, 1, 4, 5), 235 / 255), rtol=0, atol=1e-7)
    with pytest.raises(ValueError):
        rgb_to_y(torch.rand(3, 8, 8))
    with pytest.raises(ValueError):
        rgb_to_ycbcr(torch.rand(1, 1, 8, 8))
    with pytest.raises(ValueError):
        ycbcr_to_rgb(torch.rand(1, 1, 8, 8))


def test_ycbcr_roundtrip_and_luma_replacement() -> None:
    """Round-trip YCbCr and replace luminance while preserving chroma."""
    rgb = torch.rand(2, 3, 16, 24)
    ycbcr = rgb_to_ycbcr(rgb)
    torch.testing.assert_close(ycbcr[:, :1], rgb_to_y(rgb))
    torch.testing.assert_close(ycbcr_to_rgb(ycbcr).clamp(0, 1), rgb, atol=2e-5, rtol=0)
    replaced = replace_luma(rgb, rgb_to_y(rgb))
    torch.testing.assert_close(replaced, rgb, atol=2e-5, rtol=0)
    flat = torch.full((1, 3, 8, 10), 0.5)
    flat_ycbcr = rgb_to_ycbcr(flat)
    replacement_y = torch.full((1, 1, 8, 10), 0.55)
    merged = replace_luma(flat, replacement_y)
    torch.testing.assert_close(rgb_to_ycbcr(merged)[:, 1:], flat_ycbcr[:, 1:], atol=2e-5, rtol=0)
    torch.testing.assert_close(rgb_to_y(merged), replacement_y, atol=2e-4, rtol=0)
    with pytest.raises(ValueError):
        replace_luma(rgb, torch.rand(2, 1, 8, 8))
