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

import pytest
import torch

from srdensenet.metrics.quality import compute_psnr_ssim


def test_grayscale_metrics_preserve_per_image_scores_and_negative_ssim() -> None:
    """Return per-image grayscale PSNR/SSIM and keep negative SSIM values."""
    tiles = torch.arange(64) // 4
    gt = (((tiles[:, None] + tiles) % 2).float().expand(2, 1, 64, 64)).contiguous()
    sr = gt.clone()
    sr[0] = 1 - gt[0]
    psnr, ssim = compute_psnr_ssim(sr, gt, border=4, y_only=False)
    assert psnr[0].item() == pytest.approx(0.0, abs=1e-4)
    assert psnr[1].item() == pytest.approx(10 * math.log10(255**2 / 1e-8), abs=1e-4)
    assert ssim[0] < -0.9 and ssim[1] > 0.99


@pytest.mark.parametrize("y_only", [True, False])
def test_ssim_matches_luminance_term_on_constant_images(y_only: bool) -> None:
    """Match analytic SSIM for constant images across both color modes.

    Args:
        y_only (bool): Whether to score only luminance.
    """
    levels = torch.arange(1, 256, dtype=torch.float32).view(-1, 1, 1, 1)
    sr = levels.expand(-1, 3, 16, 16)
    _, ssim = compute_psnr_ssim(sr / 255, (sr - 1) / 255, border=0, y_only=y_only)
    x = levels.flatten().double()
    y = x - 1
    if y_only:
        x, y = (16 + value * 219 / 255 for value in (x, y))
    c1 = (0.01 * 255) ** 2
    expected = (2 * x * y + c1) / (x.square() + y.square() + c1)
    torch.testing.assert_close(ssim.double(), expected, atol=1e-7, rtol=0)


def test_psnr_excludes_border_and_uses_bt601() -> None:
    """Exclude the configured border and apply BT.601 luminance weights."""
    gt = torch.zeros(1, 3, 32, 32)
    sr = gt.clone()
    sr[:, 0] = 1
    sr[:, :, :4] = 1
    psnr, _ = compute_psnr_ssim(sr, gt, border=4, y_only=True)
    assert psnr.item() == pytest.approx(-20 * torch.log10(torch.tensor(65.481 / 255)).item(), abs=1e-4)


def test_single_channel_metrics_and_validation() -> None:
    """Score single-channel luminance and reject invalid metric inputs."""
    gt = torch.zeros(2, 1, 24, 24)
    sr = torch.zeros(2, 1, 24, 24)
    sr[1] = 1
    psnr, ssim = compute_psnr_ssim(sr, gt, border=2, y_only=True)
    assert psnr[0].item() == pytest.approx(10 * math.log10(255**2 / 1e-8), abs=1e-4)
    assert psnr[1].item() == pytest.approx(0.0, abs=1e-4)
    assert ssim[0] > 0.999 and ssim[1] < 0.001
    with pytest.raises(ValueError):
        compute_psnr_ssim(torch.zeros(1, 1, 10, 10), torch.zeros(1, 1, 10, 10), border=0)
    with pytest.raises(ValueError):
        compute_psnr_ssim(torch.zeros(1, 2, 16, 16), torch.zeros(1, 2, 16, 16), border=0)
    with pytest.raises(ValueError):
        compute_psnr_ssim(torch.zeros(1, 1, 16, 16), torch.zeros(1, 1, 16, 15), border=0)
    with pytest.raises(ValueError):
        compute_psnr_ssim(torch.zeros(1, 1, 16, 16), torch.zeros(1, 1, 16, 16), border=-1)


def test_border_is_shaved_per_axis() -> None:
    """Crop equal borders from each edge and report finite scores."""
    gt = torch.zeros(1, 1, 24, 26)
    sr = gt.clone()
    sr[..., :3, :] = 1
    sr[..., :, :4] = 1
    psnr, ssim = compute_psnr_ssim(sr, gt, border=4, y_only=False)
    assert psnr.item() == pytest.approx(10 * math.log10(255**2 / 1e-8), abs=1e-4)
    assert ssim.item() == pytest.approx(1.0, abs=1e-6)
