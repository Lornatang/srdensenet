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
import os
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import pytest
import torch

from srdensenet import Predictor, load_config
from srdensenet.utils.checkpoint import MODEL_KIND, initialize_model, load_model
from srdensenet.utils.files import RELEASE_URL, download_weights

pytestmark = pytest.mark.skipif(os.getenv("SRDENSENET_RELEASE_TESTS") != "1", reason="Set SRDENSENET_RELEASE_TESTS=1 to fetch pretrained weights")


def test_release_manifest_matches_package() -> None:
    """Check that manual downloads and the installed CLI use identical checksums."""
    with urlopen(f"{RELEASE_URL}/SHA256SUMS", timeout=30) as response:
        assert response.read() == files("srdensenet").joinpath("SHA256SUMS").read_bytes()


def test_release_weights_match_reference() -> None:
    """Check state-dict count and numerical outputs from the released checkpoint."""
    path = download_weights("srdensenet-x4")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["kind"] == MODEL_KIND == "srdensenet.model.v1"
    model = load_model(path, torch.device("cpu"))
    assert len(model.state_dict()) == 138
    expected = {
        (1, 8, 10): (643.7250366210938, 0.5029101967811584),
        (1, 16, 12): (1622.86767578125, 0.5282772183418274),
        (2, 25, 31): (13023.1982421875, 0.525128960609436),
    }
    for (batch, height, width), (total, mean) in expected.items():
        torch.manual_seed(123)
        x = torch.rand(batch, 1, height, width)
        with torch.inference_mode():
            y = model(x)
        assert y.shape == (batch, 1, height * 4, width * 4)
        assert y.sum().item() == pytest.approx(total, abs=1e-3)
        assert y.mean().item() == pytest.approx(mean, abs=1e-5)


def test_release_weights_initialize_training() -> None:
    """Use the released weights as a valid starting point for new training runs."""
    path = download_weights("srdensenet-x4")
    config = load_config()
    model = initialize_model(replace(config.model, initial_weights=str(path)), None)
    reference = load_model(path, torch.device("cpu"))
    assert model.training and all(parameter.requires_grad for parameter in model.parameters())
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)


def test_bundled_example() -> None:
    """Reproduce the bundled butterfly output with the released weights."""
    predictor = Predictor(download_weights("srdensenet-x4"), device="cpu")
    actual = predictor(Path("assets", "butterfly_lr.png"))
    expected = cv2.imread(str(Path("assets", "butterfly_sr.png")))
    assert actual.shape == expected.shape == (256, 256, 3)
    assert np.abs(actual.astype(int) - expected.astype(int)).max() <= 1


def test_default_recipe_uses_packaged_benchmarks() -> None:
    """Keep the packaged recipe independent of download caches."""
    config = load_config()
    assert config.name == "srdensenet-x4"
    assert config.model.upscale_factor == 4 and config.data.patch_size == 100
    assert config.data.patch_size % config.model.upscale_factor == 0
    assert [benchmark.name for benchmark in config.evaluation.benchmarks] == ["Set5", "Set14", "BSD100", "Urban100"]


def test_all_scale_recipes_are_aligned() -> None:
    """Check that every packaged scale has a divisible HR patch size."""
    for scale, patch_size in ((2, 100), (3, 96), (4, 100), (8, 96)):
        config = load_config(f"srdensenet-x{scale}")
        assert config.model.upscale_factor == scale and config.data.patch_size == patch_size
        assert config.data.patch_size % scale == 0
