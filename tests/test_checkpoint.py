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
import hashlib
import io
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from srdensenet.config import Config, ModelConfig
from srdensenet.utils import files
from srdensenet.utils.checkpoint import MODEL_KIND, TrainingProgress, initialize_model, load_model, save_weights


def test_interrupted_checkpoint_preserves_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_config: Config) -> None:
    """Fail during the background last.pt write, then recover the original experiment.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        monkeypatch (pytest.MonkeyPatch): Scope patches and restore the original behavior after the test.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    from srdensenet import train

    run = train(sample_config, device="cpu", output=tmp_path)
    path = run / "last.pt"
    before = path.read_bytes()
    cfg = replace(sample_config, train=replace(sample_config.train, epochs=2))
    original = torch.save

    def interrupt(state: dict, target: Path) -> None:
        """Simulate an interrupted checkpoint serialization.

        Args:
            state (dict): Payload submitted to the checkpoint writer.
            target (Path): Temporary file used for the atomic replacement.
        """
        if getattr(target, "name", str(target)).startswith(".last.pt."):
            Path(target).write_bytes(b"incomplete")
            raise OSError("interrupted")
        original(state, target)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            train(cfg, device="cpu", resume=path)
    assert not list(run.glob(".last.pt.*")) and path.read_bytes() == before
    assert torch.load(path, weights_only=True)["progress"]["epoch"] == 1
    (run / "metrics.csv").write_bytes(b"truncated")
    (run / "best.pt").unlink()
    train(cfg, device="cpu", resume=path)
    assert len((run / "metrics.csv").read_text().splitlines()) == 3
    assert (run / "best.pt").read_bytes() == (run / "best_psnr.pt").read_bytes()


def test_download_rejects_corruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep existing files and never publish an incomplete download.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        monkeypatch (pytest.MonkeyPatch): Scope patches and restore the original behavior after the test.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(files, "urlopen", lambda *args, **kwargs: io.BytesIO(b"bad download"))
    with pytest.raises(ValueError, match="SHA-256"):
        files.download_weights("srdensenet-x4")
    assert not files.WEIGHTS.exists()
    files.WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    files.WEIGHTS.write_bytes(b"existing")
    with pytest.raises(ValueError, match="SHA-256"):
        files.download_weights("srdensenet-x4")
    assert files.WEIGHTS.read_bytes() == b"existing"


@pytest.mark.parametrize(
    "payload",
    [
        {"weight": torch.zeros(1)},
        {"state_dict": {}},
        {"kind": "unknown", "architecture": {}, "parameters": {}},
        {"kind": MODEL_KIND, "architecture": {}, "parameters": {}},
        {"kind": MODEL_KIND, "architecture": ModelConfig().architecture | {"in_channels": 3}, "parameters": {}},
        {"kind": MODEL_KIND, "architecture": ModelConfig().architecture | {"upscale_factor": 5}, "parameters": {}},
        {"kind": MODEL_KIND, "architecture": ModelConfig().architecture, "parameters": {}},
    ],
)
def test_rejects_incompatible_archives(tmp_path: Path, payload: dict) -> None:
    """Only explicitly versioned exports with matching tensor shapes are accepted.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        payload (dict): Malformed payload to reject before loading a network.
    """
    path = tmp_path / "unrecognized.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="Expected|Invalid|Weights"):
        load_model(path, torch.device("cpu"))


def test_download_model_name_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Use the recipe name for the CLI while caching the checksum-pinned file.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        monkeypatch (pytest.MonkeyPatch): Scope patches and restore the original behavior after the test.
        capsys (pytest.CaptureFixture[str]): Captured CLI output and diagnostics.
    """
    from srdensenet.cli import main

    monkeypatch.chdir(tmp_path)
    payload = b"model"
    monkeypatch.setattr(files, "SHA256", hashlib.sha256(payload).hexdigest())

    def fetch(url: str, *, timeout: int) -> io.BytesIO:
        """Require the model asset from this project's versioned release.

        Args:
            url (str): Requested weight URL.
            timeout (int): Maximum time allowed for the request, in seconds.

        Returns:
            io.BytesIO: Stream containing the synthetic download payload.
        """
        assert url == f"{files.RELEASE_URL}/srdensenet-x4.pt"
        return io.BytesIO(payload)

    monkeypatch.setattr(files, "urlopen", fetch)
    main(["download", "srdensenet-x4"])
    expected = Path("results", "pretrained_models", files.FILENAME)
    assert Path(capsys.readouterr().out.strip()) == expected
    assert expected.read_bytes() == payload
    monkeypatch.setattr(files, "urlopen", lambda *args, **kwargs: pytest.fail("unexpected download"))
    assert files.download_weights("srdensenet-x4") == expected
    with pytest.raises(ValueError, match="Unknown model"):
        files.download_weights("unknown")


def test_initialization_export(tmp_path: Path, sample_config: Config) -> None:
    """Check standalone strict weights and matching architecture before training.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    path = tmp_path / "custom.pt"
    cfg = replace(sample_config.model, initial_weights=str(path))
    model = initialize_model(sample_config.model, None)
    save_weights(path, model)
    saved = torch.load(path, weights_only=True)
    assert set(saved) == {"kind", "architecture", "parameters"} and saved["kind"] == MODEL_KIND
    restored = initialize_model(cfg, None)
    assert restored.training
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="architecture"):
        initialize_model(replace(cfg, num_blocks=3), None)
    legacy = tmp_path / "legacy.pth.tar"
    torch.save({"state_dict": model.state_dict()}, legacy)
    with pytest.raises(ValueError, match="standalone"):
        initialize_model(replace(cfg, initial_weights=str(legacy)), None)


def test_best_selection() -> None:
    """Maximize PSNR and SSIM independently and keep earlier weights on ties."""
    state = TrainingProgress()
    assert state.finish_epoch(20, 0.9) == ["psnr", "ssim"]
    assert state.finish_epoch(20, 0.95) == ["ssim"]
    assert state.finish_epoch(21, 0.8) == ["psnr"]
    assert (state.best_psnr, state.best_ssim) == (21, 0.95)
