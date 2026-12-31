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
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from srdensenet.config import BenchmarkSource, Config, DataConfig, EvaluationConfig, ModelConfig, TrainingSource, load_config


def test_recipe_defaults() -> None:
    """Pin the training protocol and Hub snapshots."""
    cfg = load_config()
    assert (cfg.model.upscale_factor, cfg.model.channels, cfg.model.growth_channels, cfg.model.num_blocks) == (4, 128, 16, 8)
    assert cfg.name == "srdensenet-x4"
    assert cfg.model.architecture == {
        "in_channels": 1,
        "out_channels": 1,
        "upscale_factor": 4,
        "channels": 128,
        "growth_channels": 16,
        "num_blocks": 8,
    }
    assert len(cfg.data.train) == 1
    source = cfg.data.train[0]
    assert (source.dataset, source.split, source.revision, source.column, source.hr_prefix, source.expected_count, source.scale) == (
        "ChangyuLiu/ImageNet",
        "train",
        "4c595879ec3803f9f5d8458a6f7f0e9e97d856aa",
        "image",
        "",
        100_000,
        None,
    )
    assert (cfg.train.epochs, cfg.train.seed, cfg.train.ema_decay, cfg.train.ema_buffers, cfg.train.amp, cfg.train.log_interval) == (
        90,
        0,
        None,
        False,
        True,
        100,
    )
    assert (cfg.data.patch_size, cfg.data.batch_size, cfg.data.workers, cfg.data.prefetch_factor, cfg.data.validation_batch_size) == (
        100,
        32,
        4,
        2,
        1,
    )
    assert (cfg.optimizer.lr, cfg.optimizer.betas, cfg.optimizer.eps, cfg.optimizer.weight_decay) == (1e-4, (0.9, 0.999), 1e-8, 0.0)
    assert (cfg.optimizer.milestones, cfg.optimizer.gamma) == ((30,), 0.1)
    assert cfg.loss.pixel == 1.0
    assert [s.name for s in cfg.evaluation.benchmarks] == ["Set5", "Set14", "BSD100", "Urban100"]
    assert [s.expected_count for s in cfg.evaluation.benchmarks] == [5, 14, 100, 100]
    assert all(s.degradation == "bicubic" and s.split == "test" for s in cfg.evaluation.benchmarks)
    assert all(len(s.revision) == 40 for s in (*cfg.data.train, *cfg.evaluation.benchmarks))
    assert cfg.evaluation.selection_metric == "psnr" and not cfg.evaluation.paper
    assert not cfg.generate_pairs


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_scale_recipes(scale: int) -> None:
    """Provide one recipe per supported scale with aligned HR patches.

    Args:
        scale (int): Network upscaling factor.
    """
    cfg = load_config(f"srdensenet-x{scale}")
    base = load_config()
    assert cfg.name == f"srdensenet-x{scale}" and cfg.model.upscale_factor == scale
    assert cfg.model.channels == 128 and cfg.model.growth_channels == 16 and cfg.model.num_blocks == 8
    assert cfg.data.patch_size == {2: 100, 3: 96, 4: 100, 8: 96}[scale]
    assert cfg.data.patch_size % scale == 0
    assert not cfg.generate_pairs
    assert cfg.data == replace(base.data, patch_size=cfg.data.patch_size)
    assert cfg.train == base.train and cfg.optimizer == base.optimizer and cfg.loss == base.loss
    assert cfg.evaluation == base.evaluation
    assert load_config(cfg) is cfg


def test_recipe_round_trip(tmp_path: Path, sample_config: Config) -> None:
    """Read all YAML sections, rejecting stale fields and unknown keys.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    path = tmp_path / "run.yaml"
    data = asdict(sample_config)
    path.write_text(yaml.safe_dump(data))
    assert load_config(path) == sample_config
    for invalid in ({"training": {}}, {"model": {"scale": 4}}, {"data": {}}, {"optimizer": {"milestones": [3, 3]}}, {"evaluation": None}):
        path.write_text(yaml.safe_dump(data | invalid))
        with pytest.raises(ValueError, match="Invalid recipe"):
            load_config(path)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("train", "amp", "no"),
        ("train", "epochs", True),
        ("train", "epochs", 0),
        ("train", "ema_decay", 1.0),
        ("train", "ema_buffers", "no"),
        ("data", "workers", -1),
        ("data", "batch_size", 0),
        ("data", "patch_size", 7),
        ("model", "upscale_factor", 5),
        ("model", "channels", 0),
        ("model", "growth_channels", 0),
        ("model", "num_blocks", 0),
        ("model", "initial_weights", " "),
        ("optimizer", "eps", 0),
        ("optimizer", "lr", float("nan")),
        ("optimizer", "betas", (1.0, 0.9)),
        ("optimizer", "milestones", (2, 1)),
        ("loss", "pixel", 0),
        ("evaluation", "selection_metric", "unknown"),
        ("evaluation", "paper", "no"),
        ("evaluation", "benchmarks", ()),
        ("evaluation", "benchmarks", (BenchmarkSource("x/A"), BenchmarkSource("a"))),
    ],
)
def test_invalid_recipe(section: str, field: str, value: object) -> None:
    """Reject invalid values before loading weights or data.

    Args:
        section (str): Recipe section to update.
        field (str): Field under validation.
        value (object): Invalid value for the chosen field.
    """
    base = load_config()
    with pytest.raises(ValueError):
        replace(base, **{section: replace(getattr(base, section), **{field: value})})


@pytest.mark.parametrize("scale,patch_size", [(2, 9), (3, 100), (4, 98), (8, 100)])
def test_patch_size_must_be_divisible_by_scale(scale: int, patch_size: int) -> None:
    """Require HR crops whose LR size maps exactly to the target patch.

    Args:
        scale (int): Upscaling factor.
        patch_size (int): HR patch side.
    """
    base = load_config()
    with pytest.raises(ValueError, match="divisible"):
        replace(base, model=replace(base.model, upscale_factor=scale), data=replace(base.data, patch_size=patch_size))


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"column": "lr"}, "column"),
        ({"hr_prefix": 1}, "hr_prefix"),
        ({"expected_count": 0}, "expected_count"),
        ({"column": "gt"}, "require scale"),
        ({"column": "gt", "scale": 1}, "scale"),
        ({"column": "gt", "scale": 2.0}, "scale"),
        ({"column": "image", "scale": 2}, "scale requires"),
    ],
)
def test_invalid_training_source(kwargs: dict, message: str) -> None:
    """Reject invalid training source selections before loading data.

    Args:
        kwargs (dict): Invalid TrainingSource fields.
        message (str): Expected validation error fragment.
    """
    with pytest.raises(ValueError, match=message):
        TrainingSource("ChangyuLiu/ImageNet", "train", **kwargs)


def test_data_config_requires_valid_sources(sample_config: Config) -> None:
    """Require at least one uniquely named training source.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    source = sample_config.data.train[0]
    assert replace(sample_config.data, train=source).train == (source,)
    with pytest.raises(ValueError, match="at least one"):
        replace(sample_config.data, train=())
    with pytest.raises(ValueError, match="unique"):
        replace(sample_config.data, train=(source, source))


def test_resume_settings(sample_config: Config) -> None:
    """Allow only operational changes and a new epoch target.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = sample_config
    other = replace(
        cfg,
        train=replace(cfg.train, epochs=3, log_interval=4),
        data=replace(cfg.data, workers=1),
        model=replace(cfg.model, initial_weights="x.pt"),
    )
    assert cfg.build_resume_settings() == other.build_resume_settings()
    assert cfg.build_resume_settings() != replace(cfg, optimizer=replace(cfg.optimizer, lr=1e-3)).build_resume_settings()
    assert (
        cfg.build_resume_settings()
        != replace(cfg, evaluation=EvaluationConfig(sample_config.evaluation.benchmarks, paper=True)).build_resume_settings()
    )


def test_model_defaults_and_validation() -> None:
    """Expose fixed luminance channels and validate extra model fields."""
    model = ModelConfig()
    assert model.channels == 128 and model.growth_channels == 16 and model.num_blocks == 8
    assert model.architecture["in_channels"] == model.architecture["out_channels"] == 1
    with pytest.raises(ValueError):
        ModelConfig(upscale_factor=1)
    with pytest.raises(ValueError):
        DataConfig(train=load_config().data.train, patch_size=6)
