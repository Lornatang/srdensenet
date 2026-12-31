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
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import encode_image, make_image_pair, write_shard

from srdensenet.config import BenchmarkSource, ModelConfig
from srdensenet.data.dataset import BenchmarkDataset, TrainingDataset, build_training_data, prepare_batch


def test_training_batches(sample_config):
    """Check deterministic crops and aligned luminance patches.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = sample_config
    loader, valid, meta = build_training_data(cfg, torch.device("cpu"))
    assert meta["train"]["num_images"] == 3 and len(valid["A"]) == 1 and len(valid["B"]) == 2
    loader.batch_sampler.epoch = 2
    first = next(iter(loader))
    torch.testing.assert_close(first["gt"], next(iter(loader))["gt"])
    lr, gt = prepare_batch(first, 8, 2, torch.device("cpu"))
    assert lr.shape == (2, 1, 4, 4) and gt.shape == (2, 1, 8, 8)
    assert lr.dtype == gt.dtype == torch.float32
    for image in (lr, gt):
        assert 0 <= image.min() <= image.max() <= 1
        assert 16 / 255 - 1e-5 <= image.min() and image.max() <= 235 / 255 + 1e-5


def test_distributed_partition(sample_config):
    """Give ranks unique rows, the same shape and full metadata, including empty validation partitions.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    parts = [build_training_data(sample_config, torch.device("cpu"), rank=r, world_size=2) for r in range(2)]
    assert parts[0][2] == parts[1][2] and not parts[1][1]["A"]
    for a, b in zip(parts[0][0], parts[1][0], strict=True):
        assert a["name"] != b["name"] and a["gt"].shape == b["gt"].shape
    with pytest.raises(ValueError, match="divisible"):
        build_training_data(sample_config, torch.device("cpu"), world_size=3)


def test_overlap_and_track_filter(sample_config):
    """Reject identical bytes across splits and missing HR tracks.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = sample_config
    with pytest.raises(ValueError, match="HR images"):
        TrainingDataset(replace(cfg, data=replace(cfg.data, hr_prefix="missing/")))
    path = Path(cfg.data.train.dataset)
    rows = [{"filename": f"{i}.png", "image": make_image_pair(value=i)["gt"]} for i in range(3)]
    write_shard(path, rows, "validation-00000-of-00001.parquet")
    with pytest.raises(ValueError, match="overlap"):
        build_training_data(cfg, torch.device("cpu"))


def test_select_or_generate_pairs(sample_config, tmp_path):
    """Use stored pairs for 2x and synthesize 8x pairs from the stored HR reference.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    cfg = sample_config
    source = cfg.evaluation.benchmarks[0]
    assert BenchmarkDataset(source, 2, False)[0]["lr"].shape == (3, 16, 20)
    rows = [make_image_pair(name="x.png", value=5, lr_size=(25, 30)), make_image_pair(scale=3), make_image_pair(scale=4)]
    root = tmp_path / "generated"
    write_shard(root, rows)
    pair = BenchmarkDataset(BenchmarkSource(str(root), expected_count=1), 8, True)[0]
    assert pair["lr"].shape == (3, 6, 7) and pair["gt"].shape == (3, 48, 56)
    assert pair["name"] == "x.png"
    assert replace(cfg, evaluation=replace(cfg.evaluation, paper=True)).generate_pairs
    pair = BenchmarkDataset(BenchmarkSource(str(root), expected_count=1), 2, True)[0]
    assert pair["lr"].shape == (3, 25, 30) and pair["gt"].shape == (3, 50, 60)


@pytest.mark.parametrize("problem", ["shard", "names", "size", "degradation", "scale", "count", "bytes", "traversal"])
def test_invalid_benchmarks(problem, tmp_path, sample_config):
    """Require complete shards, unambiguous names and decodable, aligned images.

    Args:
        problem (str): Defect introduced into the synthetic benchmark.
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    row = make_image_pair()
    if problem == "size":
        row["gt"] = make_image_pair(scale=3)["gt"]
    elif problem == "bytes":
        row["lr"]["bytes"] = b"invalid"
    elif problem == "traversal":
        row["filename"] = "../a.png"
    elif problem == "scale":
        row["scale"] = 2.0
    elif problem == "degradation":
        row["degradation"] = "unknown"
    rows = [row, row] if problem == "names" else [row]
    write_shard(tmp_path, rows, "test-00000-of-00002.parquet" if problem == "shard" else "test-00000-of-00001.parquet")
    source = BenchmarkSource(str(tmp_path), expected_count=2 if problem == "count" else None)
    with pytest.raises(ValueError):
        BenchmarkDataset(source, 2, False)[0]


def test_training_patch_alignment_for_all_scales(tmp_path):
    """Reject images that cannot supply one HR crop and patch sizes misaligned with the scale."""
    rows = [{"filename": "small.png", "image": encode_image(np.zeros((7, 7, 3), np.uint8))}]
    root = tmp_path / "small"
    write_shard(root, rows, "train-00000-of-00001.parquet")
    cfg = replace(
        load_config_for_data(root),
        data=replace(load_config_for_data(root).data, patch_size=8),
    )
    with pytest.raises(ValueError, match="too small"):
        TrainingDataset(cfg)[(0, 0, 0)]
    with pytest.raises(ValueError, match="divisible"):
        prepare_batch({"gt": torch.zeros(1, 3, 10, 10, dtype=torch.uint8)}, 10, 4, torch.device("cpu"))
    with pytest.raises(ValueError, match="square"):
        prepare_batch({"gt": torch.zeros(1, 3, 8, 10, dtype=torch.uint8)}, 8, 2, torch.device("cpu"))


def load_config_for_data(root):
    """Build a minimal training recipe pointing at a local snapshot.

    Args:
        root (Path): Snapshot root containing one training shard.

    Returns:
        Config: Recipe with default model dimensions and workers disabled.
    """
    from srdensenet.config import Config, DataConfig, DatasetSource, EvaluationConfig

    return Config(
        model=ModelConfig(upscale_factor=2),
        data=DataConfig(train=DatasetSource(str(root), "train"), hr_prefix="", expected_count=1, batch_size=1, workers=0),
        evaluation=EvaluationConfig((BenchmarkSource("example/Set5"),)),
    )
