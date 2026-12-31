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
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import encode_image, make_image_pair, write_shard

from srdensenet.config import BenchmarkSource, Config, ModelConfig, TrainingSource, load_config
from srdensenet.data.dataset import BatchSampler, BenchmarkDataset, TrainingDataset, build_training_data, prepare_batch


def test_imagenet_epoch_coverage() -> None:
    """Visit every training image once across all ranks in a default epoch."""
    config = load_config()
    count = config.data.train[0].expected_count
    assert count == 100_000
    samplers = [BatchSampler(config, count, rank, world_size=2) for rank in range(2)]
    assert all(len(sampler) == 3125 for sampler in samplers)
    indices = [index for sampler in samplers for batch in sampler for index, _, _ in batch]
    assert sorted(indices) == list(range(count))


def test_training_batches(sample_config: Config) -> None:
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
    lr, gt = prepare_batch(first, 8, 2, device=torch.device("cpu"))
    assert lr.shape == (2, 1, 4, 4) and gt.shape == (2, 1, 8, 8)
    assert lr.dtype == gt.dtype == torch.float32
    for image in (lr, gt):
        assert 0 <= image.min() <= image.max() <= 1
        assert 16 / 255 - 1e-5 <= image.min() and image.max() <= 235 / 255 + 1e-5


def test_distributed_partition(sample_config: Config) -> None:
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


def test_overlap_and_track_filter(sample_config: Config) -> None:
    """Reject identical bytes across splits and missing HR tracks.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
    """
    cfg = sample_config
    source = cfg.data.train[0]
    with pytest.raises(ValueError, match="HR images"):
        TrainingDataset(replace(cfg, data=replace(cfg.data, train=(replace(source, hr_prefix="missing/"),))))
    path = Path(source.dataset)
    rows = [{"filename": f"{i}.png", "image": make_image_pair(value=i)["gt"]} for i in range(3)]
    write_shard(path, rows, "validation-00000-of-00001.parquet")
    with pytest.raises(ValueError, match="overlap"):
        build_training_data(cfg, torch.device("cpu"))


def test_multiple_training_sources(sample_config: Config, tmp_path: Path) -> None:
    """Combine raw and paired training sources while filtering pair scale.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for the multi-source snapshots.
    """
    rng = np.random.default_rng(11)
    raw = tmp_path / "T91"
    paired = tmp_path / "BSD200"
    raw_rows = [{"filename": f"t{i}.png", "image": encode_image(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))} for i in range(1, 3)]
    paired_rows = []
    for name in ("100075.png", "100080.png"):
        for scale in (2, 4):
            paired_rows.append({"filename": name, "scale": scale, "gt": encode_image(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))})
    write_shard(raw, raw_rows, "train-00000-of-00001.parquet")
    write_shard(paired, paired_rows, "test-00000-of-00001.parquet")
    sources = (
        TrainingSource(str(raw), "train", expected_count=2),
        TrainingSource(str(paired), "test", column="gt", scale=2, expected_count=2),
    )
    cfg = replace(sample_config, data=replace(sample_config.data, train=sources))
    dataset = TrainingDataset(cfg)
    assert len(dataset) == 4
    assert dataset.metadata["num_images"] == 4
    assert [source["num_images"] for source in dataset.metadata["sources"]] == [2, 2]
    assert [source["column"] for source in dataset.metadata["sources"]] == ["image", "gt"]
    assert [source["scale"] for source in dataset.metadata["sources"]] == [None, 2]
    selected_gt = {hashlib.sha256(paired_rows[i]["gt"]["bytes"]).digest() for i in (0, 2)}
    excluded_gt = {hashlib.sha256(paired_rows[i]["gt"]["bytes"]).digest() for i in (1, 3)}
    fingerprints = dataset.fingerprints()
    assert len(fingerprints) == 4 and selected_gt <= fingerprints and not excluded_gt & fingerprints
    loader, _, metadata = build_training_data(cfg, torch.device("cpu"))
    assert metadata["train"]["num_images"] == 4
    first = next(iter(loader))
    assert first["gt"].shape == (2, 3, 8, 8)
    with pytest.raises(ValueError, match="HR images"):
        TrainingDataset(replace(cfg, data=replace(cfg.data, train=(replace(sources[1], scale=3),))))


def test_select_or_generate_pairs(sample_config: Config, tmp_path: Path) -> None:
    """Read stored pairs by scale and regenerate pairs for the paper protocol.

    Args:
        sample_config (Config): Small model, synthetic training originals and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    cfg = sample_config
    source = cfg.evaluation.benchmarks[0]
    assert BenchmarkDataset(source, 2, False)[0]["lr"].shape == (3, 16, 20)
    stored = BenchmarkDataset(source, 8, False)[0]
    assert stored["lr"].shape == (3, 16, 20) and stored["gt"].shape == (3, 128, 160)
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
def test_invalid_benchmarks(problem: str, tmp_path: Path, sample_config: Config) -> None:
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


def test_training_patch_alignment_for_all_scales(tmp_path: Path) -> None:
    """Pad small images at the edges and reject patch sizes misaligned with the scale.

    Args:
        tmp_path (Path): Temporary directory for this test.
    """
    rows = [{"filename": "small.png", "image": encode_image(np.full((7, 7, 3), 73, np.uint8))}]
    root = tmp_path / "small"
    write_shard(root, rows, "train-00000-of-00001.parquet")
    cfg = replace(load_config_for_data(root), data=replace(load_config_for_data(root).data, patch_size=8))
    crop = TrainingDataset(cfg)[(0, 0, 0)]["gt"]
    assert crop.shape == (3, 8, 8) and torch.all(crop == 73)
    with pytest.raises(ValueError, match="divisible"):
        prepare_batch({"gt": torch.zeros(1, 3, 10, 10, dtype=torch.uint8)}, 10, 4, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="square"):
        prepare_batch({"gt": torch.zeros(1, 3, 8, 10, dtype=torch.uint8)}, 8, 2, device=torch.device("cpu"))


def load_config_for_data(root: Path) -> Config:
    """Build a minimal training recipe pointing at a local snapshot.

    Args:
        root (Path): Snapshot root containing one training shard.

    Returns:
        Config: Recipe with default model dimensions and workers disabled.
    """
    from srdensenet.config import Config, DataConfig, EvaluationConfig, TrainingSource

    return Config(
        model=ModelConfig(upscale_factor=2),
        data=DataConfig(train=(TrainingSource(str(root), "train", expected_count=1),), batch_size=1, workers=0),
        evaluation=EvaluationConfig((BenchmarkSource("example/Set5"),)),
    )
