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
import random
import re
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets.arrow_dataset import Dataset as ArrowDataset
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset, Sampler, default_collate

from srdensenet.config import BenchmarkSource, Config, DatasetSource
from srdensenet.utils.image import bgr_to_tensor, bicubic_downsample, rgb_to_y


class _ParquetDataset(Dataset):
    """Read a complete split of numbered Parquet shards into memory-mapped Arrow tables."""

    columns: tuple[str, ...]

    def __init__(self, source: DatasetSource, columns: tuple[str, ...] | None = None) -> None:
        """Validate the split and select the columns required by its dataset.

        Args:
            source (DatasetSource): Hub repository or local snapshot and split.
            columns (tuple[str, ...] | None): Required columns. Defaults to the class attribute.

        Raises:
            FileNotFoundError: If the snapshot or the requested split is missing.
            ValueError: If the shard sequence, schema or filenames are invalid.
        """
        if columns is not None:
            self.columns = columns
        root = Path(source.dataset)
        revision = None
        if not root.is_dir():
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", source.dataset):
                raise FileNotFoundError(f"Snapshot directory not found: {root}")
            root = Path(
                snapshot_download(source.dataset, repo_type="dataset", revision=source.revision, allow_patterns=[f"data/{source.split}-*.parquet"])
            )
            revision = root.name
        elif source.revision is not None:
            raise ValueError("Omit revision for local snapshots")
        folder = Path(root, "data")
        paths = sorted(folder.glob(f"{source.split}-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No numbered Parquet shards for split {source.split!r} in {folder}")
        required = set(self.columns)
        images = required.intersection({"image", "lr", "gt"})
        digests = {}
        for index, path in enumerate(paths):
            if path.name != f"{source.split}-{index:05d}-of-{len(paths):05d}.parquet":
                raise ValueError(f"Incomplete or inconsistent shard set for {source.split} at {path}")
            schema = pq.read_schema(path)
            if missing := required.difference(schema.names):
                raise ValueError(f"{path} missing columns: {sorted(missing)}")
            for name in images:
                image = schema.field(name).type
                if not pa.types.is_struct(image) or image.get_field_index("bytes") < 0:
                    raise ValueError(f"Expected embedded {name}.bytes in {path}")
            if "scale" in required and not pa.types.is_integer(schema.field("scale").type):
                raise ValueError(f"Expected integer scale in {path}")
            with path.open("rb") as handle:
                digests[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
        self.rows = ArrowDataset.from_parquet([str(p) for p in paths], split=source.split, columns=list(self.columns), batch_size=64)
        self.names = self.rows.data.column("filename").to_pylist()
        if not self.names or any(not isinstance(n, str) or not n or "\\" in n or ".." in n.split("/") or Path(n).is_absolute() for n in self.names):
            raise ValueError(f"Invalid or empty filename list in {root}")
        self.metadata = {"dataset": source.dataset, "revision": revision, "split": source.split, "sha256": digests, "rows": len(self.names)}

    def __len__(self) -> int:
        """Count the selected rows.

        Returns:
            int: Number of samples in this partition.
        """
        return len(self.names)

    def fingerprints(self, columns: tuple[str, ...], indices: list[int]) -> set[bytes]:
        """Identify exact duplicates across splits without decoding every training image.

        Args:
            columns (tuple[str, ...]): Image columns to compare across splits.
            indices (list[int]): Selected row indices in the snapshot.

        Returns:
            set[bytes]: SHA-256 digests of the selected encoded images.
        """
        return {hashlib.sha256(self._image_bytes(column, i)).digest() for column in columns for i in indices}

    def _image_bytes(self, column: str, index: int) -> bytes:
        """Require the file payload in the snapshot, ignoring external image paths.

        Args:
            column (str): Embedded image column in the Arrow table.
            index (int): Row index in the selected split.

        Returns:
            bytes: Embedded file payload for the selected row.

        Raises:
            ValueError: If the image bytes are missing.
        """
        data = self.rows.data.column(column)[index].as_py()
        if not data or not data["bytes"]:
            raise ValueError(f"Missing {column} bytes for {self.names[index]}")
        return data["bytes"]

    def _decode_image(self, column: str, index: int) -> np.ndarray:
        """Decode one embedded image without extracting a file.

        Args:
            column (str): Image column to read, such as ``image``, ``lr`` or ``gt``.
            index (int): Row index within the selected split.

        Returns:
            np.ndarray: Unsigned 8-bit image in HWC layout and BGR channel order.

        Raises:
            ValueError: If the image bytes are missing or OpenCV cannot decode them.
        """
        name = self.names[index]
        image = cv2.imdecode(np.frombuffer(self._image_bytes(column, index), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {column} for {name}")
        return image


class BatchSampler(Sampler[list[tuple[int, int, int]]]):
    """Sample distinct originals per global step and divide that batch across ranks."""

    def __init__(self, config: Config, count: int, rank: int, world_size: int) -> None:
        """Keep step identity in each index so persistent workers can replay a resumed run.

        Args:
            config (Config): Validated training and evaluation settings.
            count (int): Number of training originals available to the sampler.
            rank (int): Index of this process in the training group.
            world_size (int): Number of processes sharing the global batch.

        Raises:
            ValueError: If the global batch cannot be partitioned into full, distinct samples.
        """
        self.count = count
        self.batch = config.data.batch_size
        self.seed = config.train.seed
        self.steps = count // self.batch
        self.epoch = 0
        self.rank, self.world_size = rank, world_size
        if self.batch > count or not self.steps or not 0 <= rank < world_size or self.batch % world_size:
            raise ValueError("Require a full global batch divisible by world_size and a valid rank")

    def __len__(self) -> int:
        """Return the fixed iteration budget.

        Returns:
            int: Number of full global batches in one epoch.
        """
        return self.steps

    def __iter__(self) -> Iterator[list[tuple[int, int, int]]]:
        """Give every rank the same ordered draws before partitioning.

        Yields:
            list[tuple[int, int, int]]: Rank-local (original, epoch, step) indices.
        """
        rng = random.Random(f"{self.seed}:{self.epoch}")
        indices = rng.sample(range(self.count), self.batch * self.steps)
        for step in range(self.steps):
            draw = indices[step * self.batch : (step + 1) * self.batch]
            yield [(i, self.epoch, step) for i in draw[self.rank :: self.world_size]]


class TrainingDataset(Dataset):
    """Select HR originals from one or more training sources, preserving the image bytes in Arrow caches."""

    def __init__(self, config: Config) -> None:
        """Load each training source, filter its HR rows and verify the number of originals.

        Args:
            config (Config): Validated training and evaluation settings.

        Raises:
            ValueError: If a source selects no rows, has duplicate names or the wrong count.
        """
        data = config.data
        self.parts: list[_ParquetDataset] = []
        self.columns: list[str] = []
        self.selected: list[list[int]] = []
        self.samples: list[tuple[int, int]] = []
        sources_metadata: list[dict] = []
        seen_names: set[str] = set()
        for source in data.train:
            required = ("filename", "image") if source.column == "image" else ("filename", "scale", "gt")
            part = _ParquetDataset(source, required)
            if source.column == "gt":
                factors = part.rows.data.column("scale").to_pylist()
                indices = [i for i, factor in enumerate(factors) if factor == source.scale]
            else:
                indices = list(range(len(part)))
            if source.hr_prefix:
                indices = [i for i in indices if part.names[i].startswith(source.hr_prefix)]
            if not indices or source.expected_count is not None and len(indices) != source.expected_count:
                raise ValueError(f"{source.name} expected {source.expected_count or 'some'} HR images, found {len(indices)}")
            for row in indices:
                name = part.names[row].casefold()
                if name in seen_names:
                    raise ValueError("Duplicate training image name")
                seen_names.add(name)
            part_index = len(self.parts)
            self.parts.append(part)
            self.columns.append(source.column)
            self.selected.append(indices)
            self.samples.extend((part_index, row) for row in indices)
            sources_metadata.append(
                {
                    **part.metadata,
                    "column": source.column,
                    "hr_prefix": source.hr_prefix,
                    "scale": source.scale,
                    "expected_count": source.expected_count,
                    "num_images": len(indices),
                }
            )
        self.metadata = {"sources": sources_metadata, "num_images": len(self.samples)}
        self.size, self.seed = data.patch_size, config.train.seed

    def __len__(self) -> int:
        """Count HR originals.

        Returns:
            int: Number of matching training originals.
        """
        return len(self.samples)

    def __getitem__(self, index: tuple[int, int, int]) -> dict:
        """Sample a repeatable augmented HR crop for the global batch.

        Short axes are padded by repeating the boundary pixels before cropping.

        Args:
            index (tuple[int, int, int]): Index of the original, epoch number and global step within the epoch.

        Returns:
            dict: Augmented RGB crop and source name.
        """
        i, epoch, step = index
        part_index, row = self.samples[i]
        part = self.parts[part_index]
        name = part.names[row]
        rng = random.Random(f"{self.seed}:{epoch}:{step}:{name}")
        image = np.rot90(part._decode_image(self.columns[part_index], row), rng.randrange(4))
        h, w = image.shape[:2]
        if min(h, w) < self.size:
            image = cv2.copyMakeBorder(image, 0, max(0, self.size - h), left=0, right=max(0, self.size - w), borderType=cv2.BORDER_REPLICATE)
        y, x = rng.randrange(image.shape[0] - self.size + 1), rng.randrange(image.shape[1] - self.size + 1)
        patch = image[y : y + self.size, x : x + self.size]
        if rng.random() < 0.5:
            patch = np.flipud(patch)
        if rng.random() < 0.5:
            patch = np.fliplr(patch)
        return {"gt": bgr_to_tensor(patch, normalize=False), "name": name}

    def fingerprints(self) -> set[bytes]:
        """Identify exact duplicates across all training sources and splits.

        Returns:
            set[bytes]: SHA-256 digests of the selected encoded training images.
        """
        digests: set[bytes] = set()
        for part, column, rows in zip(self.parts, self.columns, self.selected, strict=True):
            digests.update(part.fingerprints((column,), rows))
        return digests


class BenchmarkDataset(_ParquetDataset):
    """Read a stored integer pair or synthesize a pair from the HR reference."""

    columns = ("filename", "lr", "gt", "scale", "degradation")

    def __init__(self, source: BenchmarkSource, scale: int, generate_pairs: bool) -> None:
        """Select stored pairs or the highest-coverage HR reference for synthesis.

        Args:
            source (BenchmarkSource): Snapshot, split and checks for this benchmark.
            scale (int): Integer network upscaling factor.
            generate_pairs (bool): Synthesize LR from the smallest stored scale reference.

        Raises:
            ValueError: If the stored pairs fail the degradation, size or filename checks.
        """
        super().__init__(source)
        self.scale = scale
        self.generate_pairs = generate_pairs
        factors = self.rows.data.column("scale").to_pylist()
        methods = self.rows.data.column("degradation").to_pylist()
        selected = min(factors) if generate_pairs else scale
        self.indices = [i for i, factor in enumerate(factors) if factor == selected]
        if not self.indices or source.expected_count is not None and len(self) != source.expected_count:
            raise ValueError(f"{source.name} expected {source.expected_count or 'some'} pairs, found {len(self)}")
        if any(methods[i] != source.degradation for i in self.indices):
            raise ValueError(f"{source.name} requires {source.degradation} degradation")
        names = [self.names[i] for i in self.indices]
        if any(Path(n).name != n or n in ("", ".", "..") for n in names) or len({n.casefold() for n in names}) != len(names):
            raise ValueError(f"Invalid or duplicate filename in {source.name}")

    def __len__(self) -> int:
        """Count image pairs at the selected scale.

        Returns:
            int: Number of selected pairs.
        """
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        """Return exact-scale RGB LR and GT tensors.

        Args:
            index (int): Index within the selected scale and degradation.

        Returns:
            dict: Aligned CHW RGB tensors in [0, 1] and their shared filename.

        Raises:
            ValueError: If image dimensions disagree with the requested scale.
        """
        row = self.indices[index]
        name = self.names[row]
        if self.generate_pairs:
            gt = bgr_to_tensor(self._decode_image("gt", row))
            height, width = (side // self.scale * self.scale for side in gt.shape[-2:])
            if height == 0 or width == 0:
                raise ValueError(f"Image too small for scale {self.scale}: {name}")
            gt = gt[..., :height, :width]
            lr = bicubic_downsample(gt, self.scale)
        else:
            lr = bgr_to_tensor(self._decode_image("lr", row))
            gt = bgr_to_tensor(self._decode_image("gt", row))
            if gt.shape[-2:] != tuple(side * self.scale for side in lr.shape[-2:]):
                raise ValueError(f"Image size mismatch at scale {self.scale}: {name}")
        return {"lr": lr, "gt": gt, "name": name}


def _initialize_worker(worker_id: int) -> None:
    """Limit each loader worker to one OpenCV thread and one PyTorch thread.

    Args:
        worker_id (int): Worker index supplied by the DataLoader.
    """
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def build_training_data(
    config: Config,
    device: torch.device,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[DataLoader, dict[str, list[dict]], dict]:
    """Build a sharded training loader and cache full-image pairs by benchmark and shape.

    Args:
        config (Config): Recipe defining the training split, validation benchmarks and batch sizes.
        device (torch.device): Target device for the batches.
        rank (int): Process index within the training group.
        world_size (int): Number of processes sharing a global batch.

    Returns:
        tuple[DataLoader, dict[str, list[dict]], dict]: Training loader, cached benchmark batches and
            identical dataset metadata on every rank.

    Raises:
        ValueError: If the global batch cannot be split evenly or the partition is too small.
    """
    data = config.data
    if not 0 <= rank < world_size or data.batch_size % world_size:
        raise ValueError("Use a valid rank and a global batch_size divisible by world_size")
    train_data = TrainingDataset(config)
    pin = device.type == "cuda"
    sampler = BatchSampler(config, len(train_data), rank, world_size=world_size)
    training = DataLoader(
        train_data,
        batch_sampler=sampler,
        num_workers=data.workers,
        persistent_workers=data.workers > 0,
        prefetch_factor=data.prefetch_factor if data.workers else None,
        multiprocessing_context="spawn" if data.workers else None,
        generator=torch.Generator().manual_seed(config.train.seed + rank),
        pin_memory=pin,
        worker_init_fn=_initialize_worker,
    )

    validation: dict[str, list[dict]] = {}
    benchmarks = {}
    originals = train_data.fingerprints()
    for source in config.evaluation.benchmarks:
        dataset = BenchmarkDataset(source, config.model.upscale_factor, config.generate_pairs)
        if originals.intersection(dataset.fingerprints(("gt", "lr"), dataset.indices)):
            raise ValueError(f"Training images overlap with {source.name}")
        benchmarks[source.name] = {**dataset.metadata, "num_images": len(dataset)}
        # Keep every benchmark on every rank for reductions, even when this rank has no pairs.
        validation[source.name] = []
        groups: dict[torch.Size, list[dict]] = {}
        for index in range(rank, len(dataset), world_size):
            pair = dataset[index]
            groups.setdefault(pair["gt"].shape, []).append(pair)
        for group in groups.values():
            for start in range(0, len(group), data.validation_batch_size):
                batch = default_collate(group[start : start + data.validation_batch_size])
                if pin:
                    batch["gt"] = batch["gt"].pin_memory()
                    batch["lr"] = batch["lr"].pin_memory()
                validation[source.name].append(batch)
    return training, validation, {"train": train_data.metadata, "benchmarks": benchmarks}


def prepare_batch(batch: dict, patch_size: int, scale: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Downsample HR patches to LR RGB, then convert both to BT.601 luminance.

    Args:
        batch (dict): Collated HR crops in uint8 RGB.
        patch_size (int): Configured HR patch side in pixels.
        scale (int): Integer upscaling factor of the network.
        device (torch.device): Device on which to place the result.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Normalized LR and GT luminance batches.

    Raises:
        ValueError: If the patch is not square or dimensions are not divisible by the scale.
    """
    gt = batch["gt"].to(device, non_blocking=True).float().div_(255)
    if gt.shape[-2:] != (patch_size, patch_size):
        raise ValueError("Expected square HR patches matching patch_size")
    lr = bicubic_downsample(gt, scale)
    return rgb_to_y(lr), rgb_to_y(gt)
