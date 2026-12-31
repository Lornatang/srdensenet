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
import csv
import random
from collections.abc import Callable
from concurrent.futures import Executor, Future
from copy import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from shutil import copyfile
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from srdensenet.config import ModelConfig
from srdensenet.models.networks import SRDenseNet

from .files import stage_output_file

MODEL_KIND = "srdensenet.model.v1"
TRAINING_KIND = "srdensenet.training.v1"


@dataclass
class TrainingProgress:
    """Track training progress and validation scores across checkpoints.

    Attributes:
        epoch (int): Number of completed epochs.
        step (int): Number of training batches processed.
        updates (int): Number of successful optimizer steps.
        psnr (float): Latest validation PSNR in decibels.
        ssim (float): Latest validation SSIM.
        best_psnr (float): Highest recorded PSNR in decibels.
        best_ssim (float): Highest recorded SSIM.
    """

    epoch: int = 0
    step: int = 0
    updates: int = 0
    psnr: float = 0.0
    ssim: float = 0.0
    best_psnr: float = float("-inf")
    best_ssim: float = float("-inf")

    def finish_epoch(self, psnr: float, ssim: float) -> list[str]:
        """Complete an epoch and update each metric's best score independently.

        Args:
            psnr (float): Mean validation PSNR in decibels.
            ssim (float): Mean validation SSIM.

        Returns:
            list[str]: Selection metrics whose best weights should be updated.
        """
        self.epoch += 1
        self.psnr, self.ssim = psnr, ssim
        improved = []
        if psnr > self.best_psnr:
            self.best_psnr = psnr
            improved.append("psnr")
        if ssim > self.best_ssim:
            self.best_ssim = ssim
            improved.append("ssim")
        return improved


def _save_atomic(path: Path, payload: dict) -> None:
    """Publish a complete file only after serialization succeeds.

    Args:
        path (Path): Destination file.
        payload (dict): Tensors and primitive metadata.
    """
    with stage_output_file(path) as temporary:
        torch.save(payload, temporary)


@dataclass
class TrainingRecords:
    """Keep the committed metric rows and best model snapshots together.

    Attributes:
        rows: One immutable row per completed epoch.
        best: Portable CPU weights indexed by the metric that selected them.
    """

    rows: list[dict] = field(default_factory=list)
    best: dict[str, dict] = field(default_factory=dict)

    def save_artifacts(self, run: Path, selection: str, improved: list[str] | None = None) -> None:
        """Publish derived files after committing last.pt, or rebuild them on resume.

        Args:
            run (Path): Experiment directory.
            selection (str): Metric selecting best.pt.
            improved (list[str] | None, optional): Newly improved metrics. Omit to restore every best file and the entire CSV.
        """
        for metric in self.best if improved is None else improved:
            weights = Path(run, f"best_{metric}.pt")
            _save_atomic(weights, self.best[metric])
            if selection == metric:
                with stage_output_file(Path(run, "best.pt")) as temporary:
                    copyfile(weights, temporary)

        path = Path(run, "metrics.csv")
        fields = list(self.rows[0])
        if improved is None or len(self.rows) == 1:
            with stage_output_file(path) as temporary, temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(self.rows)
        else:
            with path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=fields).writerow(self.rows[-1])


def _build_weights_payload(model: SRDenseNet, parameters: dict) -> dict:
    """Keep architecture and portable inference tensors together.

    Args:
        model (SRDenseNet): Unwrapped network that defines the exported architecture.
        parameters (dict): Parameters and buffers of the selected evaluation model.

    Returns:
        dict: Standalone model kind, architecture and evaluation state.
    """
    return {"kind": MODEL_KIND, "architecture": model.architecture, "parameters": parameters}


def save_weights(path: Path, model: SRDenseNet) -> None:
    """Export a trained network without its optimizer or training history.

    Args:
        path (Path): Destination path for the completed file.
        model (SRDenseNet): Unwrapped network that defines the exported architecture.
    """
    _save_atomic(path, _build_weights_payload(model, model.state_dict()))


def load_model(path: str | Path, device: torch.device) -> SRDenseNet:
    """Strictly load a standalone model export.

    Args:
        path (str | Path): Released SRDenseNet weights or a standalone experiment export.
        device (torch.device): Device on which to place the result.

    Returns:
        SRDenseNet: Strictly loaded network in evaluation mode.

    Raises:
        ValueError: If the export format, architecture or tensor shapes are invalid.
    """
    path = Path(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(data, dict)
        or data.get("kind") != MODEL_KIND
        or not isinstance(data.get("architecture"), dict)
        or not isinstance(data.get("parameters"), dict)
    ):
        raise ValueError(f"Expected standalone SRDenseNet weights at {path}")
    architecture = data["architecture"]
    expected = {"in_channels", "out_channels", "upscale_factor", "channels", "growth_channels", "num_blocks"}
    if set(architecture) != expected or architecture["in_channels"] != 1 or architecture["out_channels"] != 1:
        raise ValueError("Invalid model architecture in weights")
    try:
        config = ModelConfig(
            upscale_factor=architecture["upscale_factor"],
            channels=architecture["channels"],
            growth_channels=architecture["growth_channels"],
            num_blocks=architecture["num_blocks"],
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid model architecture in weights") from error
    model = SRDenseNet(**config.architecture)
    state = data["parameters"]
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Weights do not match SRDenseNet architecture: {path}") from error
    return model.to(device).eval()


def initialize_model(config: ModelConfig, resume: Path | None) -> SRDenseNet:
    """Build the network or start from matching standalone weights.

    Args:
        config (ModelConfig): Architecture and optional starting weights for a new run.
        resume (Path | None): Full checkpoint path. When set, skip loading initial weights.

    Returns:
        SRDenseNet: Model ready for training or restoration of a full checkpoint.

    Raises:
        ValueError: If the weights do not match the requested architecture.
    """
    if resume or not config.initial_weights:
        return SRDenseNet(**config.architecture)
    model = load_model(Path(config.initial_weights), torch.device("cpu"))
    if model.architecture != config.architecture:
        raise ValueError("Initial model architecture does not match the recipe")
    return model.train()


def capture_rng(device: torch.device) -> dict[str, Any]:
    """Encode RNGs using only primitives and tensors supported by weights_only.

    Args:
        device (torch.device): Training device whose CUDA stream state should be captured.

    Returns:
        dict[str, Any]: Python, NumPy, CPU and optional CUDA random states.
    """
    name, keys, pos, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, np.asarray(keys).tolist(), pos, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state: dict[str, Any], device: torch.device) -> None:
    """Restore streams after construction and before creating the next epoch iterator.

    Args:
        state (dict[str, Any]): Random streams captured at an epoch boundary.
        device (torch.device): Training device whose random stream should be restored.
    """
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _snapshot_to_cpu(value: Any) -> Any:
    """Detach a checkpoint tree from live parameters and optimizer buffers.

    Args:
        value (Any): Nested state dictionaries, sequences, tensors or scalar metadata.

    Returns:
        Any: Independent host storage. Wait for queued CUDA copies before reading it.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True, non_blocking=True)
    if isinstance(value, dict):
        result = copy(value)
        for key, item in value.items():
            result[key] = _snapshot_to_cpu(item)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot_to_cpu(item) for item in value)
    return value


def _write_checkpoint(path: Path, payload: dict, improved: list[str], report: Callable[[dict], None] | None) -> None:
    """Write the recovery point before updating any derived files.

    Args:
        path (Path): Full checkpoint destination.
        payload (dict): Independent CPU snapshot.
        improved (list[str]): Metrics whose best weights changed in this epoch.
        report (Callable[[dict], None] | None): Log the committed row on the writer thread.
    """
    _save_atomic(path, payload)
    records = TrainingRecords(payload["rows"], payload["best"])
    records.save_artifacts(path.parent, payload["settings"]["evaluation"]["selection_metric"], improved)
    if report is not None:
        report(records.rows[-1])


def save_checkpoint(
    path: Path,
    progress: TrainingProgress,
    components: dict,
    settings: dict,
    *,
    executor: Executor,
    rank: int,
    records: TrainingRecords,
    improved: list[str],
    report: Callable[[dict], None] | None = None,
) -> Future[None] | None:
    """Collect random streams and publish one consistent epoch snapshot on rank zero.

    Args:
        path (Path): Checkpoint destination.
        progress (TrainingProgress): Epoch, step and validation history.
        components (dict): Unwrapped models, optimizers, schedulers, EMA and gradient scaler.
        settings (dict): Training settings that must agree on resume.
        executor (Executor): Background writer for an independent host snapshot.
        rank (int): Global rank contributing its random state.
        records (TrainingRecords): Epoch metrics and best snapshots for the current run.
        improved (list[str]): Metrics whose best weights changed in this epoch.
        report (Callable[[dict], None] | None, optional): Optional logger for a committed epoch.

    Returns:
        Future[None] | None: Pending write on the primary rank, or None on other ranks.
    """
    cuda = settings["device_type"] == "cuda"
    rng = capture_rng(torch.device(settings["device_type"]))
    world_size = settings["world_size"]
    streams: list[Any] | None = [rng]
    if world_size > 1:
        streams = [None] * world_size if rank == 0 else None
        dist.gather_object(rng, streams, dst=0)
        if streams is None:
            return None
    payload = {
        "kind": TRAINING_KIND,
        "settings": settings,
        "progress": asdict(progress),
        "states": {name: component.state_dict() for name, component in components.items()},
        "rank_rng": streams,
    }
    snapshot = _snapshot_to_cpu(payload)
    if cuda:
        # Wait once for all nonblocking copies before the writer reads host memory.
        torch.cuda.current_stream().synchronize()
    if improved:
        states = snapshot["states"]
        parameters = states["model"]
        if "ema" in states:
            parameters = {key.removeprefix("module."): value for key, value in states["ema"].items() if key.startswith("module.")}
        weights = _build_weights_payload(components["model"], parameters)
        records.best.update(dict.fromkeys(improved, weights))
    snapshot["rows"] = records.rows.copy()
    snapshot["best"] = records.best.copy()
    return executor.submit(_write_checkpoint, path, snapshot, improved, report)


def load_checkpoint(path: Path, components: dict, settings: dict, *, rank: int) -> tuple[TrainingProgress, TrainingRecords]:
    """Restore all components and random streams together.

    Args:
        path (Path): Full training checkpoint.
        components (dict): Objects to update in place.
        settings (dict): Expected training settings.
        rank (int): Global rank whose random state should be restored.

    Returns:
        tuple[TrainingProgress, TrainingRecords]: Progress at the last completed epoch and its records.
            Only rank zero keeps the history.

    Raises:
        ValueError: If the training state is incomplete or the settings or component names differ.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(data, dict)
        or data.get("kind") != TRAINING_KIND
        or data.get("settings") != settings
        or not isinstance(data.get("progress"), dict)
        or not isinstance(data.get("states"), dict)
        or data["states"].keys() != components.keys()
        or not isinstance(data.get("rank_rng"), list)
        or len(data["rank_rng"]) != settings["world_size"]
        or not isinstance(data.get("rows"), list)
        or not data["rows"]
        or len(data["rows"]) != data["progress"].get("epoch")
        or not isinstance(data.get("best"), dict)
        or settings["evaluation"]["selection_metric"] not in data["best"]
        or settings.get("steps_per_epoch", 0) <= 0
    ):
        raise ValueError(f"Checkpoint does not match the training configuration: {path}")
    model = components["model"]
    state = model.state_dict()
    for metric, weights in data["best"].items():
        if (
            metric not in ("psnr", "ssim")
            or weights.get("kind") != MODEL_KIND
            or weights.get("architecture") != model.architecture
            or weights.get("parameters", {}).keys() != state.keys()
            or any(weights["parameters"][key].shape != value.shape for key, value in state.items())
        ):
            raise ValueError("Invalid best model in checkpoint")
    progress = TrainingProgress(**data["progress"])
    if (
        progress.step != progress.epoch * settings["steps_per_epoch"]
        or not 0 < progress.updates <= progress.step
        or progress.best_psnr != max(row["psnr"] for row in data["rows"])
        or progress.best_ssim != max(row["ssim"] for row in data["rows"])
        or data["states"]["scheduler"]["last_epoch"] != progress.epoch
        or any(row.get("epoch") != i for i, row in enumerate(data["rows"], 1))
        or any(data["rows"][-1].get(k) != v for k, v in data["progress"].items())
    ):
        raise ValueError("Inconsistent checkpoint progress")
    for name, component in components.items():
        component.load_state_dict(data["states"][name])
    optimizer = components["optimizer"]
    for parameter in components["model"].parameters():
        state = optimizer.state.get(parameter, {})
        if (
            not state
            or any(key not in state or state[key].shape != parameter.shape for key in ("exp_avg", "exp_avg_sq"))
            or state["step"].item() != progress.updates
        ):
            raise ValueError("Invalid Adam moments or update count")
    if "ema" in components and int(components["ema"].n_averaged) != progress.updates:
        raise ValueError("Invalid EMA update count")
    if components["scheduler"].get_last_lr() != [group["lr"] for group in optimizer.param_groups]:
        raise ValueError("Invalid scheduler learning rate")
    records = TrainingRecords(data["rows"], data["best"]) if rank == 0 else TrainingRecords()
    restore_rng(data["rank_rng"][rank], torch.device(settings["device_type"]))
    return progress, records
