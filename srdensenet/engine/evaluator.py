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
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch
from torch import nn
from torch.utils.data import DataLoader

from srdensenet.config import BenchmarkSource, Config, load_config
from srdensenet.data.dataset import BenchmarkDataset
from srdensenet.metrics.quality import EvaluationResult, compute_psnr_ssim
from srdensenet.utils.checkpoint import load_model
from srdensenet.utils.files import WEIGHTS
from srdensenet.utils.image import bicubic_upsample, replace_luma, rgb_to_y, save_image, tensor_to_bgr

from .runtime import reduce_sum, select_device


@torch.inference_mode()
def evaluate_batches(
    model: nn.Module,
    loaders: Mapping[str, Iterable[dict]],
    config: Config,
    device: torch.device,
    output: Path | None = None,
    distributed: bool = False,
) -> EvaluationResult:
    """Measure luminance quality for a model in evaluation mode.

    Each dataset contributes equally to the overall mean, regardless of its
    image count. Predictions are scored as BT.601 Y against the Y reference
    and optionally saved as RGB with chroma from the bicubic-upsampled LR input.

    Args:
        model (nn.Module): Model on the evaluation device.
        loaders (Mapping[str, Iterable[dict]]): Named batches of RGB LR inputs, GT targets and filenames.
        config (Config): Recipe specifying the scale, border crop and loss settings.
        device (torch.device): Device for the image batches and score accumulators.
        output (Path | None, optional): Parent directory for per-dataset predictions.
        distributed (bool, optional): Sum each benchmark's scores and counts across disjoint rank partitions.

    Returns:
        EvaluationResult: Per-dataset counts and scores plus the mean of each metric.

    Raises:
        ValueError: If a loader is empty, a score is non-finite or a pair is invalid.
    """
    model.eval()
    scale = config.model.upscale_factor
    metrics = ["psnr", "ssim"]
    datasets = {}
    for name, loader in loaders.items():
        totals = torch.zeros(len(metrics) + 1, device=device, dtype=torch.float64)
        count = 0
        for batch in loader:
            lr = batch["lr"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            sr_y = model(rgb_to_y(lr)).clamp(0, 1)
            if config.evaluation.paper:
                sr_y = sr_y.mul(255).round().div_(255)
            gt_y = rgb_to_y(gt)
            scores = list(compute_psnr_ssim(sr_y, gt_y, scale, y_only=False))
            totals[:-1] += torch.stack(scores).sum(dim=1, dtype=torch.float64)
            count += len(sr_y)
            if output:
                sr_rgb = replace_luma(bicubic_upsample(lr, scale), sr_y)
                for filename, image in zip(batch["name"], sr_rgb, strict=True):
                    save_image(Path(output, name, filename), tensor_to_bgr(image))
        totals[-1] = count
        if distributed:
            totals = reduce_sum(totals)
        totals = totals.cpu()
        count = int(totals[-1].item())
        if not count or not torch.isfinite(totals).all():
            raise ValueError(f"Empty or non-finite scores for {name}")
        datasets[name] = dict(zip(metrics, (totals[:-1] / count).tolist(), strict=True), num_images=count)
    mean = {key: fmean(scores[key] for scores in datasets.values()) for key in metrics}
    return {"datasets": datasets, "mean": mean}


def evaluate(
    config: Config | str | Path = "srdensenet-x4",
    weights: str | Path | None = None,
    device: str = "auto",
    output: str | Path | None = None,
    *,
    datasets: list[str] | None = None,
    paper: bool | None = None,
) -> EvaluationResult:
    """Evaluate SRDenseNet on stored pairs or pairs synthesized from the HR reference.

    Args:
        config (Config | str | Path): Validated recipe or path to a YAML file.
        weights (str | Path | None, optional): Model weights. Defaults to the
            verified pretrained x4 file in the pretrained model directory.
        device (str, optional): CPU, CUDA device or automatic device selection.
        output (str | Path | None, optional): Directory for reconstructed RGB images,
            grouped by benchmark name.
        datasets (list[str] | None, optional): Configured names, Hub IDs or local
            snapshots. Defaults to all benchmarks in the recipe.
        paper (bool | None, optional): Generate aligned pairs and quantize predictions even for integer scales.

    Returns:
        EvaluationResult: Image counts, quality scores and equally weighted benchmark means.

    Raises:
        FileNotFoundError: If the requested weights or local split cannot be found.
        ValueError: If the model scale differs from the recipe or a benchmark fails validation.
    """
    recipe = load_config(config)
    if paper is not None:
        recipe = replace(recipe, evaluation=replace(recipe.evaluation, paper=paper))
    if datasets is not None:
        sources = {src.name: src for src in recipe.evaluation.benchmarks}
        sources.update({src.dataset: src for src in recipe.evaluation.benchmarks})
        selected = tuple(sources.get(name) or BenchmarkSource(name) for name in datasets)
        recipe = replace(recipe, evaluation=replace(recipe.evaluation, benchmarks=selected))
    target = select_device(device)
    model = load_model(weights or WEIGHTS, target)
    if model.architecture["upscale_factor"] != recipe.model.upscale_factor:
        raise ValueError("Generator and evaluation scale differ")
    loaders = {}
    for src in recipe.evaluation.benchmarks:
        if output and Path(src.dataset).is_dir() and Path(output, src.name).resolve().is_relative_to(Path(src.dataset).resolve()):
            raise ValueError("Evaluation output cannot overwrite inputs")
        loaders[src.name] = DataLoader(BenchmarkDataset(src, recipe.model.upscale_factor, recipe.generate_pairs), batch_size=1)
    return evaluate_batches(model, loaders, recipe, target, Path(output) if output else None)
