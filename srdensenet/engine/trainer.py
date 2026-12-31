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
import random
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from srdensenet.config import TRAIN_DIR, Config, load_config
from srdensenet.data.dataset import BatchSampler, build_training_data, prepare_batch
from srdensenet.metrics.quality import EvaluationResult
from srdensenet.models.networks import SRDenseNet
from srdensenet.utils.checkpoint import TrainingProgress, TrainingRecords, initialize_model, load_checkpoint, save_checkpoint, save_weights

from .evaluator import evaluate_batches
from .runtime import TrainingContext, build_epoch_record, log_epoch_metrics, reduce_sum, save_run_metadata, training_context


class Trainer:
    """Keep one model, its optimizer and the state shared across epochs."""

    def __init__(self, config: Config, context: TrainingContext, resume: Path | None = None, *, metadata: dict | None = None) -> None:
        """Build unwrapped exportable weights and a distributed training forward pass.

        Args:
            config (Config): Validated training and evaluation settings.
            context (TrainingContext): Device, global rank and process count for this run.
            resume (Path | None): Epoch checkpoint to restore, if any.
            metadata (dict | None): Dataset revisions, shard digests and sample counts.
        """
        self.config, self.context, self.device = config, context, context.device
        self.use_cuda = self.device.type == "cuda"
        self.model = initialize_model(config.model, resume).to(self.device)
        if self.use_cuda:
            nn.utils.convert_conv2d_weight_memory_format(self.model, torch.channels_last)
        self.forward: nn.Module = self.model
        if context.distributed:
            devices = [torch.cuda.current_device()] if self.use_cuda else None
            self.forward = DistributedDataParallel(self.model, device_ids=devices, gradient_as_bucket_view=True)
            if self.use_cuda and dist.get_backend() == "gloo":
                self.forward.register_comm_hook(context.world_size, _gloo_gradient)
        opt, training = config.optimizer, config.train
        self.optimizer = Adam(self.model.parameters(), lr=opt.lr, betas=opt.betas, eps=opt.eps, weight_decay=opt.weight_decay, fused=self.use_cuda)
        self.scheduler = LambdaLR(self.optimizer, lambda epoch: opt.gamma ** sum(epoch >= m for m in opt.milestones))
        self.scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=self.use_cuda and training.amp)
        self.components: dict = {"model": self.model, "optimizer": self.optimizer, "scheduler": self.scheduler, "scaler": self.scaler}
        self.ema = None
        if training.ema_decay is not None:
            self.ema = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(training.ema_decay), use_buffers=training.ema_buffers)
            self.components["ema"] = self.ema
        self.eval_model = self.model if self.ema is None else cast(SRDenseNet, self.ema.module)
        steps = metadata["train"]["num_images"] // config.data.batch_size if metadata is not None else 0
        self.settings = {
            **config.build_resume_settings(),
            "dataset": metadata,
            "world_size": context.world_size,
            "device_type": self.device.type,
            "steps_per_epoch": steps,
        }
        if resume:
            self.progress, self.records = load_checkpoint(resume, self.components, self.settings, rank=context.rank)
        else:
            self.progress, self.records = TrainingProgress(), TrainingRecords()

    def train_batch(self, lr: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Take one luminance MSE step. Advance the EMA only if Adam actually updated the weights.

        Args:
            lr (torch.Tensor): NCHW luminance input batch in [0, 1].
            gt (torch.Tensor): NCHW luminance target batch in [0, 1].

        Returns:
            torch.Tensor: Detached scalar pixel loss for this batch.
        """
        if self.use_cuda:
            lr = lr.contiguous(memory_format=torch.channels_last)
            gt = gt.contiguous(memory_format=torch.channels_last)
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, enabled=self.scaler.is_enabled()):
            sr = self.forward(lr)
            loss = self.config.loss.pixel * F.mse_loss(sr, gt)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.progress.step += 1
        if self.optimizer.state:
            updates = int(next(iter(self.optimizer.state.values()))["step"].item())
            if updates > self.progress.updates:
                self.progress.updates = updates
                if self.ema is not None:
                    self.ema.update_parameters(self.model)
        return loss.detach()

    def train_epoch(self, training: DataLoader, log: Callable[[str, float, int], None] | None) -> None:
        """Train one epoch and advance the scheduler after accepted updates.

        Args:
            training (DataLoader): Rank-local batches of high-resolution patches.
            log (Callable[[str, float, int], None] | None): Scalar logger on the primary rank.

        Raises:
            RuntimeError: If the model did not complete an update.
        """
        training_config = self.config.train
        epoch = self.progress.epoch
        cast(BatchSampler, training.batch_sampler).epoch = epoch
        previous = self.progress.updates
        self.model.train()
        if self.use_cuda:
            torch.backends.cudnn.benchmark = True
        for index, batch in enumerate(training):
            lr, gt = prepare_batch(batch, self.config.data.patch_size, self.config.model.upscale_factor, device=self.device)
            loss = self.train_batch(lr, gt)
            if self.progress.step == 1 or self.progress.step % training_config.log_interval == 0:
                if self.context.distributed:
                    loss = reduce_sum(loss)
                    loss.div_(self.context.world_size)
                if log is not None:
                    log("train/loss", loss.item(), self.progress.step)
                    log("train/lr", self.optimizer.param_groups[0]["lr"], self.progress.step)
                    print(f"Epoch {epoch + 1}/{training_config.epochs} batch {index + 1}/{len(training)} loss {loss.item():.6f}")
        if self.progress.updates == previous:
            raise RuntimeError("No optimizer updates completed in this epoch")
        self.scheduler.step()

    def fit(self, training: DataLoader, validation: dict[str, list[dict]], run: Path) -> None:
        """Train through the target epoch and export the final networks.

        Args:
            training (DataLoader): Shuffled uint8 RGB target patches.
            validation (dict[str, list[dict]]): Cached batches for this rank, grouped by benchmark.
            run (Path): Directory for logs, checkpoints and exported networks.

        Raises:
            RuntimeError: If an entire epoch completes without a model update.
        """
        training_config = self.config.train
        with ExitStack() as stack:
            if self.use_cuda:
                stack.callback(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
            report = training_writer = None
            if self.context.is_main_process:
                from torch.utils.tensorboard import SummaryWriter

                # Training uses batch steps while validation uses epochs. Purge each timeline independently.
                logs = Path(run, "tensorboard")
                training_writer = stack.enter_context(SummaryWriter(str(Path(logs, "train")), purge_step=self.progress.step + 1))
                writer = stack.enter_context(SummaryWriter(str(logs), purge_step=self.progress.epoch or None))
                report = partial(log_epoch_metrics, add_scalar=writer.add_scalar)
                if self.records.rows:
                    report(self.records.rows[-1])
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="srdensenet-save"))
            pending = None
            while self.progress.epoch < training_config.epochs:
                self.train_epoch(training, training_writer.add_scalar if training_writer else None)
                metrics = self._validate(validation)
                if pending is not None:
                    pending.result()
                pending = self._save_epoch_checkpoint(run, metrics, executor, report=report)
            if pending is not None:
                pending.result()
        if self.context.is_main_process:
            save_weights(Path(run, "model.pt"), self.eval_model)

    def _save_epoch_checkpoint(
        self,
        run: Path,
        metrics: EvaluationResult,
        executor: ThreadPoolExecutor,
        report: Callable[[dict], None] | None = None,
    ) -> Future[None] | None:
        """Record common validation results and publish the epoch's artifacts.

        Args:
            run (Path): Experiment directory for portable weights and the full checkpoint.
            metrics (EvaluationResult): Scores and counts for all benchmarks and their equal-weight means.
            executor (ThreadPoolExecutor): Single background checkpoint writer.
            report (Callable[[dict], None] | None): Log one row after the checkpoint is durable.

        Returns:
            Future[None] | None: Write to await on rank zero before saving another epoch.
        """
        improved = self.progress.finish_epoch(**metrics["mean"])
        if self.context.is_main_process:
            self.records.rows.append(build_epoch_record(self.progress, metrics))
        return save_checkpoint(
            Path(run, "last.pt"),
            self.progress,
            self.components,
            settings=self.settings,
            executor=executor,
            rank=self.context.rank,
            records=self.records,
            improved=improved,
            report=report,
        )

    def _validate(self, validation: dict[str, list[dict]]) -> EvaluationResult:
        """Synchronize exported buffers and score all validation shards.

        Args:
            validation (dict[str, list[dict]]): Local benchmark batches indexed by dataset name.

        Returns:
            EvaluationResult: Global scores after reducing distributed totals.
        """
        if self.use_cuda:
            torch.backends.cudnn.benchmark = False
        if self.context.distributed:
            for buffer in self.eval_model.buffers():
                dist.broadcast(buffer, src=0)
        return evaluate_batches(self.eval_model, validation, self.config, device=self.device, distributed=self.context.distributed)


def _gloo_gradient(world_size: int, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Average a CUDA gradient bucket through Gloo without native CUDA reductions.

    Args:
        world_size (int): Number of processes sharing the global batch.
        bucket (dist.GradBucket): Packed model gradients accumulated by DDP.

    Returns:
        torch.futures.Future[torch.Tensor]: Completed future containing the averaged gradients on the training GPU.
    """
    result: torch.futures.Future[torch.Tensor] = torch.futures.Future()
    result.set_result(reduce_sum(bucket.buffer()).div_(world_size))
    return result


def train(
    config: Config | str | Path,
    *,
    device: str = "auto",
    output: str | Path = TRAIN_DIR,
    resume: str | Path | None = None,
    initial_weights: str | Path | None = None,
) -> Path:
    """Start a new experiment or resume from an epoch boundary.

    Each configured benchmark contributes equally to checkpoint selection.

    Args:
        config (Config | str | Path): Validated recipe or path to a YAML file.
        device (str): CPU, CUDA device or automatic device selection.
        output (str | Path): Parent directory for new experiments.
        resume (str | Path | None): Full training checkpoint. A resumed run
            continues in the checkpoint directory and ignores the output argument.
        initial_weights (str | Path | None): Override the initial model for a fresh run.

    Returns:
        Path: Run directory containing the metrics, checkpoints and exported weights.

    Raises:
        ValueError: If the recipe or snapshot is invalid, the checkpoint is
            incompatible or the target epoch has already been reached.
        RuntimeError: If an epoch finishes without a model update.
    """
    recipe = load_config(config)
    if initial_weights is not None:
        if resume:
            raise ValueError("Choose either resume or initial_weights")
        recipe = replace(recipe, model=replace(recipe.model, initial_weights=str(initial_weights)))
    with training_context(device) as context:
        seed = recipe.train.seed + context.rank
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        training, validation, metadata = build_training_data(recipe, context.device, rank=context.rank, world_size=context.world_size)
        checkpoint = Path(resume) if resume else None
        trainer = Trainer(recipe, context, checkpoint, metadata=metadata)
        if trainer.progress.epoch >= recipe.train.epochs:
            raise ValueError("Set train.epochs higher than the completed epoch to resume")
        run = checkpoint.parent if checkpoint else Path(output, recipe.name, datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        if context.distributed:
            paths = [str(run)]
            dist.broadcast_object_list(paths, src=0)
            run = Path(paths[0])
        if context.is_main_process:
            if checkpoint:
                trainer.records.save_artifacts(run, recipe.evaluation.selection_metric)
            else:
                run.mkdir(parents=True)
            save_run_metadata(run, recipe, context, metadata=metadata, backend="eager", epoch=trainer.progress.epoch)
        trainer.fit(training, validation, run)
        if context.distributed:
            dist.barrier()
        return run
