# Running experiments

Use the [locked Python 3.13 environment](../CONTRIBUTING.md). Run the commands from the repository root.
Use `.[data]` for PSNR and SSIM evaluation and `.[train]` for training. Prediction needs only the base package.

## Inputs

[srdensenet-x4.yaml](../srdensenet/configs/srdensenet-x4.yaml) and the other scale recipes pin these Hugging Face
snapshots. Each source specifies its own split. The first run fetches matching Parquet shards under `data/` and
builds memory-mapped Arrow tables. Keep space for both the original shards and the cache. The ImageNet training
split contains 25 Parquet shards of 4,000 RGB JPEGs each, about 11.48 GB in total.

| Dataset | Split | Revision | Selected images |
| --- | --- | --- | ---: |
| [ImageNet](https://huggingface.co/datasets/ChangyuLiu/ImageNet/tree/4c595879ec3803f9f5d8458a6f7f0e9e97d856aa) | train | `4c595879ec3803f9f5d8458a6f7f0e9e97d856aa` | 100,000 |
| [Set5](https://huggingface.co/datasets/ChangyuLiu/Set5/tree/dc763738f41206a7f195831e50f0cf16a4abd051) | test | `dc763738f41206a7f195831e50f0cf16a4abd051` | 5 |
| [Set14](https://huggingface.co/datasets/ChangyuLiu/Set14/tree/8dda982e72f45629547286319c2d10c7fd393d53) | test | `8dda982e72f45629547286319c2d10c7fd393d53` | 14 |
| [BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100/tree/fd7f0f514e6ca10583505ecafc6af7e74d4d6af0) | test | `fd7f0f514e6ca10583505ecafc6af7e74d4d6af0` | 100 |
| [Urban100](https://huggingface.co/datasets/ChangyuLiu/Urban100/tree/3b4ac9d19852fabf3463b1fa479fd6d29ae2add5) | test | `3b4ac9d19852fabf3463b1fa479fd6d29ae2add5` | 100 |

Use `HF_HOME` to choose a cache location before launching the process. After fetching all required snapshots,
set `HF_HUB_OFFLINE=1` for offline runs. The reader verifies shard numbering and schema, records SHA-256 digests
and rejects duplicate filenames or identical encoded training and validation images.

### Local snapshots

Supply the snapshot root containing `data/`. Omit `revision` for local paths. Shard numbers start at zero and
every shard must declare the same total. For example, a single test shard is `data/test-00000-of-00001.parquet`.

| Source | Required columns |
| --- | --- |
| Raw training originals (`column: image`) | `filename` and `image` |
| Paired training originals (`column: gt`) | `filename`, integer `scale` and `gt` |
| Stored test pairs | `filename`, integer `scale`, `degradation`, `lr` and `gt` |

Store encoded images in the `bytes` field of each image struct. The reader ignores external paths.
Each `data.train` entry sets `column` (`image` or paired `gt`), optional `hr_prefix`, optional
`expected_count`, and `scale` when `column: gt`. `hr_prefix` filters filenames and `scale` selects
matching paired rows; every source must yield the declared count. The default recipes use one raw
training source with an empty `hr_prefix`.

```shell
srdensenet evaluate --config srdensenet-x4 --datasets datasets/Set14
```

To include a local benchmark during training, append an entry to `evaluation.benchmarks` in a copy of the recipe.

```yaml
- dataset: datasets/Set14
  split: test
  expected_count: 14
```

### Training and validation

The recipes use the ImageNet `train` split with `column: image`, an empty `hr_prefix` and `expected_count: 100000`.
The sampler draws distinct originals for a global batch, then partitions that batch across processes.
The run seed, epoch, step and filename determine a repeatable rotation, crop and flip. Short axes use replicated edge pixels.
Each item is an HR RGB patch of `data.patch_size` pixels. The model maps low-resolution luminance to high-resolution luminance, so
`data.patch_size` must be divisible by `model.upscale_factor`; the configuration rejects incompatible pairs
before loading data.

The 4× recipe keeps the original 100 × 100 HR patch size. The 2× recipe also uses 100. Because 100 is not
divisible by 3 or 8, the 3× and 8× recipes use 96 × 96 HR patches. Each batch is downsampled with antialiased
bicubic filtering to `patch_size // scale` LR pixels, then both the LR input and HR target are converted to
limited-range BT.601 Y with weights 65.481, 128.553, 24.966 and a 16-level offset, divided by 255. The network
predicts the unclipped HR Y patch and is trained with mean squared error against the GT Y patch. The LR RGB to Y
conversion happens after the RGB downsample, matching the original Y-channel training pipeline.

Validation groups images by shape and caches local batches in host memory. Standalone evaluation loads only the
requested datasets and scores one full image at a time. Neither path applies test-time augmentation.

## Recipes

`load_config("srdensenet-x4")` reads the packaged YAML. Pass a YAML path or an immutable `Config` object to run a
custom experiment. Use `dataclasses.replace` to change fields in the Python API.

| Section | Settings |
| --- | --- |
| `model` | Scale (2, 3, 4 or 8), 128 base channels, 16 growth channels, 8 dense blocks and optional initial weights. |
| `data` | Training source list (column, HR prefix, expected count and optional pair scale), HR patch size, global batch size, loader workers, prefetch and validation batch size. |
| `train` | Target epochs, seed, log interval, AMP and EMA settings. |
| `optimizer` | Adam learning rate, betas, epsilon, weight decay, milestones and learning rate multiplier. |
| `loss` | Weight of the pixel MSE loss on unclipped luminance predictions. |
| `evaluation` | Benchmark sources, selection metric and pair generation policy. |

### Training protocol

The 4× recipe uses the following settings.

- HR patches: 100 × 100, batch size 32, 3,125 full batches per epoch.
- Loss: mean squared error on luminance, `loss.pixel: 1.0`.
- Optimizer: Adam with `lr: 1e-4`, `betas: [0.9, 0.999]`, `eps: 1e-8`, weight decay 0.
- The project schedules 90 epochs. MultiStepLR changes the learning rate from 1e-4 to 1e-5 after epoch 30.

The 2×, 3× and 8× recipes keep the same optimizer, loss, epoch budget and schedule, changing only the model scale
and the divisible HR patch size. `srdensenet-x4.pt` can initialize a new 4× run with
`--initial-weights results/pretrained_models/srdensenet-x4.pt`. Use `model.initial_weights: null` for random
initialization.

### Training performance

CUDA uses channels-last convolutions, mixed precision by default, cuDNN tuning during training and fused Adam.
Set `train.amp: false` for FP32 training. The scaler can skip an optimizer step on overflow. Only accepted updates
advance the EMA. A whole epoch without an update fails.

Reduce `data.batch_size` first if device memory is tight. Set `data.workers: 0` to decode in the main process.
With workers, `prefetch_factor` controls the number of batches queued per worker. Increase `validation_batch_size`
to group more same-size validation images. Full-image validation and standalone evaluation use FP32.

### Distributed training

```shell
torchrun --standalone --nproc-per-node=2 --module srdensenet train --config srdensenet-x4 --device cuda
```

Use one process per GPU. The global batch size must divide evenly across ranks. Two processes receive 16 patches
each with the default recipe. The training context uses NCCL for CUDA when available and Gloo otherwise. CUDA
processes using Gloo reduce gradients and metrics through host memory. Validation assigns each image to exactly
one rank. All ranks reduce the sums and counts for each dataset, including ranks with no local images in a
benchmark. Only rank zero writes run artifacts.

### Checkpoint selection

By default, each epoch validates the configured model at the recipe scale and selects the highest mean PSNR.
Each dataset has equal weight. Set `evaluation.selection_metric: ssim` for the highest mean SSIM. Earlier weights
win ties. Set `train.ema_decay` to a value in `[0, 1)` to validate an EMA copy; leave it `null` to validate the
current model directly, as in the original SRDenseNet code. `ema_buffers: false` copies the latest model buffers.

## Artifacts

New runs live under `results/train/srdensenet-x<scale>/<timestamp>/`. The `--output` option changes the parent of
the recipe directory.

| File | Contents |
| --- | --- |
| `config.yaml`, `data.json`, `environment.json` | Initial configuration, selected snapshots with digests, device, precision, versions and Git revision when available |
| `history.jsonl` | One event for each start or accepted resume |
| `metrics.csv` | Epoch, steps, accepted updates, current and best scores, dataset metrics and image counts |
| `tensorboard/` | Training loss and learning rate by step, validation metrics by epoch |
| `last.pt` | Complete state for the last committed epoch, including per-rank RNGs, optimizer, scheduler, AMP, EMA and best records |
| `best_psnr.pt`, `best_ssim.pt` | Best standalone weights for each measured selection metric |
| `best.pt` | Standalone weights for the selected metric |
| `model.pt` | Final standalone weights for prediction or evaluation |

The checkpoint writer takes an independent CPU snapshot, atomically replaces `last.pt`, then updates the best
weights and CSV. An interrupted write leaves the previous complete checkpoint usable. To view logs, point
TensorBoard at the run's `tensorboard/` directory.

## Resume

Increase `train.epochs` in a copy of the saved YAML, then pass the checkpoint path. Replace `RUN` with the timestamp.

```shell
srdensenet train --config extended.yaml --resume results/train/srdensenet-x4/RUN/last.pt
```

Resume continues in the checkpoint directory. Keep the data, architecture, device type, world size, optimizer,
step budget, EMA and evaluation protocol unchanged. The target epoch, log interval, loader workers, prefetch and
validation batch size may change. Initial weights are ignored when restoring a run. The CLI rejects simultaneous
`--resume` and `--initial-weights`. Epoch-boundary recovery rebuilds best weights and CSV from the checkpoint.
CUDA kernels can introduce small numerical differences between runs.

## Evaluation protocol

```python
from srdensenet import evaluate

print(evaluate("srdensenet-x4", datasets=["Set5"])["datasets"])
```

The evaluator uses full-image FP32 inference. Use `--datasets Set5` to select a single benchmark.
`--output` writes one directory per benchmark with reconstructed RGB images. The predictor's CUDA autocast,
aligned tiling and batch mode are separate deployment options. Measured results for the v1.0.0 weights are
listed in the [README benchmark table](../README.md#benchmark-results).

- Convert the LR RGB input to limited-range BT.601 Y and run one forward pass in evaluation mode. Clip the
  predicted Y to [0, 1]. With `--paper`, round the prediction to 8-bit levels before scoring.
- Use stored bicubic pairs at 2×, 3×, 4× and 8× by default. With `--paper`, use the GT at the
  smallest stored scale. Crop both axes to a multiple of `scale`, then
  downsample with antialiased cubic filtering to form LR and keep the matching cropped GT.
- Shave `scale` pixels from each edge of the predicted Y and the GT Y reference.
- Compute PSNR with peak 255 and MSE offset 1e-8 on 8-bit-scaled float64 values. SSIM uses an 11 × 11
  Gaussian window with standard deviation 1.5, computed in float64.
- First average image scores within each benchmark, then average the dataset means equally.
  Scaling beyond the training range is extrapolation.
- Saved RGB predictions replace the Y channel of the bicubic-upsampled LR RGB image and keep LR chroma; GT chroma
  is never used for the reconstruction.

### Legacy results

The previous flat SRDenseNet-PyTorch README reported the following Set5 and Set14 PSNR values from its own
directory layout and MATLAB-style resize pipeline. They are recorded here for provenance only; the Hub Parquet
protocol above uses different stored pairs and pair generation, so it does not promise to reproduce them.

| Model | Dataset | Scale | Legacy PSNR | Value in parentheses |
|:---:|:---:|:---:|:---:|:---:|
| SRDenseNet | Set5 | 4 | 32.02 | 31.71 |
| SRDenseNet | Set14 | 4 | 28.50 | 28.34 |
