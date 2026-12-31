# SRDenseNet

Reconstruct high-resolution luminance with SRDenseNet in PyTorch. The network follows the dense skip-connection
design of [Tong et al.][paper]: eight dense convolution blocks with 16 growth channels each, a 1 × 1 fusion
convolution, transposed-convolution upsampling blocks and a final 3 × 3 reconstruction convolution. The model
takes one limited-range BT.601 Y channel and predicts one Y channel; chroma is kept from the bicubic-upsampled
low-resolution input.

[Pretrained models][release] · [Datasets](#datasets) · [Evaluate](#evaluate) ·
[Experiments](docs/experiments.md) · [Development](CONTRIBUTING.md)

## Quick start

Use Python 3.13.x and PyTorch 2.16.0 or later.
Download the 4× model and upscale the bundled sample.

```bash
git clone https://github.com/Lornatang/srdensenet.git
cd srdensenet
python -m pip install -e .
srdensenet download srdensenet-x4
srdensenet predict --input assets/butterfly_lr.png --output results/butterfly-x4.png
```

<table>
<tr><th>Input (64 × 64)</th><th>SRDenseNet 4× (256 × 256)</th></tr>
<tr>
<td><img src="assets/butterfly_lr.png" width="180" alt="Low-resolution butterfly photograph"></td>
<td><img src="assets/butterfly_sr.png" width="180" alt="SRDenseNet output of the butterfly photograph at 4×"></td>
</tr>
</table>

The default scale is read from the weight file (4× for `srdensenet-x4.pt`). Pass `--weights` to use another
standalone export or a training export. Prediction uses FP32 on CPU and mixed FP16 precision on CUDA.
For large images, `--tile-size 128` limits LR tile size; `--tile-overlap` adds context pixels per edge
(default: the network receptive-field radius, 66 pixels for the eight-block model). Use `--batch-size` to
process same-sized images in one folder together. Select a device with `--device cpu` or `--device cuda:1`.

## Model weights

[Release v1.0.0][release] includes the project's [SRDenseNet x4 weights][weights] and a [SHA-256 manifest][checksums].
`srdensenet download srdensenet-x4` saves `srdensenet-x4.pt` under `results/pretrained_models/` and verifies it
against the [manifest packaged with the code](srdensenet/SHA256SUMS). Verified downloads are reused; a corrupted
download or cached file stops before deserialization.

The released `srdensenet-x4.pt` uses the same standalone `kind=srdensenet.model.v1` format as this project's
training exports, with explicit architecture and parameters. The state-dict uses namespaces such as `conv1.0.*`,
`dcb1.0.conv1.*`, `conv2.*`, `upsampling.0.upsample_block.0.*` and `conv3.*`. The weights can
initialize a new 4× training run with `--initial-weights results/pretrained_models/srdensenet-x4.pt`.
Training exports `model.pt`, `best.pt`, `best_psnr.pt` and `best_ssim.pt` in the same format.

| Network | Scales | Model name | Weights |
| --- | --- | --- | --- |
| SRDenseNet | 2×, 3×, 4×, 8× recipes; released weights are 4× | `srdensenet-x4` | [`srdensenet-x4.pt`][weights] |

## Datasets

The first training or evaluation run downloads the required Hugging Face Parquet shards.
You can also use [local snapshots](docs/experiments.md#local-snapshots).

| Dataset | Split | Use |
| --- | --- | --- |
| [ChangyuLiu/DIV2K](https://huggingface.co/datasets/ChangyuLiu/DIV2K) | `train` | 800 training images under `DIV2K_train_HR/` |
| [ChangyuLiu/Set5](https://huggingface.co/datasets/ChangyuLiu/Set5) | `test` | 5 stored bicubic pairs per scale |
| [ChangyuLiu/Set14](https://huggingface.co/datasets/ChangyuLiu/Set14) | `test` | 14 stored bicubic pairs per scale |
| [ChangyuLiu/BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100) | `test` | 100 stored bicubic pairs per scale |
| [ChangyuLiu/Urban100](https://huggingface.co/datasets/ChangyuLiu/Urban100) | `test` | 100 stored bicubic pairs per scale |

## Evaluate

Pass a [recipe name](srdensenet/configs/) or a YAML path to `--config`. The default `srdensenet-x4` recipe uses the
4× weights. Use `--datasets` to select benchmarks and `--output` to save reconstructed RGB images by dataset.

```bash
python -m pip install -e ".[data]"
srdensenet evaluate --config srdensenet-x4
srdensenet evaluate --config srdensenet-x4 --datasets Set5 Set14 --output results/evaluation
srdensenet evaluate --config srdensenet-x4 --paper
```

Integer scales 2×, 3× and 4× use stored bicubic pairs by default. The 8× recipe (and `--paper`) synthesize
aligned LR pairs from the stored HR reference. The evaluator crops `scale` pixels from every edge and scores
reconstructed BT.601 Y against the Y reference with grayscale PSNR/SSIM. `--output` merges predicted Y with
chroma from the bicubic-upsampled LR input. The overall mean gives each benchmark equal weight. See the
[evaluation protocol](docs/experiments.md#evaluation-protocol).

### Benchmark results

**Measured results.** These scores use the [v1.0.0 SRDenseNet x4 weights][release] and full-image FP32
inference on GitHub Actions (`ubuntu-latest`, 4 CPU threads). The evaluator uses stored bicubic pairs,
crops `scale` pixels from each edge, scores BT.601 luminance against the Y reference, and leaves
predictions in floating point. Each cell shows **PSNR (dB) / SSIM**. Higher is better for both metrics.
Each dataset mean is the average of per-image scores.

| Model | Scale | Set5 | Set14 | BSD100 | Urban100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SRDenseNet | 4× | 31.78 / 0.8904 | 28.46 / 0.7773 | 27.47 / 0.7317 | 25.85 / 0.7767 |

The legacy table from the previous flat project is retained in the
[experiment notes](docs/experiments.md#legacy-results) for provenance.

## Train

Recipes are provided for [2×](srdensenet/configs/srdensenet-x2.yaml), [3×](srdensenet/configs/srdensenet-x3.yaml),
[4×](srdensenet/configs/srdensenet-x4.yaml) and [8×](srdensenet/configs/srdensenet-x8.yaml). The 4× recipe follows
the original training protocol: 100 × 100 HR patches, batch size 32, mean squared luminance loss, Adam with
learning rate 1e-4 and betas (0.9, 0.999), 90 epochs and MultiStepLR milestones `[30]` with gamma 0.1.
HR patch sizes stay divisible by the upscale factor: the 2× and 4× recipes use 100, while the 3× and 8× recipes
use 96 so the network output aligns exactly with the target.

```bash
python -m pip install -e ".[train]"
srdensenet train --config srdensenet-x4
```

To fine-tune the published 4× network, add `--initial-weights results/pretrained_models/srdensenet-x4.pt`.
Each epoch validates the configured model at the recipe scale across all four benchmarks. The highest mean PSNR
selects `best.pt`; set `evaluation.selection_metric: ssim` to select SSIM instead. EMA is disabled by default
to match the original training code; `train.ema_decay` enables it.

### Distributed training

Launch one process per GPU. With the default batch size of 32, two GPUs process 16 patches each.

```bash
torchrun --standalone --nproc-per-node=2 --module srdensenet train --config srdensenet-x4 --device cuda
```

### Resume training

Each run saves its files in `results/train/<recipe>/<timestamp>/`. The final model is `model.pt`.
To [resume](docs/experiments.md#resume) from the last completed epoch, pass the run's `config.yaml` to `--config`
and `last.pt` to `--resume`. Keep the same device type and process count.

## Python API

### Prediction

```python
from srdensenet import Predictor

predictor = Predictor("results/pretrained_models/srdensenet-x4.pt")
predictor.predict("assets/butterfly_lr.png", "results/butterfly-x4.png")
```

Pass a file or directory to `predictor.predict()`. For OpenCV arrays, `predictor(image)` accepts and returns a
`uint8` NumPy array in HWC layout with BGR channels.

### Evaluation

```python
from srdensenet import evaluate

scores = evaluate("srdensenet-x4", datasets=["Set5", "Set14"])
print(scores["mean"]["psnr"])
```

### Training

```python
from srdensenet import train

if __name__ == "__main__":
    run_dir = train("srdensenet-x4")
```

### Legacy factory names

```python
from srdensenet.models.networks import srdensenet_x2, srdensenet_x3, srdensenet_x4, srdensenet_x8

model = srdensenet_x4(in_channels=1, out_channels=1)
```

## Citation

```bibtex
@inproceedings{tong2017image,
  title={Image super-resolution using dense skip connections},
  author={Tong, Tong and Li, Gen and Liu, Xiejie and Gao, Qinquan},
  booktitle={Proceedings of the IEEE international conference on computer vision},
  pages={4799--4807},
  year={2017}
}
```

The project is distributed under the [Apache License 2.0](LICENSE).

[paper]: https://openaccess.thecvf.com/content_ICCV_2017/papers/Tong_Image_Super-Resolution_Using_ICCV_2017_paper.pdf
[release]: https://github.com/Lornatang/srdensenet/releases/tag/v1.0.0
[weights]: https://github.com/Lornatang/srdensenet/releases/download/v1.0.0/srdensenet-x4.pt
[checksums]: https://github.com/Lornatang/srdensenet/releases/download/v1.0.0/SHA256SUMS
