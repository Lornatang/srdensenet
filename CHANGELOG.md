# Changelog

## Unreleased

- Download `srdensenet-x4.pt` from [SRDenseNet model release v1.0.0](https://github.com/Lornatang/srdensenet/releases/tag/v1.0.0).
- Package the SRDenseNet x4 weights in the standalone `srdensenet.model.v1` training-export format.
- Use the 128-channel SRDenseNet x4 layout with 3 x 3 transposed-convolution blocks, bottleneck activation and 138 state-dict entries; export `srdensenet_x2`, `srdensenet_x3`, `srdensenet_x4` and `srdensenet_x8` factories.
- Document measured Set5, Set14, BSD100 and Urban100 PSNR/SSIM at 4× with the v1.0.0 weights.
- Align the default 4x recipe with the original training protocol: 100-pixel HR patches, batch size 32, MSE luminance loss, Adam lr 1e-4 betas (0.9, 0.999), 90 epochs and MultiStepLR milestone 30 with gamma 0.1.
- Add 2x, 3x, 4x and 8x recipes with divisible HR patches: 100 for 2x/4x and 96 for 3x/8x; synthesize 8x pairs from the HR reference.
- Reconstruct BT.601 luminance and merge chroma from the bicubic-upsampled LR input; score grayscale PSNR/SSIM against the Y reference.
- Require Python 3.13.x and PyTorch 2.16.0 or later.
- Replace flat root scripts with the installable `srdensenet` package, YAML recipes, Python API and CLI.
- Verify the released checkpoint against a pinned SHA-256 manifest before loading.
- Read pinned DIV2K training originals and full-image benchmarks from Hugging Face Parquet snapshots.
- Add training with EMA option, distributed training and recoverable checkpoints.
- Add evaluation for stored and synthesized pairs, aligned prediction tiling and mixed-size folder batches.
- Add model, data, image, metric, checkpoint, engine and opt-in release tests.
- Remove the previous root launchers, dataset preparation scripts, requirements.txt, data/scripts and samples directories.
