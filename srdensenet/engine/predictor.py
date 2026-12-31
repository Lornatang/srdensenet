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
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from srdensenet.utils.checkpoint import load_model
from srdensenet.utils.files import WEIGHTS
from srdensenet.utils.image import bgr_to_tensor, bicubic_upsample, replace_luma, rgb_to_y, save_image, tensor_to_bgr

from .runtime import select_device

IMAGE_SUFFIXES = {".bmp", ".png", ".jpeg", ".jpg", ".tiff", ".tif", ".webp", ".ppm", ".pgm", ".jp2"}


class Predictor:
    """Reuse an SRDenseNet model for OpenCV arrays, single files and image folders.

    Attributes:
        model (SRDenseNet): Luminance generator in evaluation mode.
        device (torch.device): Device used for inference.
        scale (int): Magnification factor read from the generator weights.
        batch_size (int): Maximum number of folder images considered for one batch.
        tile_size (int | None): Tile side length in input pixels, or None for full images.
        tile_overlap (int): Number of context pixels included on each tile edge.
    """

    def __init__(
        self,
        weights: str | Path = WEIGHTS,
        device: str = "auto",
        *,
        batch_size: int = 1,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
    ) -> None:
        """Load the generator for full-image or tiled prediction.

        Args:
            weights (str | Path): Released weights or a standalone trained model.
            device (str): CPU, CUDA or automatic selection.
            batch_size (int): Maximum number of folder images per batch.
            tile_size (int | None): Size of each tile's central LR region.
            tile_overlap (int | None): Context on each side in LR pixels. Defaults to the receptive-field radius.

        Raises:
            ValueError: If the tiling settings are invalid or batch_size is not positive.
        """
        if type(batch_size) is not int or batch_size < 1 or (tile_size is not None and (type(tile_size) is not int or tile_size < 1)):
            raise ValueError("batch_size and tile_size must be positive integers")
        if tile_overlap is not None and (tile_size is None or type(tile_overlap) is not int or tile_overlap < 0):
            raise ValueError("tile_overlap requires tile_size and a non-negative integer")
        self.batch_size = batch_size
        self.tile_size = tile_size
        self.weights = Path(weights)
        self.device = select_device(device)
        self.model = load_model(self.weights, self.device)
        self.scale = self.model.architecture["upscale_factor"]
        self.tile_overlap = tile_overlap if tile_overlap is not None else self.model.receptive_field_radius
        if self.device.type == "cuda":
            torch.nn.utils.convert_conv2d_weight_memory_format(self.model, torch.channels_last)

    def __call__(self, image: np.ndarray | Path) -> np.ndarray:
        """Upscale one image, using overlapping tiles when configured.

        Args:
            image (np.ndarray | Path): HWC uint8 BGR array or path to an image file.

        Returns:
            np.ndarray: Upscaled uint8 image in BGR order.

        Raises:
            ValueError: If the image cannot be decoded or is not an 8-bit BGR image.
        """
        tensor = bgr_to_tensor(image)
        height, width = tensor.shape[-2:]
        size, margin, scale = self.tile_size, self.tile_overlap, self.scale
        if size is None or max(height, width) <= size:
            return self._predict_batch([tensor])[0]
        # Keep only the center of each padded tile. Stitch on the CPU to bound GPU memory.
        result = np.empty((height * scale, width * scale, 3), dtype=np.uint8)
        for y in range(0, height, size):
            for x in range(0, width, size):
                top, left = max(0, y - margin), max(0, x - margin)
                bottom, right = min(height, y + size), min(width, x + size)
                tile = tensor[:, top : min(height, bottom + margin), left : min(width, right + margin)]
                sr = self._predict_batch([tile])[0]
                result[y * scale : bottom * scale, x * scale : right * scale] = sr[
                    (y - top) * scale : (bottom - top) * scale, (x - left) * scale : (right - left) * scale
                ]
        return result

    def predict(self, source: str | Path, output: str | Path) -> None:
        """Upscale one file or a folder of images.

        Args:
            source (str | Path): Input file or directory.
            output (str | Path): Output file or corresponding directory.

        Raises:
            ValueError: If the source and output resolve to the same path, the weights
                or the input directory contains no supported images.
            OSError: If the output cannot be written.
        """
        source, output = Path(source), Path(output)
        if output.resolve() in {source.resolve(), self.weights.resolve()}:
            raise ValueError("Output cannot overwrite an input")
        if not source.is_dir():
            save_image(output, self(source))
            return

        paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"Image directory is empty: {source}")
        if self.tile_size is not None or self.batch_size == 1:
            for path in paths:
                save_image(Path(output, path.name), self(path))
            return

        for batch in batched(paths, self.batch_size, strict=False):
            groups: dict[torch.Size, list[tuple[Path, torch.Tensor]]] = {}
            for path in batch:
                tensor = bgr_to_tensor(path)
                groups.setdefault(tensor.shape, []).append((path, tensor))
            for group in groups.values():
                outputs = self._predict_batch([tensor for _, tensor in group])
                for (path, _), result in zip(group, outputs, strict=True):
                    save_image(Path(output, path.name), result)

    @torch.inference_mode()
    def _predict_batch(self, images: list[torch.Tensor]) -> list[np.ndarray]:
        """Run matching shapes together and convert predictions to uint8 BGR arrays.

        Args:
            images (list[torch.Tensor]): Equal-size CHW RGB inputs in [0, 1].

        Returns:
            list[np.ndarray]: Reconstructed uint8 BGR predictions matching the input order.
        """
        batch = torch.stack(images).to(self.device)
        lr_y = rgb_to_y(batch)
        if self.device.type == "cuda":
            lr_y = lr_y.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            sr_y = self.model(lr_y).clamp_(0, 1)
        sr_y = sr_y.float()
        reconstruction = replace_luma(bicubic_upsample(batch, self.scale), sr_y)
        return [tensor_to_bgr(image) for image in reconstruction]
