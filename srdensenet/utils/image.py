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
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F


@lru_cache(maxsize=128)
def _build_bicubic_kernel(length: int, scale: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache antialias weights and reflected indices for one axis.

    Args:
        length (int): Input length along one axis.
        scale (int): Integer reduction factor.
        device (torch.device): Device on which to cache the kernel and indices.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Normalized weights and reflected sample indices.
    """
    offsets = torch.arange(-2 * scale, 2 * scale)
    # Even scales sample between pixels (offset -0.5); odd scales sample the scaled pixel center.
    shift = 0.5 if scale % 2 == 0 else 0.0
    distance = (offsets.float() + shift).abs() / scale
    near = 1.5 * distance**3 - 2.5 * distance**2 + 1
    far = -0.5 * distance**3 + 2.5 * distance**2 - 4 * distance + 2
    weights = torch.where(distance <= 1, near, far)
    weights = weights / weights.sum()
    centers = torch.arange(scale // 2, length, scale)
    indices = (centers[:, None] + offsets) % (2 * length)
    indices = torch.minimum(indices, 2 * length - 1 - indices)
    return weights.to(device), indices.to(device)


def _validate_resize_scale(scale: int) -> None:
    """Check an integer resize factor.

    Args:
        scale (int): Factor applied to both spatial dimensions.

    Raises:
        ValueError: If the factor is not a positive integer.
    """
    if type(scale) is not int or scale < 1:
        raise ValueError("scale must be a positive integer")


def bgr_to_tensor(bgr: np.ndarray | Path, *, normalize: bool = True) -> torch.Tensor:
    """Convert a BGR array or image file to a CHW RGB tensor.

    Args:
        bgr (np.ndarray | Path): Unsigned 8-bit HWC image in BGR order or a path to decode.
        normalize (bool): Scale to [0, 1]. Disable to defer conversion until after batching.

    Returns:
        torch.Tensor: RGB image in CHW order, as normalized float32 or original uint8.

    Raises:
        ValueError: If OpenCV cannot decode the file or the input is not an 8-bit HWC three-channel image.
    """
    if isinstance(bgr, Path):
        image = cv2.imread(str(bgr), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {bgr}")
        bgr = image
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected an 8-bit BGR image")
    rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    return rgb.float().div_(255) if normalize else rgb


def bicubic_downsample(image: torch.Tensor, scale: int) -> torch.Tensor:
    """Downsample RGB images with antialiased bicubic filtering.

    Args:
        image (torch.Tensor): Normalized CHW image or NCHW batch.
        scale (int): Positive integer reduction factor.

    Returns:
        torch.Tensor: Low-resolution image clipped to [0, 1] after both filter passes.

    Raises:
        ValueError: If the factor is not positive or does not divide both spatial dimensions.
    """
    _validate_resize_scale(scale)
    if any(side % scale for side in image.shape[-2:]):
        raise ValueError("Training image dimensions must be divisible by scale")
    if scale == 1:
        return image.clamp(0, 1)
    # Filtering the last axis after each transpose restores the original axis order.
    for _ in range(2):
        image = image.transpose(-2, -1)
        weights, indices = _build_bicubic_kernel(image.size(-1), scale, image.device)
        image = image[..., indices] @ weights.to(dtype=image.dtype)
    return image.clamp_(0, 1)


def bicubic_resize(image: torch.Tensor, size: tuple[int, int], *, antialias: bool = False) -> torch.Tensor:
    """Resize a normalized CHW image or NCHW batch with bicubic interpolation.

    Args:
        image (torch.Tensor): Normalized image tensor.
        size (tuple[int, int]): Target spatial size as (height, width).
        antialias (bool): Apply antialiasing during downsampling. Defaults to False.

    Returns:
        torch.Tensor: Resized image clipped to [0, 1].

    Raises:
        ValueError: If the target size is not two positive integers or the input is not an image tensor.
    """
    if len(size) != 2 or any(type(side) is not int or side < 1 for side in size):
        raise ValueError("size must contain two positive integers")
    single = image.ndim == 3
    tensor = image.unsqueeze(0) if single else image
    if tensor.ndim != 4:
        raise ValueError("Expected a CHW image or NCHW batch")
    result = F.interpolate(tensor, size=size, mode="bicubic", align_corners=False, antialias=antialias).clamp_(0, 1)
    return result.squeeze(0) if single else result


def bicubic_upsample(image: torch.Tensor, scale: int) -> torch.Tensor:
    """Resize a normalized CHW image or NCHW batch by an integer factor.

    Args:
        image (torch.Tensor): Normalized image tensor.
        scale (int): Positive integer magnification factor.

    Returns:
        torch.Tensor: Resized image clipped to [0, 1].

    Raises:
        ValueError: If the factor is not a positive integer.
    """
    _validate_resize_scale(scale)
    if scale == 1:
        return image.clamp(0, 1)
    height, width = image.shape[-2:]
    return bicubic_resize(image, (height * scale, width * scale))


def replace_luma(image: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Replace luminance while keeping chroma from a normalized RGB image.

    Args:
        image (torch.Tensor): Normalized RGB images of shape (N, 3, H, W).
        y (torch.Tensor): Replacement luminance of shape (N, 1, H, W) in [0, 1].

    Returns:
        torch.Tensor: Normalized RGB reconstruction clipped to [0, 1].

    Raises:
        ValueError: If the shapes are incompatible.
    """
    if image.ndim != 4 or image.size(1) != 3 or y.shape != image[:, :1].shape:
        raise ValueError("Expected matching RGB images and single-channel luminance")
    ycbcr = rgb_to_ycbcr(image)
    return ycbcr_to_rgb(torch.cat((y, ycbcr[:, 1:]), dim=1)).clamp_(0, 1)


def rgb_to_y(image: torch.Tensor) -> torch.Tensor:
    """Convert normalized RGB images to BT.601 limited-range luminance.

    Args:
        image (torch.Tensor): RGB images of shape (N, 3, H, W) in [0, 1].

    Returns:
        torch.Tensor: Luminance images of shape (N, 1, H, W) in [16, 235] / 255.

    Raises:
        ValueError: If the input is not an NCHW RGB batch.
    """
    if image.ndim != 4 or image.size(1) != 3:
        raise ValueError("Expected RGB images in NCHW layout")
    weights = image.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    return (image * weights).sum(1, keepdim=True).add_(16.0).div_(255.0)


def rgb_to_ycbcr(image: torch.Tensor) -> torch.Tensor:
    """Convert normalized RGB images to BT.601 YCbCr.

    Args:
        image (torch.Tensor): RGB images of shape (N, 3, H, W) in [0, 1].

    Returns:
        torch.Tensor: YCbCr images with channels in limited-range 8-bit units divided by 255.

    Raises:
        ValueError: If the input is not an NCHW RGB batch.
    """
    if image.ndim != 4 or image.size(1) != 3:
        raise ValueError("Expected RGB images in NCHW layout")
    red, green, blue = image.unbind(1)
    y = (65.481 * red + 128.553 * green + 24.966 * blue + 16.0) / 255.0
    cb = (-37.797 * red - 74.203 * green + 112.0 * blue + 128.0) / 255.0
    cr = (112.0 * red - 93.786 * green - 18.214 * blue + 128.0) / 255.0
    return torch.stack((y, cb, cr), dim=1)


def save_image(path: Path, bgr: np.ndarray) -> None:
    """Write one BGR image and surface encoder failures.

    Args:
        path (Path): Destination path including the file extension.
        bgr (np.ndarray): OpenCV image.

    Raises:
        OSError: If the parent directory cannot be created or OpenCV reports a failed write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"Cannot write image: {path}")


def tensor_to_bgr(image: torch.Tensor) -> np.ndarray:
    """Convert one CHW RGB prediction to a uint8 BGR array.

    Args:
        image (torch.Tensor): CHW RGB prediction in [0, 1].

    Returns:
        np.ndarray: HWC BGR image rounded and clipped to the 8-bit range.
    """
    rgb = image.detach().permute(1, 2, 0).float().mul(255).round().clamp(0, 255).byte().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def ycbcr_to_rgb(image: torch.Tensor) -> torch.Tensor:
    """Convert BT.601 YCbCr images to normalized RGB without clipping.

    Args:
        image (torch.Tensor): YCbCr images of shape (N, 3, H, W) in limited-range units divided by 255.

    Returns:
        torch.Tensor: RGB images in [0, 1] before clamping.

    Raises:
        ValueError: If the input is not an NCHW three-channel batch.
    """
    if image.ndim != 4 or image.size(1) != 3:
        raise ValueError("Expected YCbCr images in NCHW layout")
    y, cb, cr = image.unbind(1)
    luminance = y * 255.0 - 16.0
    blue_difference = cb * 255.0 - 128.0
    red_difference = cr * 255.0 - 128.0
    red = (1.164383 * luminance + 1.596027 * red_difference) / 255.0
    green = (1.164383 * luminance - 0.391762 * blue_difference - 0.812968 * red_difference) / 255.0
    blue = (1.164383 * luminance + 2.017232 * blue_difference) / 255.0
    return torch.stack((red, green, blue), dim=1)
