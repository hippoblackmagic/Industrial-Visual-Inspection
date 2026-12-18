"""Image loading, validation, resizing, normalisation and augmentation."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

from config import ALLOWED_EXTENSIONS, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

Image.MAX_IMAGE_PIXELS = 50_000_000  # guard against decompression bombs


class UnsupportedImageError(ValueError):
    """Raised when an input cannot be decoded as a usable RGB image."""


def load_image_safe(src: Union[str, Path, bytes, "io.IOBase"], min_side: int = 32) -> Image.Image:
    """Decode an image from a path, bytes or file-like object and return RGB PIL image."""
    try:
        if isinstance(src, (str, Path)):
            if Path(src).suffix.lower() not in ALLOWED_EXTENSIONS:
                raise UnsupportedImageError(
                    f"Unsupported file type '{Path(src).suffix}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")
            data = Path(src).read_bytes()
        elif isinstance(src, (bytes, bytearray)):
            data = bytes(src)
        elif hasattr(src, "getvalue"):
            data = src.getvalue()
        else:
            data = src.read()
        Image.open(io.BytesIO(data)).verify()          # cheap integrity check
        img = Image.open(io.BytesIO(data))
        img.load()
        img = img.convert("RGB")
    except UnsupportedImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise UnsupportedImageError(f"Could not read the image: {exc}") from exc
    if min(img.size) < min_side:
        raise UnsupportedImageError(f"Image is too small ({img.size[0]}x{img.size[1]}); minimum side is {min_side}px.")
    return img


def build_transform(size: int = IMAGE_SIZE, augment: str = "none") -> T.Compose:
    """augment: 'none' | 'light' (photometric only) | 'strong' (flips, rotation, colour)."""
    ops = [T.Resize((size, size))]
    if augment == "light":
        ops.append(T.ColorJitter(brightness=0.1, contrast=0.1))
    elif augment == "strong":
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(10),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)]
    elif augment != "none":
        raise ValueError(f"Unknown augmentation level: {augment}")
    ops += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


def preprocess_pil(img: Image.Image, size: int = IMAGE_SIZE) -> torch.Tensor:
    """PIL image -> normalised tensor of shape [1, 3, size, size]."""
    return build_transform(size, "none")(img).unsqueeze(0)


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalisation. Accepts [B,3,H,W] or [3,H,W]."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(-1, 1, 1)
    return (x * std + mean).clamp(0, 1)


def tensor_to_uint8(x: torch.Tensor) -> np.ndarray:
    """[3,H,W] normalised tensor -> HxWx3 uint8 RGB."""
    return (denormalize(x).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
