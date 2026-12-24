"""
Image transforms: resize → center crop → ImageNet normalization.

Training mode adds torchvision augmentations (flip, rotation, color jitter, blur, JPEG
simulation, random erasing); validation and inference use no augmentation.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torchvision import transforms
from torchvision.transforms.functional import pil_to_tensor, to_pil_image
from torchvision.transforms.v2 import functional as F_v2

# ImageNet statistics (RGB, [0, 1] tensor space)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


class RandomJPEGCompression:
    """
    Simulate JPEG artifacts using :func:`torchvision.transforms.v2.functional.jpeg`.

    Randomly picks an integer quality in ``[quality_min, quality_max]`` (inclusive).
    """

    def __init__(self, quality_min: int = 60, quality_max: int = 95) -> None:
        if not (1 <= quality_min <= quality_max <= 100):
            raise ValueError(
                f"quality_min and quality_max must satisfy 1 <= min <= max <= 100, "
                f"got {(quality_min, quality_max)}"
            )
        self.quality_min = quality_min
        self.quality_max = quality_max

    def __call__(self, pic):
        tensor_uint8 = pil_to_tensor(pic)
        q = int(torch.randint(self.quality_min, self.quality_max + 1, (1,)).item())
        out = F_v2.jpeg(tensor_uint8, quality=q)
        return to_pil_image(out)


def imagenet_preprocess_pipeline(train: bool = False) -> transforms.Compose:
    """
    Resize to 256×256, center-crop 224×224, convert to tensor, ImageNet-normalize.

    When ``train=True``, order is:

    #. PIL: ``RandomHorizontalFlip``, ``RandomRotation`` (±10°), ``ColorJitter``,
       ``GaussianBlur`` (p=0.15), JPEG simulation (quality 60–95 via ``F_v2.jpeg``)
    #. ``Resize`` / ``CenterCrop``
    #. ``ToTensor`` → ``RandomErasing`` (p=0.2) → ``Normalize``

    Expects a PIL Image; output is a normalized float tensor ``(3, 224, 224)``.
    """
    deterministic: list = [
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]

    if not train:
        return transforms.Compose(deterministic)

    training_steps: list = [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomApply(
            [
                transforms.GaussianBlur(
                    kernel_size=3,
                    sigma=(0.1, 2.0),
                )
            ],
            p=0.15,
        ),
        RandomJPEGCompression(quality_min=60, quality_max=95),
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return transforms.Compose(training_steps)


def imagenet_normalize_tensor(x: torch.Tensor) -> torch.Tensor:
    """
    Apply ImageNet mean/std to a tensor shaped (C, H, W) or (N, C, H, W) in [0, 1].

    Does not resize or crop; use :func:`imagenet_preprocess_pipeline` for full preprocessing.
    """
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(-1, 1, 1)
    if x.dim() == 4:
        mean = mean.view(1, -1, 1, 1)
        std = std.view(1, -1, 1, 1)
    return (x - mean) / std
