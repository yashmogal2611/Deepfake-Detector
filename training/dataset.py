"""Dataset and DataLoader construction with shared ImageNet-style preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from preprocessing.transforms import imagenet_preprocess_pipeline

PathLike = Union[str, Path]

# Default dataset root (ImageFolder layout: class subfolders).
DEFAULT_DEBUG_DATA_ROOT = Path("data")
DEFAULT_SPLIT_DATA_ROOT = DEFAULT_DEBUG_DATA_ROOT


def resolve_split_directories(root: PathLike) -> Tuple[Path, Optional[Path], Optional[Path]]:
    """
    Resolve ``train/``, ``val`` or ``validation/``, and optional ``test/`` under ``root``.

    Each split directory must follow ImageFolder layout (one subdirectory per class).
    """
    r = Path(root)
    if not r.is_dir():
        raise FileNotFoundError(f"Data root is not a directory: {r}")

    def first_existing(names: Tuple[str, ...]) -> Optional[Path]:
        for name in names:
            p = r / name
            if p.is_dir():
                return p
        return None

    train_dir = first_existing(("train", "training"))
    val_dir = first_existing(("val", "validation", "valid"))
    test_dir = first_existing(("test", "testing"))

    if train_dir is None:
        raise FileNotFoundError(
            f"No training split found under {r}. Create a subdirectory named "
            f"'train' or 'training' containing class folders (e.g. real/, fake/)."
        )
    return train_dir, val_dir, test_dir


def create_eval_folder_dataloader(
    folder: PathLike,
    *,
    batch_size: int = 16,
    num_workers: int = 2,
    pin_memory: Optional[bool] = None,
) -> DataLoader:
    """Single-split loader with deterministic preprocessing (for val/test)."""
    transform = imagenet_preprocess_pipeline(train=False)
    ds = ImageFolder(root=str(folder), transform=transform)
    if pin_memory is None:
        pin_memory = bool(torch.cuda.is_available())
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def create_imagefolder_dataloaders(
    train_dir: PathLike,
    val_dir: Optional[PathLike] = None,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle_train: bool = True,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Build train/val DataLoaders from directory layout compatible with
    :class:`~torchvision.datasets.ImageFolder` (one subdirectory per class).

    Training split uses :func:`~preprocessing.transforms.imagenet_preprocess_pipeline` with
    ``train=True`` (augmentations); validation uses ``train=False`` (deterministic).
    Tensors are ``(3, 224, 224)`` with ImageNet normalization.
    """
    train_transform = imagenet_preprocess_pipeline(train=True)
    eval_transform = imagenet_preprocess_pipeline(train=False)
    if pin_memory is None:
        pin_memory = bool(torch.cuda.is_available())

    train_ds = ImageFolder(root=str(train_dir), transform=train_transform)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_loader: Optional[DataLoader] = None
    if val_dir is not None:
        val_ds = ImageFolder(root=str(val_dir), transform=eval_transform)
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return train_loader, val_loader


def create_debug_imagefolder_dataloader(
    data_root: PathLike,
    *,
    max_samples: int = 100,
    batch_size: int = 16,
    num_workers: int = 2,
    pin_memory: bool = True,
    shuffle: bool = True,
) -> DataLoader:
    """
    Small, fast loader: first ``max_samples`` entries of an ImageFolder at ``data_root``.

    Uses deterministic preprocessing only (resize → center crop → ImageNet norm, no heavy aug).
    """
    transform = imagenet_preprocess_pipeline(train=False)
    full = ImageFolder(root=str(data_root), transform=transform)
    n = min(max(0, max_samples), len(full))
    if n == 0:
        raise ValueError(f"No samples found under ImageFolder root: {data_root}")
    subset = Subset(full, list(range(n)))
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
    )
