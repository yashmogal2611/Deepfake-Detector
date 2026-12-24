"""High-level training helpers to run one selected model at a time."""

import gc
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from models import create_model
from preprocessing.transforms import imagenet_preprocess_pipeline
from training.trainer import TrainingConfig, evaluate_model, train_model

from .dataset import (
    DEFAULT_DEBUG_DATA_ROOT,
    DEFAULT_SPLIT_DATA_ROOT,
    create_debug_imagefolder_dataloader,
    create_eval_folder_dataloader,
    create_imagefolder_dataloaders,
    resolve_split_directories,
)

PathLike = Union[str, Path]


def train_single_model(
    model_name: str,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    config: Optional[TrainingConfig] = None,
    pretrained: bool = True,
) -> Dict[str, object]:
    """Train a single selected backbone independently via shared training logic."""
    cfg = config or TrainingConfig()

    model = create_model(model_name=model_name, pretrained=pretrained)
    history = train_model(model=model, train_loader=train_loader, val_loader=val_loader, config=cfg)
    return {"model_name": model_name, "model": model, "history": history}


def run_debug_training(
    data_root: Optional[PathLike] = None,
    *,
    checkpoint_path: PathLike = "efficientnet_debug.pth",
    pretrained: bool = True,
    learning_rate: float = 1e-4,
) -> Dict[str, object]:
    """
    Fast pipeline check: EfficientNet-B3 only, ≤100 images, light preprocessing, AMP on CUDA.

    Expects ``data_root`` in ImageFolder format (class subdirectories). Defaults to
    ``DEFAULT_DEBUG_DATA_ROOT`` if omitted.
    """
    root = Path(data_root) if data_root is not None else DEFAULT_DEBUG_DATA_ROOT
    if not root.is_dir():
        raise FileNotFoundError(f"Debug data root is not a directory: {root}")

    train_loader = create_debug_imagefolder_dataloader(
        root,
        max_samples=100,
        batch_size=16,
        num_workers=2,
        pin_memory=True,
    )

    cfg = TrainingConfig(
        debug=True,
        debug_epochs=6,
        debug_log_interval=5,
        learning_rate=learning_rate,
        early_stopping_patience=0,
        freeze_backbone_epochs=0,
    )

    result = train_single_model(
        "efficientnet_b3",
        train_loader,
        val_loader=None,
        config=cfg,
        pretrained=pretrained,
    )

    out = Path(checkpoint_path)
    model = result["model"]
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "efficientnet_b3",
            "debug": True,
            "data_root": str(root.resolve()),
        },
        out,
    )
    result["checkpoint_path"] = str(out.resolve())
    print(f"[debug] Saved checkpoint to {out.resolve()}", flush=True)
    return result


_DEBUG_MODEL_SEQUENCE = (
    ("efficientnet_b3", "efficientnet_debug.pth", "Training EfficientNet..."),
    ("faster_vit_2_224", "fastervit_debug.pth", "Training FasterViT..."),
    ("efficientformer_v2_s1", "efficientformer_debug.pth", "Training EfficientFormer..."),
)


def run_debug_training_all_models(
    data_root: Optional[PathLike] = None,
    *,
    pretrained: bool = True,
    learning_rate: float = 1e-4,
) -> Dict[str, object]:
    """
    Train EfficientNet-B3, FasterViT-2-224, and EfficientFormerV2-S1 sequentially on the
    same small debug subset (100 samples, no val, AMP on CUDA).

    Saves ``efficientnet_debug.pth``, ``fastervit_debug.pth``, ``efficientformer_debug.pth``
    in the current working directory unless paths are made absolute by the caller (fixed names).
    """
    root = Path(data_root) if data_root is not None else DEFAULT_DEBUG_DATA_ROOT
    if not root.is_dir():
        raise FileNotFoundError(f"Debug data root is not a directory: {root}")

    train_loader = create_debug_imagefolder_dataloader(
        root,
        max_samples=100,
        batch_size=16,
        num_workers=2,
        pin_memory=True,
    )

    cfg = TrainingConfig(
        debug=True,
        debug_epochs=6,
        debug_log_interval=5,
        learning_rate=learning_rate,
        early_stopping_patience=0,
        freeze_backbone_epochs=0,
    )

    results: Dict[str, object] = {}
    checkpoint_paths: Dict[str, str] = {}

    for model_key, ckpt_name, banner in _DEBUG_MODEL_SEQUENCE:
        print(banner, flush=True)
        result = train_single_model(
            model_key,
            train_loader,
            val_loader=None,
            config=cfg,
            pretrained=pretrained,
        )
        out = Path(ckpt_name)
        model = result["model"]
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_name": model_key,
                "debug": True,
                "data_root": str(root.resolve()),
            },
            out,
        )
        checkpoint_paths[model_key] = str(out.resolve())
        print(f"[debug] Saved {model_key} -> {out.resolve()}", flush=True)
        results[model_key] = {
            "model_name": result["model_name"],
            "history": result["history"],
        }
        del model
        del result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results["checkpoint_paths"] = checkpoint_paths
    results["data_root"] = str(root.resolve())
    return results


_SMALL_DATASET_THRESHOLD = 500

_FULL_TRAIN_MODELS: List[tuple[str, str, str]] = [
    ("efficientnet_b3", "efficientnet_b3.pth", "Training EfficientNet-B3 (full split data)..."),
    ("faster_vit_2_224", "faster_vit_2_224.pth", "Training FasterViT-2-224 (full split data)..."),
    ("efficientformer_v2_s1", "efficientformer_v2_s1.pth", "Training EfficientFormerV2-S1 (full split data)..."),
]


def run_full_training_from_splits(
    data_root: Optional[PathLike] = None,
    *,
    batch_size: int = 8,
    num_workers: int = 2,
    epochs: int = 10,
    learning_rate: float = 1e-4,
    pretrained: bool = True,
    freeze_backbone_epochs: int = 2,
    early_stopping_patience: int = 8,
    checkpoint_dir: PathLike = "checkpoints",
    model_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Train on ``<root>/train`` with validation on ``<root>/val`` or ``<root>/validation``.

    Optionally evaluates on ``<root>/test`` after each model and prints metrics.
    Saves one checkpoint per model under ``checkpoint_dir``.

    If the training split has fewer than 500 samples, a fast profile is applied
    (8 epochs, batch 8, no early stopping, ``freeze_backbone_epochs=1``) and a warning is printed.

    Default ``data_root`` is ``DEFAULT_SPLIT_DATA_ROOT`` (``data``).
    """
    root = Path(data_root) if data_root is not None else DEFAULT_SPLIT_DATA_ROOT
    train_dir, val_dir, test_dir = resolve_split_directories(root)

    train_sample_count = len(ImageFolder(root=str(train_dir)))
    use_small_profile = train_sample_count < _SMALL_DATASET_THRESHOLD

    if use_small_profile:
        print(
            "Small dataset detected — using fast training configuration",
            flush=True,
        )
        epochs = 8
        batch_size = 8
        early_stopping_patience = 0
        freeze_backbone_epochs = 1

    train_loader, val_loader = create_imagefolder_dataloaders(
        train_dir,
        val_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = None
    if test_dir is not None:
        test_loader = create_eval_folder_dataloader(
            test_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
        )

    cfg = TrainingConfig(
        debug=False,
        epochs=epochs,
        learning_rate=learning_rate,
        freeze_backbone_epochs=freeze_backbone_epochs,
        early_stopping_patience=early_stopping_patience if val_loader is not None else 0,
        early_stopping_metric="val_loss",
    )

    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sequence = _FULL_TRAIN_MODELS
    if model_names is not None:
        name_set = {m.lower() for m in model_names}
        sequence = [t for t in _FULL_TRAIN_MODELS if t[0].lower() in name_set]
        if not sequence:
            raise ValueError(f"No matching models in {model_names}.")

    results: Dict[str, object] = {}
    criterion = nn.BCEWithLogitsLoss()

    for model_key, ckpt_fname, banner in sequence:
        print(banner, flush=True)
        print(f"  train: {train_dir}", flush=True)
        if val_dir is not None:
            print(f"  val:   {val_dir}", flush=True)
        if test_dir is not None:
            print(f"  test:  {test_dir}", flush=True)

        result = train_single_model(
            model_key,
            train_loader,
            val_loader=val_loader,
            config=cfg,
            pretrained=pretrained,
        )
        model = result["model"]
        device = next(model.parameters()).device

        if test_loader is not None:
            test_metrics = evaluate_model(model, test_loader, criterion, device)
            auc_v = test_metrics.get("auc", float("nan"))
            auc_s = f"{auc_v:.4f}" if auc_v == auc_v else "nan"
            print(
                f"  Test — loss: {test_metrics['loss']:.4f}, "
                f"acc: {test_metrics['accuracy']:.4f}, "
                f"auc: {auc_s}",
                flush=True,
            )

        ckpt_path = out_dir / ckpt_fname
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_name": model_key,
                "debug": False,
                "data_root": str(root.resolve()),
                "train_dir": str(train_dir.resolve()),
                "val_dir": str(val_dir.resolve()) if val_dir else None,
                "test_dir": str(test_dir.resolve()) if test_dir else None,
            },
            ckpt_path,
        )
        print(f"  Saved checkpoint -> {ckpt_path.resolve()}", flush=True)

        results[model_key] = {
            "model_name": result["model_name"],
            "history": result["history"],
            "checkpoint_path": str(ckpt_path.resolve()),
        }
        del model
        del result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results["data_root"] = str(root.resolve())
    results["checkpoint_dir"] = str(out_dir.resolve())
    return results


__all__ = [
    "DEFAULT_DEBUG_DATA_ROOT",
    "DEFAULT_SPLIT_DATA_ROOT",
    "create_debug_imagefolder_dataloader",
    "create_imagefolder_dataloaders",
    "create_eval_folder_dataloader",
    "imagenet_preprocess_pipeline",
    "resolve_split_directories",
    "run_debug_training",
    "run_debug_training_all_models",
    "run_full_training_from_splits",
    "train_single_model",
]


if __name__ == "__main__":
    run_full_training_from_splits()
