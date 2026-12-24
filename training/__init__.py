"""Reusable training pipeline components for model-independent training."""

from preprocessing.transforms import imagenet_preprocess_pipeline

from .dataset import (
    DEFAULT_DEBUG_DATA_ROOT,
    DEFAULT_SPLIT_DATA_ROOT,
    create_debug_imagefolder_dataloader,
    create_eval_folder_dataloader,
    create_imagefolder_dataloaders,
    resolve_split_directories,
)
from .pipeline import (
    run_debug_training,
    run_debug_training_all_models,
    run_full_training_from_splits,
    train_single_model,
)
from .trainer import (
    TrainingConfig,
    evaluate_model,
    set_backbone_freeze,
    train_model,
    train_one_epoch,
)

__all__ = [
    "DEFAULT_DEBUG_DATA_ROOT",
    "DEFAULT_SPLIT_DATA_ROOT",
    "TrainingConfig",
    "create_debug_imagefolder_dataloader",
    "create_eval_folder_dataloader",
    "create_imagefolder_dataloaders",
    "evaluate_model",
    "imagenet_preprocess_pipeline",
    "resolve_split_directories",
    "run_debug_training",
    "run_debug_training_all_models",
    "run_full_training_from_splits",
    "set_backbone_freeze",
    "train_model",
    "train_one_epoch",
    "train_single_model",
]
