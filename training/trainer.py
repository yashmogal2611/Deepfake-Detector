"""Reusable training pipeline for binary deepfake classifiers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Set

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader


@dataclass
class TrainingConfig:
    epochs: int = 5
    learning_rate: float = 1e-4
    device: Optional[str] = None
    freeze_backbone_epochs: int = 0
    early_stopping_patience: int = 8
    early_stopping_metric: Literal["val_loss", "val_auc"] = "val_loss"
    early_stopping_min_delta: float = 0.0
    debug: bool = False
    debug_epochs: int = 6
    debug_log_interval: int = 5


def _resolve_device(device: Optional[str]) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _ensure_logit_shape(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 1:
        return logits.unsqueeze(1)
    return logits


def _collect_classifier_param_ids(backbone: nn.Module) -> Set[int]:
    ids: Set[int] = set()
    if not hasattr(backbone, "get_classifier"):
        return ids
    cls = backbone.get_classifier()

    def add_module(m: nn.Module) -> None:
        for p in m.parameters():
            ids.add(id(p))

    if isinstance(cls, nn.Module):
        add_module(cls)
    elif isinstance(cls, (tuple, list)):
        for c in cls:
            if isinstance(c, nn.Module):
                add_module(c)
    return ids


def set_backbone_freeze(model: nn.Module, head_only: bool) -> None:
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        for p in model.parameters():
            p.requires_grad = not head_only
        return

    head_ids = _collect_classifier_param_ids(backbone)
    if not head_ids:
        for p in model.parameters():
            p.requires_grad = True
        return

    for p in model.parameters():
        p.requires_grad = id(p) in head_ids if head_only else True


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: Adam,
    criterion: nn.Module,
    device: torch.device,
    *,
    scaler: Optional[torch.amp.GradScaler] = None,
    debug: bool = False,
    debug_log_interval: int = 20,
    epoch_index: int = 0,
) -> Dict[str, float]:

    model.train()
    running_loss = 0.0
    running_correct = 0.0
    total_samples = 0
    use_amp = scaler is not None

    for batch_idx, (inputs, labels) in enumerate(dataloader):
        inputs = inputs.to(device)
        labels = labels.float().view(-1, 1).to(device)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = _ensure_logit_shape(model(inputs))
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = _ensure_logit_shape(model(inputs))
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).float()
            running_correct += (predictions == labels).sum().item()

        running_loss += loss.item() * inputs.size(0)
        total_samples += inputs.size(0)

        # 🔥 BATCH LOGGING
        if batch_idx % debug_log_interval == 0:
            print(
                f"Epoch {epoch_index+1} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}",
                flush=True,
            )

    return {
        "loss": running_loss / max(total_samples, 1),
        "accuracy": running_correct / max(total_samples, 1),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:

    model.eval()
    running_loss = 0.0
    running_correct = 0.0
    total_samples = 0
    prob_chunks: List[torch.Tensor] = []
    label_chunks: List[torch.Tensor] = []

    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.float().view(-1, 1).to(device)

        logits = _ensure_logit_shape(model(inputs))
        loss = criterion(logits, labels)

        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).float()

        running_correct += (predictions == labels).sum().item()
        running_loss += loss.item() * inputs.size(0)
        total_samples += inputs.size(0)

        prob_chunks.append(probabilities.detach().cpu())
        label_chunks.append(labels.detach().cpu())

    metrics = {
        "loss": running_loss / max(total_samples, 1),
        "accuracy": running_correct / max(total_samples, 1),
    }

    return metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    config: Optional[TrainingConfig] = None,
) -> List[Dict[str, float]]:

    cfg = config or TrainingConfig()
    device = _resolve_device(cfg.device)
    model = model.to(device)

    num_epochs = cfg.epochs
    optimizer = Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    scheduler = CosineAnnealingLR(optimizer, T_max=max(num_epochs, 1))

    history: List[Dict[str, float]] = []

    for epoch in range(num_epochs):

        print(f"\n========== Epoch {epoch+1}/{num_epochs} ==========", flush=True)

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch_index=epoch,
        )

        print(
            f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.4f}",
            flush=True,
        )

        if val_loader is not None:
            val_metrics = evaluate_model(model, val_loader, criterion, device)

            print(
                f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}",
                flush=True,
            )

        scheduler.step()

        history.append(train_metrics)

    return history