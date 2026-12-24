"""Fusion logic for combining logits from multiple binary classifiers."""

from typing import Iterable, Sequence

import torch

DEFAULT_ENSEMBLE_WEIGHTS = (0.28, 0.42, 0.30)


def _normalize_logit_shape(logit: torch.Tensor) -> torch.Tensor:
    """Convert logits to shape [B, 1] for stable weighted fusion."""
    if logit.ndim == 1:
        return logit.unsqueeze(1)
    if logit.ndim == 2 and logit.shape[1] == 1:
        return logit
    raise ValueError(
        f"Expected logit shape [B] or [B, 1], but received tensor with shape {tuple(logit.shape)}."
    )


def fuse_logits(
    model_logits: Iterable[torch.Tensor], weights: Sequence[float] = DEFAULT_ENSEMBLE_WEIGHTS
) -> torch.Tensor:
    """Weighted-average logits from three models before probability conversion."""
    logits = [_normalize_logit_shape(logit) for logit in model_logits]
    if len(logits) != 3:
        raise ValueError(f"Expected logits from exactly 3 models, but received {len(logits)}.")
    if len(weights) != 3:
        raise ValueError(f"Expected exactly 3 weights, but received {len(weights)}.")
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0, but received sum={sum(weights):.6f}.")

    # Fusion block: weighted averaging of raw model logits.
    final_logit = (
        weights[0] * logits[0] + weights[1] * logits[1] + weights[2] * logits[2]
    )
    return final_logit


def logits_to_probability(final_logit: torch.Tensor) -> torch.Tensor:
    """Apply sigmoid only after logits are fused."""
    return torch.sigmoid(final_logit)
