"""Ensemble utilities for combining model logits."""

from .fusion import DEFAULT_ENSEMBLE_WEIGHTS, fuse_logits, logits_to_probability

__all__ = ["DEFAULT_ENSEMBLE_WEIGHTS", "fuse_logits", "logits_to_probability"]
