"""Explainability utilities for ensemble deepfake detection."""

from .gradcam import generate_ensemble_gradcam

__all__ = ["generate_ensemble_gradcam"]
