"""
Preprocessing utilities for face-centric deepfake workflows.

Standalone modules (not wired into training/inference yet):

* :mod:`preprocessing.face_extraction` — video → cropped faces (MTCNN).
* :mod:`preprocessing.transforms` — resize / crop / ImageNet normalization.

Optional dependencies for face extraction::

    pip install facenet-pytorch opencv-python

``torch`` and ``torchvision`` are used by transforms; install ``torchvision`` if missing.
"""

from .transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    imagenet_normalize_tensor,
    imagenet_preprocess_pipeline,
)

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "imagenet_normalize_tensor",
    "imagenet_preprocess_pipeline",
]
