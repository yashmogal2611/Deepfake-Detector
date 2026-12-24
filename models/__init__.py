"""Model package exposing all supported deepfake detector backbones."""

from .efficientformer_model import EfficientFormerModel
from .efficientnet_model import EfficientNetModel
from .fastervit_model import FasterViTModel

MODEL_REGISTRY = {
    "efficientnet_b3": EfficientNetModel,
    "faster_vit_2_224": FasterViTModel,
    "fastervit_2_224": FasterViTModel,
    "efficientformer_v2_s1": EfficientFormerModel,
    "efficientformerv2_s1": EfficientFormerModel,
}


def create_model(model_name: str, pretrained: bool = True):
    """Factory to create one of the supported binary-classification models."""
    key = model_name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model '{model_name}'. Available: {sorted(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[key](pretrained=pretrained)
