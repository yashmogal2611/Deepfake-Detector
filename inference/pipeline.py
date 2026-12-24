from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Union

import numpy as np
import torch
from PIL import Image

# ✅ MODEL IMPORTS
from models.efficientnet_model import EfficientNetModel
from models.fastervit_model import FasterViTModel
from models.efficientformer_model import EfficientFormerModel

# ✅ OTHER IMPORTS
from preprocessing.transforms import imagenet_preprocess_pipeline
from explainability.gradcam import generate_ensemble_gradcam


# ✅ TYPE
ImageInput = Union[Image.Image, np.ndarray]

# ✅ PREPROCESS CACHE
_inference_preprocess = None


def _get_inference_preprocess():
    global _inference_preprocess
    if _inference_preprocess is None:
        _inference_preprocess = imagenet_preprocess_pipeline(train=False)
    return _inference_preprocess


def preprocess_image(image: ImageInput) -> torch.Tensor:
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    else:
        raise TypeError("Input must be PIL or numpy image")

    tensor = _get_inference_preprocess()(pil_image)
    return tensor.unsqueeze(0)


class EnsembleInferencePipeline:
    def __init__(
        self,
        checkpoint_paths: Optional[Mapping[str, Union[str, Path]]] = None,
        device: Optional[str] = None,
        pretrained_backbones: bool = False,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # ✅ MODELS
        self.models: Dict[str, torch.nn.Module] = {
            "efficientnet_b3": EfficientNetModel(pretrained=pretrained_backbones),
            "faster_vit_2_224": FasterViTModel(pretrained=pretrained_backbones),
            "efficientformer_v2_s1": EfficientFormerModel(pretrained=pretrained_backbones),
        }

        # ✅ DEFAULT CHECKPOINTS
        if checkpoint_paths is None:
            project_root = Path(__file__).resolve().parents[1]
            checkpoint_paths = {
                "efficientnet_b3": project_root / "checkpoints" / "efficientnet_b3.pth",
                "faster_vit_2_224": project_root / "checkpoints" / "faster_vit_2_224.pth",
                "efficientformer_v2_s1": project_root / "checkpoints" / "efficientformer_v2_s1.pth",
            }

        self.load_checkpoints(checkpoint_paths)

        for name, model in self.models.items():
            model.to(self.device)
            model.eval()
            print(f"{name} loaded successfully")

    def load_checkpoints(
        self, checkpoint_paths: Mapping[str, Union[str, Path]]
    ) -> None:
        for name, path_str in checkpoint_paths.items():

            if name not in self.models:
                raise ValueError(f"Unknown model: {name}")

            path = Path(path_str)
            if not path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {path}")

            checkpoint = torch.load(path, map_location=self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)

            self.models[name].load_state_dict(state_dict)

    def predict(self, image: ImageInput) -> Dict[str, object]:

        input_tensor = preprocess_image(image).to(self.device)

        with torch.no_grad():

            logits = {
                name: model(input_tensor)
                for name, model in self.models.items()
            }

            # ✅ WEIGHTED ENSEMBLE
            final_logit = (
                0.35 * logits["efficientnet_b3"] +
                0.50 * logits["faster_vit_2_224"] +
                0.15 * logits["efficientformer_v2_s1"]
            )

            final_prob = torch.sigmoid(final_logit).item()

        # ✅ PER MODEL OUTPUT
        per_model_probs = {
            name: float(torch.sigmoid(logit).item())
            for name, logit in logits.items()
        }

        # ✅ GRADCAM
        gradcam_result = generate_ensemble_gradcam(
            models=self.models,
            input_tensor=input_tensor,
            image=image,
        )

        prediction = int(final_prob >= 0.5)

        return {
            "prediction": prediction,
            "label": "real" if prediction == 1 else "fake",
            "probability": float(final_prob),
            "per_model_probabilities": per_model_probs,
            "gradcam_visualization": gradcam_result["overlay_image"],
            "combined_heatmap": gradcam_result["combined_heatmap"],
            "per_model_heatmaps": gradcam_result["per_model_heatmaps"],
        }