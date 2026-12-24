"""Grad-CAM explainability for the three-model deepfake ensemble."""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn

from ensemble.fusion import DEFAULT_ENSEMBLE_WEIGHTS

ImageInput = Union[Image.Image, np.ndarray]


def _resolve_module_by_name(root: nn.Module, module_path: str) -> Optional[nn.Module]:
    """Resolve a nested module by dotted path (e.g. stages.3.blocks.5)."""
    current: nn.Module = root
    for token in module_path.split("."):
        if token.isdigit():
            index = int(token)
            if not hasattr(current, "__getitem__"):
                return None
            try:
                current = current[index]
            except Exception:
                return None
        else:
            if not hasattr(current, token):
                return None
            current = getattr(current, token)
    return current


def _find_last_conv2d(module: nn.Module) -> nn.Module:
    """Fallback target: the last conv layer in model traversal order."""
    last_conv = None
    for _, submodule in module.named_modules():
        if isinstance(submodule, nn.Conv2d):
            last_conv = submodule
    if last_conv is None:
        raise RuntimeError("Unable to find a Conv2d layer for Grad-CAM target selection.")
    return last_conv


def _reshape_tokens_to_map(tensor: torch.Tensor) -> torch.Tensor:
    """Convert token-like activations [B, N, C] into feature maps [B, C, H, W]."""
    if tensor.ndim != 3:
        return tensor

    batch, tokens, channels = tensor.shape
    side = int(math.sqrt(tokens))
    if side * side == tokens:
        spatial_tokens = tensor
    else:
        side_minus_one = int(math.sqrt(max(tokens - 1, 1)))
        if side_minus_one * side_minus_one == tokens - 1:
            spatial_tokens = tensor[:, 1:, :]
            side = side_minus_one
        else:
            raise ValueError(
                f"Cannot reshape token tensor with shape {tuple(tensor.shape)} to spatial map."
            )

    return spatial_tokens.transpose(1, 2).reshape(batch, channels, side, side)


def _normalize_heatmap(cam: torch.Tensor) -> torch.Tensor:
    """Normalize Grad-CAM map to [0, 1] per sample."""
    flat = cam.view(cam.size(0), -1)
    cam_min = flat.min(dim=1).values.view(-1, 1, 1)
    cam_max = flat.max(dim=1).values.view(-1, 1, 1)
    return (cam - cam_min) / (cam_max - cam_min + 1e-8)


def _to_rgb_image(image: ImageInput, size: Tuple[int, int] = (224, 224)) -> Image.Image:
    """Convert input image to RGB PIL image at target size."""
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    else:
        raise TypeError("Input must be PIL image or numpy array.")
    return pil_image.resize(size, Image.BILINEAR)


def _overlay_heatmap_on_image(
    image: ImageInput, heatmap: np.ndarray, alpha: float = 0.45
) -> np.ndarray:
    """Create a colored Grad-CAM overlay using PIL."""
    base = _to_rgb_image(image, size=(224, 224))
    heatmap_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)
    heatmap_img = Image.fromarray(heatmap_uint8, mode="L")
    colored = ImageOps.colorize(heatmap_img, black="#000000", white="#ff3300")
    overlay = Image.blend(base, colored, alpha=alpha)
    return np.asarray(overlay)


def _resolve_target_layer(model_key: str, model: nn.Module) -> nn.Module:
    """Select architecture-appropriate Grad-CAM target layer for each model."""
    backbone = getattr(model, "backbone", model)
    key = model_key.lower()

    candidate_paths = {
        # EfficientNet-B3: last convolutional layer.
        "efficientnet_b3": ["conv_head"],
        # FasterViT / compatibility fallback: final attention/feature block.
        "faster_vit_2_224": [
            "final_conv.conv_scale.conv",
            "stages.3.blocks.3.mlp.fc2",
            "stages.3.blocks.3",
        ],
        "fastervit_2_224": [
            "final_conv.conv_scale.conv",
            "stages.3.blocks.3.mlp.fc2",
            "stages.3.blocks.3",
        ],
        # EfficientFormerV2: last transformer stage.
        "efficientformer_v2_s1": [
            "stages.3.blocks.5.mlp.fc2.conv",
            "stages.3.blocks.5",
            "stages.3",
        ],
        "efficientformerv2_s1": [
            "stages.3.blocks.5.mlp.fc2.conv",
            "stages.3.blocks.5",
            "stages.3",
        ],
    }

    for path in candidate_paths.get(key, []):
        layer = _resolve_module_by_name(backbone, path)
        if isinstance(layer, nn.Module):
            return layer
    return _find_last_conv2d(backbone)


class GradCAM:
    """Hook-based Grad-CAM generator for a single model."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._forward_hook_handle = self.target_layer.register_forward_hook(
            self._save_activation
        )
        self._backward_hook_handle = self.target_layer.register_full_backward_hook(
            self._save_gradient
        )

    def _save_activation(self, module, inputs, output) -> None:
        if isinstance(output, (tuple, list)):
            output = output[0]
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        grad = grad_output[0] if isinstance(grad_output, (tuple, list)) else grad_output
        self.gradients = grad

    def remove_hooks(self) -> None:
        self._forward_hook_handle.remove()
        self._backward_hook_handle.remove()

    def generate(
        self, input_tensor: torch.Tensor, target_size: Tuple[int, int] = (224, 224)
    ) -> torch.Tensor:
        """Generate normalized Grad-CAM map [B, H, W] for binary-logit model output."""
        self.model.zero_grad(set_to_none=True)
        output = self.model(input_tensor)
        logits = output if isinstance(output, torch.Tensor) else output[0]

        if logits.ndim == 2 and logits.shape[1] == 1:
            score = logits[:, 0]
        elif logits.ndim == 1:
            score = logits
        else:
            score = logits[:, 0]

        score.sum().backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        activations = _reshape_tokens_to_map(self.activations)
        gradients = _reshape_tokens_to_map(self.gradients)
        if activations.ndim != 4 or gradients.ndim != 4:
            raise ValueError(
                f"Expected 4D feature maps, got activations={activations.shape}, gradients={gradients.shape}"
            )

        # CAM computation block: global-average weights over gradients then weighted sum.
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1))
        cam = F.interpolate(
            cam.unsqueeze(1), size=target_size, mode="bilinear", align_corners=False
        ).squeeze(1)
        return _normalize_heatmap(cam.detach())


def generate_ensemble_gradcam(
    models: Mapping[str, nn.Module],
    input_tensor: torch.Tensor,
    image: ImageInput,
    weights: Sequence[float] = DEFAULT_ENSEMBLE_WEIGHTS,
) -> Dict[str, object]:
    """Generate per-model Grad-CAM maps and weighted ensemble Grad-CAM overlay."""
    if len(weights) != 3:
        raise ValueError(f"Expected 3 ensemble weights, received {len(weights)}.")

    model_order = ["efficientnet_b3", "faster_vit_2_224", "efficientformer_v2_s1"]
    missing = [name for name in model_order if name not in models]
    if missing:
        raise ValueError(f"Missing required models for Grad-CAM generation: {missing}")

    per_model_heatmaps: Dict[str, np.ndarray] = {}
    for model_name in model_order:
        model = models[model_name]
        target_layer = _resolve_target_layer(model_name, model)
        cam_engine = GradCAM(model=model, target_layer=target_layer)
        try:
            cam_tensor = cam_engine.generate(input_tensor=input_tensor, target_size=(224, 224))
        finally:
            cam_engine.remove_hooks()
        per_model_heatmaps[model_name] = cam_tensor[0].cpu().numpy()

    # Fusion block: combine normalized heatmaps with ensemble weights.
    combined_heatmap = (
        weights[0] * per_model_heatmaps["efficientnet_b3"]
        + weights[1] * per_model_heatmaps["faster_vit_2_224"]
        + weights[2] * per_model_heatmaps["efficientformer_v2_s1"]
    )
    combined_heatmap = np.clip(combined_heatmap, 0.0, 1.0)

    # Visualization block: overlay ensemble Grad-CAM on the original image.
    overlay_image = _overlay_heatmap_on_image(image=image, heatmap=combined_heatmap)

    return {
        "per_model_heatmaps": per_model_heatmaps,
        "combined_heatmap": combined_heatmap,
        "overlay_image": overlay_image,
    }
