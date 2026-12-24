"""FasterViT-2-224 binary classifier wrapper."""

import timm
import torch.nn as nn


class FasterViTModel(nn.Module):
    """FasterViT-2-224 model with a single-logit binary classification head."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        # Backbone definition block: try canonical and compatibility timm model names.
        self.backbone_name = None
        backbone_candidates = ("faster_vit_2_224", "fastervit_2_224", "fastvit_sa24")
        for candidate in backbone_candidates:
            try:
                self.backbone = timm.create_model(candidate, pretrained=pretrained)
                self.backbone_name = candidate
                break
            except RuntimeError:
                continue
        if self.backbone_name is None:
            raise RuntimeError(
                "Unable to create FasterViT backbone. Tried: "
                + ", ".join(backbone_candidates)
            )
        # Head replacement block: replace classifier for single-logit output.
        self.backbone.reset_classifier(num_classes=1)

    def forward(self, x):
        # Forward block: return raw logits (no sigmoid here).
        return self.backbone(x)
