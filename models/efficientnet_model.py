"""EfficientNet-B3 binary classifier wrapper."""

import timm
import torch.nn as nn


class EfficientNetModel(nn.Module):
    """EfficientNet-B3 model with a single-logit binary classification head."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        # Backbone definition block: load pretrained timm backbone.
        self.backbone = timm.create_model("efficientnet_b3", pretrained=pretrained)
        # Head replacement block: replace classifier for single-logit output.
        self.backbone.reset_classifier(num_classes=1)

    def forward(self, x):
        # Forward block: return raw logits (no sigmoid here).
        return self.backbone(x)
