"""Binary mammography classifier wrappers with Grad-CAM target layer exposure."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseNet121BinaryClassifier(nn.Module):
    """DenseNet-121 adapted for binary mammography classification with safe Grad-CAM hook."""

    def __init__(self, pretrained: bool = True, dropout_rate: float = 0.2) -> None:
        super().__init__()
        from torchvision.models import DenseNet121_Weights, densenet121

        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = densenet121(weights=weights)
        in_features = backbone.classifier.in_features
        self.features = backbone.features
        # Out-of-place ReLU avoids PyTorch autograd backward-hook conflicts during Grad-CAM
        self.feature_activation = nn.ReLU(inplace=False)
        self.classifier = (
            nn.Sequential(
                nn.Dropout(p=float(dropout_rate)),
                nn.Linear(in_features, 1),
            )
            if dropout_rate > 0
            else nn.Linear(in_features, 1)
        )

    @property
    def target_cam_layer(self) -> nn.Module:
        """Final spatial activation layer preceding global average pooling."""
        return self.feature_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        activated = self.feature_activation(feats)
        pooled = F.adaptive_avg_pool2d(activated, (1, 1))
        flat = torch.flatten(pooled, 1)
        return self.classifier(flat)


class ResNet50BinaryClassifier(nn.Module):
    """ResNet-50 alternative backbone for future architecture comparison."""

    def __init__(self, pretrained: bool = True, dropout_rate: float = 0.2) -> None:
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = (
            nn.Sequential(
                nn.Dropout(p=float(dropout_rate)),
                nn.Linear(in_features, 1),
            )
            if dropout_rate > 0
            else nn.Linear(in_features, 1)
        )
        self.backbone = backbone

    @property
    def target_cam_layer(self) -> nn.Module:
        """Final convolutional residual block."""
        return self.backbone.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class EfficientNetB0BinaryClassifier(nn.Module):
    """EfficientNet-B0 alternative backbone for future architecture comparison."""

    def __init__(self, pretrained: bool = True, dropout_rate: float = 0.2) -> None:
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=float(dropout_rate), inplace=False),
            nn.Linear(in_features, 1),
        )
        self.backbone = backbone

    @property
    def target_cam_layer(self) -> nn.Module:
        """Final convolutional feature block."""
        return self.backbone.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
