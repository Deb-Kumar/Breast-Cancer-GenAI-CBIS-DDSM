"""Configurable model factory registry."""

from __future__ import annotations

import torch.nn as nn

from src.models.classifiers import (
    DenseNet121BinaryClassifier,
    EfficientNetB0BinaryClassifier,
    ResNet50BinaryClassifier,
)

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "densenet121": DenseNet121BinaryClassifier,
    "resnet50": ResNet50BinaryClassifier,
    "efficientnet_b0": EfficientNetB0BinaryClassifier,
}


def build_classifier(
    architecture: str = "densenet121",
    pretrained: bool = True,
    dropout_rate: float = 0.2,
) -> nn.Module:
    """Instantiate a configured binary classification backbone."""
    key = architecture.strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. Available: {sorted(MODEL_REGISTRY)}"
        )
    cls = MODEL_REGISTRY[key]
    return cls(pretrained=pretrained, dropout_rate=dropout_rate)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
