"""
Partial Backbone Fine-Tuning Utilities
======================================
Unfreezes only the final semantic/spatial block of ResNet50, CLIP, or DINOv2
so models can adapt to compressed video artifacts with a tiny learning rate
(1e-5) without catastrophic forgetting.
"""

from __future__ import annotations

import torch.nn as nn


def unfreeze_backbone_tail(extractor: nn.Module, backbone: str) -> list[nn.Parameter]:
    """
    Unfreeze the final block of a feature extractor and return its trainable parameters.

    Args:
        extractor: Backbone wrapper (ResNetFeatureExtractor, CLIPFeatureExtractor, DINOv2FeatureExtractor).
        backbone: One of 'resnet', 'clip', 'dinov2'.

    Returns:
        List of newly unfrozen nn.Parameter objects for differential-LR optimization.
    """
    trainable: list[nn.Parameter] = []
    key = backbone.lower()

    if key == "resnet" and hasattr(extractor, "backbone"):
        # ResNetFeatureExtractor.backbone[-2] is layer4
        target = extractor.backbone[-2]
    elif key == "clip" and hasattr(extractor, "visual"):
        # OpenCLIP ViT: last residual attention block
        resblocks = getattr(getattr(extractor.visual, "transformer", None), "resblocks", None)
        target = resblocks[-1] if resblocks is not None else extractor.visual
    elif key == "dinov2" and hasattr(extractor, "model"):
        layers = getattr(getattr(extractor.model, "encoder", None), "layer", None)
        target = layers[-1] if layers is not None else extractor.model
    else:
        raise ValueError(f"Unsupported backbone for tail unfreezing: {backbone}")

    for param in target.parameters():
        param.requires_grad = True
        trainable.append(param)

    return trainable
