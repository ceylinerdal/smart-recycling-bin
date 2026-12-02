"""Model factory: ImageNet-pretrained backbone with a new head for our classes."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def _replace_head(model: nn.Module, num_classes: int) -> None:
    """Swap the last Linear layer of `model.classifier` for one with `num_classes` outputs."""
    head = model.get_submodule("classifier")
    assert isinstance(head, nn.Sequential)
    last = head[-1]
    assert isinstance(last, nn.Linear)
    head[-1] = nn.Linear(last.in_features, num_classes)


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m: nn.Module = models.mobilenet_v3_small(weights=w)
    elif arch == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
    elif arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=w)
    else:
        raise ValueError(f"unknown arch {arch}")
    _replace_head(m, num_classes)
    if not pretrained:
        # MobileNetV3 uses BN momentum 0.01: fine for ImageNet stats, far too slow when
        # training from scratch on a few hundred images (eval mode predicts one class).
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.momentum = 0.1
    return m


def backbone_parameters(model: nn.Module):
    return model.get_submodule("features").parameters()


def head_parameters(model: nn.Module):
    return model.get_submodule("classifier").parameters()
