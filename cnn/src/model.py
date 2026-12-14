"""MarsLensNet model definition and loss helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from data import load_class_weights

ModeType = Literal["multiclass", "binary_crater"]

HEAD_UNITS = (256, 128, 128, 64, 32, 16)
HEAD_DROPOUTS = (0.3, 0.3, 0.25, 0.2, 0.2, 0.1)


class MarsLensNet(nn.Module):
    """MobileNetV2 backbone with 6-layer regularized classification head."""

    def __init__(
        self,
        mode: ModeType = "multiclass",
        num_classes: int = 8,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.out_dim = 1 if mode == "binary_crater" else num_classes

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        in_features = backbone.classifier[1].in_features

        # Expose features directly so Grad-CAM can hook model.features[-1]
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        layers: list[nn.Module] = []
        for units, p in zip(HEAD_UNITS, HEAD_DROPOUTS):
            layers.extend([
                nn.Linear(in_features, units),
                nn.BatchNorm1d(units),
                nn.ReLU(inplace=True),
                nn.Dropout(p=p),
            ])
            in_features = units
        layers.append(nn.Linear(in_features, self.out_dim))
        self.classifier = nn.Sequential(*layers)

        self._keep_backbone_bn_eval = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train(self, mode: bool = True) -> MarsLensNet:
        super().train(mode)
        if mode and self._keep_backbone_bn_eval:
            self.set_backbone_bn_eval()
        return self

    def set_backbone_bn_eval(self) -> None:
        """Keep all BatchNorm2d layers in self.features in eval() mode."""
        for module in self.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    def freeze_backbone(self) -> None:
        """Freeze all parameters in self.features."""
        for param in self.features.parameters():
            param.requires_grad = False
        self.set_backbone_bn_eval()

    def unfreeze_last_layers(self, n_layers: int = 30) -> int:
        """Unfreeze the last n_layers leaf modules in self.features (excluding BatchNorm2d).

        Returns the number of unfrozen leaf modules.
        """
        self.freeze_backbone()
        leaves = [m for m in self.features.modules() if len(list(m.children())) == 0]
        target_leaves = leaves[-n_layers:] if n_layers > 0 else []
        unfrozen = 0
        for mod in target_leaves:
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
                for param in mod.parameters():
                    param.requires_grad = False
                continue
            has_params = False
            for param in mod.parameters():
                param.requires_grad = True
                has_params = True
            if has_params:
                unfrozen += 1
        self.set_backbone_bn_eval()
        return unfrozen

    def count_parameters(self) -> tuple[int, int]:
        """Return (trainable_params, total_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total


def build_loss_fn(
    mode: ModeType,
    artifacts_dir: Path,
    device: torch.device,
) -> nn.Module:
    """Build CrossEntropyLoss or BCEWithLogitsLoss using balanced class weights."""
    class_weights, pos_weight, _ = load_class_weights(artifacts_dir, mode=mode)
    if mode == "binary_crater":
        assert pos_weight is not None
        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
        )
    assert class_weights is not None
    return nn.CrossEntropyLoss(weight=class_weights.to(device))
