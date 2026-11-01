"""Fail-fast loss for the fixed three-class RGB distance target."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SafeCrossEntropyDiceLoss(nn.Module):
    """Cross-entropy plus foreground Dice without silent invalid-batch handling."""

    def __init__(
        self,
        *,
        ignore_index: int = 255,
        cross_entropy_weight: float = 1.0,
        dice_weight: float = 1.0,
        class_weights: torch.Tensor | None = None,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        weights = (cross_entropy_weight, dice_weight, smooth)
        if not all(math.isfinite(float(value)) for value in weights):
            raise ValueError("loss weights and smooth must be finite")
        if cross_entropy_weight < 0 or dice_weight < 0 or cross_entropy_weight + dice_weight <= 0:
            raise ValueError("at least one non-negative loss weight must be positive")
        if smooth <= 0:
            raise ValueError("smooth must be positive")
        self.ignore_index = ignore_index
        self.cross_entropy_weight = float(cross_entropy_weight)
        self.dice_weight = float(dice_weight)
        self.smooth = float(smooth)
        if class_weights is None:
            self.register_buffer("class_weights", None)
        else:
            if (
                class_weights.ndim != 1
                or class_weights.numel() != 3
                or not torch.isfinite(class_weights).all()
                or (class_weights <= 0).any()
            ):
                raise ValueError("class_weights must be a finite positive length-three tensor")
            self.register_buffer("class_weights", class_weights.to(dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or target.ndim != 3:
            raise ValueError("expected logits [N,C,H,W] and target [N,H,W]")
        if logits.shape[0] != target.shape[0] or logits.shape[2:] != target.shape[1:]:
            raise ValueError("logit and target shapes are incompatible")
        if logits.shape[1] != 3:
            raise ValueError("the frozen segmentation contract requires exactly three classes")
        if target.dtype == torch.bool or target.is_floating_point() or target.is_complex():
            raise ValueError("target must use an integer class-index dtype")
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite logits")
        allowed = (target == 0) | (target == 1) | (target == 2) | (target == self.ignore_index)
        if not allowed.all():
            values = torch.unique(target[~allowed]).detach().cpu().tolist()
            raise ValueError(f"unexpected target values: {values}")
        valid = target != self.ignore_index
        if not valid.any():
            raise ValueError("all target pixels are ignored; refusing a silent zero loss")
        safe_target = target.masked_fill(~valid, 0).to(dtype=torch.long)
        log_probabilities = F.log_softmax(logits, dim=1)
        per_pixel_nll = -log_probabilities.gather(1, safe_target.unsqueeze(1)).squeeze(1)
        if self.class_weights is None:
            per_pixel_weights = valid.to(dtype=logits.dtype)
        else:
            per_pixel_weights = self.class_weights[safe_target] * valid
        denominator = per_pixel_weights.sum()
        if not torch.isfinite(denominator) or denominator <= 0:
            raise FloatingPointError("invalid weighted valid-pixel denominator")
        cross_entropy = (per_pixel_nll * per_pixel_weights).sum() / denominator

        probabilities = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(safe_target, num_classes=3).permute(0, 3, 1, 2)
        one_hot = one_hot.to(dtype=probabilities.dtype)
        valid_expanded = valid.unsqueeze(1)
        probabilities = probabilities * valid_expanded
        one_hot = one_hot * valid_expanded
        intersection = (probabilities[:, 1:] * one_hot[:, 1:]).sum(dim=(0, 2, 3))
        dice_denominator = probabilities[:, 1:].sum(dim=(0, 2, 3))
        dice_denominator = dice_denominator + one_hot[:, 1:].sum(dim=(0, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (dice_denominator + self.smooth)
        dice_loss = 1.0 - dice.mean()
        loss = self.cross_entropy_weight * cross_entropy + self.dice_weight * dice_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite segmentation loss")
        return loss

