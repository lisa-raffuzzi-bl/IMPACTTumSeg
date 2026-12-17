"""Small IMPACTSeg-specific criteria retained for scientific equivalence."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from konfai.metric.measure import Criterion


def _foreground_dice(probabilities: torch.Tensor, target: torch.Tensor, smooth: float) -> tuple[torch.Tensor, torch.Tensor]:
    target = functional.interpolate(target.float(), probabilities.shape[2:], mode="nearest").long().squeeze(1)
    one_hot = functional.one_hot(target, num_classes=probabilities.shape[1]).movedim(-1, 1).float()
    probabilities, one_hot = probabilities[:, 1:], one_hot[:, 1:]
    reduce_dims = tuple(range(2, probabilities.ndim))
    intersection = (probabilities * one_hot).sum(dim=reduce_dims)
    denominator = probabilities.sum(dim=reduce_dims) + one_hot.sum(dim=reduce_dims)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return dice, one_hot.sum(dim=reduce_dims) > 0


class SegCrossEntropy(Criterion):
    """Historical weighted CE: background weight and smoothing are IMPACTSeg choices."""

    def __init__(
        self,
        background_weight: float = 0.2,
        label_smoothing: float = 0.02,
        tumor_class: int = 132,
        tumor_weight: float | None = None,
    ) -> None:
        super().__init__()
        self.background_weight = float(background_weight)
        self.label_smoothing = float(label_smoothing)
        self.tumor_class = int(tumor_class)
        self.tumor_weight = None if tumor_weight is None else float(tumor_weight)
        if self.tumor_weight is not None and self.tumor_weight <= 0.0:
            raise ValueError("tumor_weight must be positive when configured")

    def forward(self, output: torch.Tensor, *targets: torch.Tensor) -> torch.Tensor:
        target = functional.interpolate(targets[0].float(), output.shape[2:], mode="nearest").long().squeeze(1)
        weights = torch.ones(output.shape[1], device=output.device, dtype=output.dtype)
        weights[0] = self.background_weight
        if self.tumor_weight is not None:
            if self.tumor_class >= output.shape[1]:
                raise ValueError("tumor_class is not present in output channels")
            weights[self.tumor_class] = self.tumor_weight
        return functional.cross_entropy(output, target, weight=weights, label_smoothing=self.label_smoothing)


class DiceNoBackground(Criterion):
    """Historical foreground Dice on probabilities, optionally ignoring absent target labels."""

    maximize = True

    def __init__(
        self,
        smooth: float = 1e-6,
        only_present: bool = True,
        as_loss: bool = True,
        coefficient: float = 1.0,
        tumor_class: int = 132,
        tumor_weight: float | None = None,
    ) -> None:
        super().__init__()
        self.smooth = float(smooth)
        self.only_present = bool(only_present)
        self.as_loss = bool(as_loss)
        self.coefficient = float(coefficient)
        self.tumor_class = int(tumor_class)
        self.tumor_weight = None if tumor_weight is None else float(tumor_weight)
        if self.tumor_weight is not None and self.tumor_weight <= 0.0:
            raise ValueError("tumor_weight must be positive when configured")

    def forward(self, output: torch.Tensor, *targets: torch.Tensor) -> torch.Tensor:
        dice, present = _foreground_dice(output, targets[0], self.smooth)
        if self.only_present and not present.any():
            if self.tumor_weight is not None:
                return output.new_zeros(())
            score = output.new_zeros(())
        elif self.tumor_weight is None:
            score = dice[present].mean() if self.only_present else dice.mean()
        else:
            if self.tumor_class >= output.shape[1]:
                raise ValueError("tumor_class is not present in output channels")
            weights = torch.ones_like(dice)
            weights[:, self.tumor_class - 1] = self.tumor_weight
            eligible = present if self.only_present else torch.ones_like(present)
            selected = torch.where(eligible, weights, torch.zeros_like(weights))
            total = selected.sum()
            score = (dice * selected).sum() / total if total > 0 else output.new_zeros(())
        return self.coefficient * (1.0 - score) if self.as_loss else score


class DiceNoBackgroundAbsentAware(DiceNoBackground):
    """Foreground Dice term that penalises probability mass on absent labels."""

    def __init__(
        self,
        smooth: float = 1e-6,
        coefficient: float = 0.1,
        tumor_class: int = 132,
        tumor_weight: float | None = None,
    ) -> None:
        super().__init__(
            smooth=smooth,
            only_present=False,
            as_loss=True,
            coefficient=coefficient,
            tumor_class=tumor_class,
            tumor_weight=tumor_weight,
        )


class DiceNoBackgroundMetric(DiceNoBackground):
    """Logged foreground Dice, retaining the old metric's present-label policy."""

    def __init__(
        self,
        smooth: float = 1e-6,
        only_present: bool = True,
        tumor_class: int = 132,
        tumor_weight: float | None = None,
    ) -> None:
        super().__init__(
            smooth=smooth,
            only_present=only_present,
            as_loss=False,
            tumor_class=tumor_class,
            tumor_weight=tumor_weight,
        )
