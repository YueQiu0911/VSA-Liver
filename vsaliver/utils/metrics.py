"""Evaluation metrics (paper Tabs. 1-2).

  * Vessel  : Dice, VOE, ASSD, HD95
  * Couinaud: Dice, ACC, ASD

Surface metrics (ASD/ASSD/HD95) are in millimetres using the voxel spacing.
"""

from __future__ import annotations

import torch


def dice(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Dice overlap: 2|P∩G| / (|P|+|G|)."""
    raise NotImplementedError("dice: released with full code.")


def voe(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Volumetric Overlap Error = 1 - |P∩G|/|P∪G|."""
    raise NotImplementedError("voe: released with full code.")


def accuracy(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Voxel classification accuracy (Couinaud)."""
    raise NotImplementedError("accuracy: released with full code.")


def asd(pred: torch.Tensor, gt: torch.Tensor, spacing) -> float:
    """Average Surface Distance (mm)."""
    raise NotImplementedError("asd: released with full code.")


def assd(pred: torch.Tensor, gt: torch.Tensor, spacing) -> float:
    """Average Symmetric Surface Distance (mm)."""
    raise NotImplementedError("assd: released with full code.")


def hd95(pred: torch.Tensor, gt: torch.Tensor, spacing) -> float:
    """95th-percentile Hausdorff Distance (mm)."""
    raise NotImplementedError("hd95: released with full code.")
