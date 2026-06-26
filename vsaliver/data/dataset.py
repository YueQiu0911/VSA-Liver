"""Datasets for VSA-Liver.

Per paper Sec. 3.1:
  * Vessel segmentation : MSD [22] and LiVS [6].
  * Couinaud segmentation: MSD8 [22] (the subset with 8-segment annotations).
All datasets are split 8:2 (train/test).

Two dataset views:
  * ``VesselDataset``  -> {"image": (1,D,H,W), "vessel": (D,H,W)} for Stage 1.
  * ``CouinaudDataset`` -> point cloud (coords, intensity) + per-point Couinaud
    labels + the precomputed/predicted vessel skeleton for Stage 2 / SAS.

NOTE
----
Reference skeleton: the sample schemas are final; the CT/point-cloud readers and
preprocessing are pseudocode placeholders.
"""

from __future__ import annotations

from typing import Dict, List

import torch
from torch.utils.data import Dataset


class VesselDataset(Dataset):
    """Voxel dataset for vessel segmentation (Stage 1: MSD / LiVS)."""

    def __init__(self, root: str, dataset: str = "MSD", split: str = "train",
                 patch_size=(96, 96, 96)):
        super().__init__()
        self.root = root
        self.dataset = dataset
        self.split = split
        self.patch_size = patch_size
        self.cases: List[str] = []  # populated by build_index() in full code

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Pseudocode: load CT + vessel mask, normalize HU, random crop."""
        raise NotImplementedError("VesselDataset.__getitem__: released with full code.")


class CouinaudDataset(Dataset):
    """Point-cloud dataset for Couinaud segmentation (Stage 2: MSD8).

    Returns the liver point cloud (coords + intensity), per-point 8-segment
    labels, and the vessel skeleton feature/mask used as the SAS geometric prior.
    """

    def __init__(self, root: str, split: str = "train", num_points: int = 8192):
        super().__init__()
        self.root = root
        self.split = split
        self.num_points = num_points
        self.cases: List[str] = []

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Pseudocode
        ----------
            coords, intensity = sample_liver_points(case, num_points)
            label  = per_point_couinaud_label(case, coords)   # in [0, 8)
            vessel = load_vessel_skeleton(case)               # SAS prior
            return {"coords": coords, "intensity": intensity,
                    "label": label, "vessel_skeleton": vessel}
        """
        raise NotImplementedError("CouinaudDataset.__getitem__: released with full code.")
