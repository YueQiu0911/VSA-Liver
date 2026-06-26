"""Inference / evaluation entry point for VSA-Liver.

Vessel stage  -> reports Dice / VOE / ASSD / HD95 (Tab. 1, MSD & LiVS).
Couinaud stage -> reports Dice / ACC / ASD (Tab. 2, MSD8).

NOTE
----
Reference skeleton. CLI and metric-reporting structure are final; the
sliding-window / point inference and metric aggregation are pseudocode.

Example
-------
    python scripts/inference.py --stage vessel \
        --config configs/vessel_msd.yaml --checkpoint checkpoints/vesselnet.pth
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from vsaliver.models import VesselNet, CouinaudNet
from vsaliver.data import VesselDataset, CouinaudDataset
from vsaliver.utils import metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate VSA-Liver.")
    p.add_argument("--stage", choices=["vessel", "couinaud"], required=True)
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--vessel-ckpt", type=str, default="checkpoints/vesselnet.pth")
    p.add_argument("--data-root", type=str, default="data/")
    p.add_argument("--dataset", type=str, default="MSD")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


@torch.no_grad()
def eval_vessel(args, device) -> dict:
    model = VesselNet().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    loader = DataLoader(
        VesselDataset(args.data_root, args.dataset, split="test"),
        batch_size=1, shuffle=False,
    )
    # Pseudocode: sliding-window predict, threshold, accumulate Dice/VOE/ASSD/HD95.
    report = {"Dice": None, "VOE": None, "ASSD": None, "HD95": None}
    raise NotImplementedError("eval_vessel: released with full code.")


@torch.no_grad()
def eval_couinaud(args, device) -> dict:
    vessel_net = VesselNet().to(device)
    vessel_net.load_state_dict(torch.load(args.vessel_ckpt, map_location=device))
    vessel_net.eval()

    model = CouinaudNet(vessel_feat_dim=32, num_classes=8).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    loader = DataLoader(
        CouinaudDataset(args.data_root, split="test"), batch_size=1, shuffle=False
    )
    # Pseudocode: per-point predict -> voxelize -> Dice/ACC/ASD.
    report = {"Dice": None, "ACC": None, "ASD": None}
    raise NotImplementedError("eval_couinaud: released with full code.")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    report = eval_vessel(args, device) if args.stage == "vessel" \
        else eval_couinaud(args, device)
    print(report)


if __name__ == "__main__":
    main()
