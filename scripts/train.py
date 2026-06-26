"""Two-stage training entry point for VSA-Liver.

Stage 1 -- Vessel segmentation (MSD / LiVS):
    Train ``VesselNet`` (TriDConv + VAST) with the TopoLoss objective
    (L_reg + lambda_b * L_Bound + lambda_t * L_Topo).
    Optimizer: Adam, lr 1e-3, 100 epochs, batch size 2 (paper Sec. 3.1).

Stage 2 -- Couinaud segmentation (MSD8):
    *Freeze* the pre-trained TriDConv + VAST modules to extract vascular
    skeleton features, inject them into the SAS module, and jointly train
    ``CouinaudNet`` on top of a baseline point/voxel backbone.

NOTE
----
Reference skeleton. The two-stage orchestration, optimizer/loss construction and
the freeze step are final; data plumbing and per-step bodies are pseudocode
placeholders.

Example
-------
    python scripts/train.py --stage vessel   --config configs/vessel_msd.yaml
    python scripts/train.py --stage couinaud --config configs/couinaud_msd8.yaml \
        --vessel-ckpt checkpoints/vesselnet.pth
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from vsaliver.models import VesselNet, CouinaudNet
from vsaliver.losses import TopoLoss
from vsaliver.data import VesselDataset, CouinaudDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train VSA-Liver (two-stage).")
    p.add_argument("--stage", choices=["vessel", "couinaud"], required=True)
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--data-root", type=str, default="data/")
    p.add_argument("--dataset", type=str, default="MSD")  # MSD | LiVS (vessel)
    p.add_argument("--vessel-ckpt", type=str, default="checkpoints/vesselnet.pth")
    # Vessel-stage hyper-parameters (paper Sec. 3.1).
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda-b", type=float, default=1.0)  # L_Bound weight
    p.add_argument("--lambda-t", type=float, default=1.0)  # L_Topo weight
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Stage 1: vessel segmentation
# --------------------------------------------------------------------------- #
def train_vessel(args, device) -> None:
    model = VesselNet().to(device)

    # L_reg is a standard BCE+Dice term; TopoLoss adds the boundary/topology terms.
    reg_loss = torch.nn.BCEWithLogitsLoss()  # + Dice in full code
    criterion = TopoLoss(reg_loss, lambda_b=args.lambda_b, lambda_t=args.lambda_t)

    train_set = VesselDataset(args.data_root, args.dataset, split="train")
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        model.train()
        for batch in loader:
            image = batch["image"].to(device)
            gt = batch["vessel"].to(device)
            pred = model(image)["vessel"]
            loss = criterion(pred, gt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"[vessel][epoch {epoch:03d}] done")
        # torch.save(model.state_dict(), args.vessel_ckpt)


# --------------------------------------------------------------------------- #
# Stage 2: Couinaud segmentation (frozen vessel features -> SAS)
# --------------------------------------------------------------------------- #
def freeze(module: torch.nn.Module) -> None:
    """Freeze a module: eval mode + no grad, so it only extracts features."""
    module.eval()
    for prm in module.parameters():
        prm.requires_grad_(False)


def train_couinaud(args, device) -> None:
    # Load and FREEZE the pre-trained vessel network (TriDConv + VAST).
    vessel_net = VesselNet().to(device)
    vessel_net.load_state_dict(torch.load(args.vessel_ckpt, map_location=device))
    freeze(vessel_net)  # frozen feature extractor for skeleton priors

    vessel_feat_dim = 32  # channels of the exposed skeleton feature map
    couinaud_net = CouinaudNet(vessel_feat_dim, num_classes=8).to(device)

    train_set = CouinaudDataset(args.data_root, split="train")
    loader = DataLoader(train_set, batch_size=1, shuffle=True)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(couinaud_net.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        couinaud_net.train()
        for batch in loader:
            coords = batch["coords"].to(device)
            intensity = batch["intensity"].to(device)
            label = batch["label"].to(device)
            # --- extract frozen vascular skeleton features as SAS priors ---
            with torch.no_grad():
                # vessel_skeleton = vessel_net(volume)["skeleton_feat"] sampled
                # at the point coords; pseudocode below.
                vessel_skeleton = batch["vessel_skeleton"].to(device)
            logits = couinaud_net(coords, intensity, vessel_skeleton)
            loss = criterion(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"[couinaud][epoch {epoch:03d}] done")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage == "vessel":
        train_vessel(args, device)
    else:
        train_couinaud(args, device)


if __name__ == "__main__":
    main()
