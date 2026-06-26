# VSA-Liver

**[MICCAI 2026] Toward Synergistic Learning for Liver Vessel and Couinaud Segmentations**

A vascular skeleton-aware learning framework that **synergistically** segments
hepatic vessels and Couinaud segments: explicitly predicted vasculature is
harnessed as a geometric prior to govern the (otherwise ill-posed) Couinaud
delineation, removing the reliance on prerequisite ground-truth vessel masks.

> **Status — code release in progress.**
> This repository currently provides a **reference code skeleton** released for
> the camera-ready stage. Module interfaces, tensor shapes, and the
> two-stage train/inference flow are final and faithful to the paper, while the
> core algorithmic internals are given as **pseudocode** and marked with
> `NotImplementedError` at the placeholder sites. The **full implementation will
> be released once the paper is officially online.** Watch / star the repo for
> the update.

## Method overview

| Component | What it does | Code |
| --- | --- | --- |
| **TriDConv** — Tri-directional Convolution | Multi-branch anisotropic conv (isotropic anchor + x/y/z uniaxial filters) capturing elongated vascular morphology along orthogonal axes (Eq. 1). | [`vsaliver/models/tridconv.py`](vsaliver/models/tridconv.py) |
| **VAST** — Vascular Attention & Spatial-Topology | VESPA factorizes features into three orthogonal profiles with sequential channel→spatial attention; **TopoLoss** enforces connectivity/centerline topology (Eqs. 2–3). | [`vsaliver/models/vast.py`](vsaliver/models/vast.py), [`vsaliver/losses/topo_loss.py`](vsaliver/losses/topo_loss.py) |
| **SAS** — Skeleton-Aware Sampling | Uses vascular skeleton features as priors to score (Eq. 4) and differentiably sample (Gumbel-Softmax, Eq. 5) topologically critical points guiding 3D Couinaud segmentation. | [`vsaliver/models/sas.py`](vsaliver/models/sas.py) |

See the paper for the formal definitions (Eqs. 1–5).

## Repository layout

```
vsaliver/
  models/
    tridconv.py     # Tri-directional Convolution               (Sec. 2.1)
    vast.py         # VESPA attention (VAST forward module)      (Sec. 2.2)
    sas.py          # Skeleton-Aware Sampling                    (Sec. 2.3)
    networks.py     # VesselNet (TriDConv+VAST) + CouinaudNet (SAS)
  losses/
    topo_loss.py    # L = L_reg + lb*L_Bound + lt*L_Topo         (Eqs. 2-3)
  data/
    dataset.py      # MSD / LiVS (vessel) + MSD8 (Couinaud)
  utils/
    metrics.py      # Dice / VOE / ASSD / HD95 / ACC / ASD
configs/
  vessel_msd.yaml       # Stage 1
  couinaud_msd8.yaml    # Stage 2
scripts/
  train.py          # two-stage training (vessel -> freeze -> Couinaud/SAS)
  inference.py      # evaluation -> Tab. 1 / Tab. 2 metrics
```

## Installation

```bash
pip install -r requirements.txt
```

## Data

- **Vessel segmentation:** MSD and LiVS.
- **Couinaud segmentation:** MSD8 (the subset with 8-segment annotations).

All datasets are split 8:2 (train/test). Place preprocessed volumes under
`data/` (see [`vsaliver/data/dataset.py`](vsaliver/data/dataset.py) for the
expected layout).

## Usage

> The commands below show the intended interface. They run end-to-end **once the
> full code is released**; in the current skeleton the placeholder sites raise
> `NotImplementedError`.

The framework is trained in **two stages** — vessel first, then the TriDConv +
VAST modules are *frozen* and their skeleton features drive SAS for Couinaud:

```bash
# Stage 1: vessel segmentation (TriDConv + VAST + TopoLoss)
python scripts/train.py --stage vessel --config configs/vessel_msd.yaml

# Stage 2: Couinaud segmentation (frozen vessel features -> SAS)
python scripts/train.py --stage couinaud --config configs/couinaud_msd8.yaml \
    --vessel-ckpt checkpoints/vesselnet.pth
```

Evaluate:

```bash
python scripts/inference.py --stage vessel \
    --config configs/vessel_msd.yaml --checkpoint checkpoints/vesselnet.pth
```

## Results

State-of-the-art on both tasks (paper Tabs. 1–2), e.g. vessel Dice **74.97**
(MSD) / **83.48** (LiVS); Couinaud Dice **92.43** with ASG-PVN + SAS on MSD8.

## Paper

**Toward Synergistic Learning for Liver Vessel and Couinaud Segmentations**

*(Full citation will be added once the paper is officially online.)*

## License

Released under the [MIT License](LICENSE).
