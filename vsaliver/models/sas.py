"""Skeleton-Aware Sampling (SAS) for Couinaud segmentation.

Bridges vessel and Couinaud tasks by turning the optimized vascular skeleton
features into geometric priors that drive point sampling (Sec. 2.3).

For each candidate 3-D point i with coordinate p_i, raw intensity i_i, and the
vascular skeleton feature f_i^vessel from the frozen VAST cascade, SAS:

  1. builds a skeletal-aware proxy descriptor h_i via non-linear projection and
     aggregates surrounding geometric/contextual cues;
  2. scores spatial significance (Eq. 4):

         s_i = (W_w h_i) . log( 1 + Softplus(W_r h_i) )

  3. selects topological points differentiably with Gumbel-Softmax (Eq. 5):

         pi_i = softmax_i( (s_i + g_i) / tau ),   g_i ~ Gumbel(0, 1)

     concentrating sampling density on vascular forks / flow frontiers, which
     then guide the Couinaud point-segmentation head.

NOTE
----
Reference skeleton for the camera-ready stage. The sampling pipeline, scoring
(Eq. 4) and Gumbel-Softmax selection (Eq. 5) structure are final; the descriptor
aggregation and point-head internals are pseudocode and raise
``NotImplementedError``. Full code to follow when the paper is online.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def gumbel_softmax_sample(scores: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Eq. (5): pi_i = softmax( (s_i + g_i) / tau ),  g_i ~ Gumbel(0,1).

    Returns a (differentiable) selection distribution over candidate points.
    """
    g = -torch.log(-torch.log(torch.rand_like(scores).clamp_min(1e-20)).clamp_min(1e-20))
    return F.softmax((scores + g) / tau, dim=-1)


class SkeletalProxy(nn.Module):
    """Builds the skeletal-aware proxy descriptor h_i and aggregates context.

    Input per point: [coords (3), intensity (1), vessel skeleton feat (C_v)].
    """

    def __init__(self, vessel_feat_dim: int, hidden_dim: int = 128):
        super().__init__()
        in_dim = 3 + 1 + vessel_feat_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        coords: torch.Tensor,      # (N, 3)
        intensity: torch.Tensor,   # (N, 1)
        vessel_feat: torch.Tensor, # (N, C_v)
    ) -> torch.Tensor:
        """Return h in (N, hidden_dim).

        Pseudocode
        ----------
            raw = concat([coords, intensity, vessel_feat], dim=-1)
            h   = proj(raw)
            h   = aggregate_neighborhood(h, coords)   # geometric + global context
            return h
        """
        # --- PSEUDOCODE: proxy projection + context aggregation ---
        raise NotImplementedError("SkeletalProxy.forward: released with full code.")


class SkeletonAwareSampling(nn.Module):
    """SAS module: score points (Eq. 4), select via Gumbel-Softmax (Eq. 5),
    and route the sampled topological points to the Couinaud point head.

    Parameters
    ----------
    vessel_feat_dim : int   channels of the frozen vascular skeleton feature.
    num_samples : int       number of topological points to retain.
    tau : float             Gumbel-Softmax temperature.
    """

    def __init__(self, vessel_feat_dim: int, num_samples: int = 2048, tau: float = 1.0):
        super().__init__()
        self.num_samples = num_samples
        self.tau = tau

        self.proxy = SkeletalProxy(vessel_feat_dim)
        hidden = 128
        # Learnable projections W_w and W_r in Eq. (4).
        self.W_w = nn.Linear(hidden, 1, bias=False)
        self.W_r = nn.Linear(hidden, 1, bias=False)

    def score(self, h: torch.Tensor) -> torch.Tensor:
        """Eq. (4): s_i = (W_w h_i) . log(1 + Softplus(W_r h_i))."""
        return (self.W_w(h) * torch.log1p(F.softplus(self.W_r(h)))).squeeze(-1)

    def forward(
        self,
        coords: torch.Tensor,       # (N, 3)
        intensity: torch.Tensor,    # (N, 1)
        vessel_feat: torch.Tensor,  # (N, C_v) skeleton features (frozen VAST)
    ) -> Dict[str, torch.Tensor]:
        """Return the sampled points and their selection distribution.

        Pseudocode
        ----------
            h      = proxy(coords, intensity, vessel_feat)   # (N, hidden)
            s      = score(h)                                # (N,)  Eq. 4
            pi     = gumbel_softmax_sample(s, tau)           # (N,)  Eq. 5
            idx    = topk(pi, num_samples)                   # selected points
            return {"indices": idx, "weights": pi[idx], "feat": h[idx]}
        """
        # --- PSEUDOCODE: score -> Gumbel-Softmax -> top-k selection ---
        raise NotImplementedError(
            "SkeletonAwareSampling.forward: released with full code."
        )
