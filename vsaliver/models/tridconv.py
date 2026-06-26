"""Tri-directional Convolution (TriDConv).

Multi-branch anisotropic convolution that mirrors the elongated, directional
nature of hepatic vessels (Sec. 2.1, Eq. 1):

    F_TriDConv = Psi_merge( [ Phi_iso(X) ; Phi_x(X) ; Phi_y(X) ; Phi_z(X) ] )

  * Phi_iso  : isotropic anchor (3x3x3) preserving non-directional context
               (e.g. bifurcations);
  * Phi_x/y/z: uniaxial anisotropic filters restricted to the sagittal /
               coronal / axial directions, tracing vascular continuity without
               enlarging the global parameter space;
  * Psi_merge: cross-channel projection fusing the directional responses;
  * the fused map is modulated by an enhanced channel-spatial hybrid attention.

NOTE
----
Reference skeleton released for the camera-ready stage. Module interfaces,
tensor shapes and the multi-branch forward flow are final; the attention
modulation internals are pseudocode and raise ``NotImplementedError``. The full
implementation will be released once the paper is officially online.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _DirectionalBranch(nn.Module):
    """A single directional branch Phi_d.

    ``axis`` selects the branch:
        None -> isotropic 3x3x3 anchor (Phi_iso),
        0/1/2 -> uniaxial filter along D/H/W (sagittal/coronal/axial),
                 implemented as a (k,1,1)/(1,k,1)/(1,1,k) kernel.
    """

    def __init__(self, in_ch: int, out_ch: int, axis: int | None, k: int = 3):
        super().__init__()
        if axis is None:  # isotropic anchor
            kernel = (3, 3, 3)
            pad = (1, 1, 1)
        else:             # uniaxial anisotropic filter
            kernel = [1, 1, 1]
            pad = [0, 0, 0]
            kernel[axis] = k
            pad[axis] = k // 2
            kernel, pad = tuple(kernel), tuple(pad)
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=kernel, padding=pad)
        self.norm = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ChannelSpatialAttention(nn.Module):
    """Enhanced channel-spatial hybrid attention (CBAM-style) used to modulate
    the fused TriDConv feature map by directional relevance.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channels = channels
        self.reduction = reduction
        # Channel branch: MLP over global pooled descriptors.
        # Spatial branch: conv over channel-pooled maps.
        # Parameter holders declared here; routing implemented in full code.

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Return attention-modulated feature, shaped like ``feat``.

        Pseudocode
        ----------
            ca = sigmoid(MLP(avgpool(feat)) + MLP(maxpool(feat)))   # (B,C,1,1,1)
            feat = feat * ca
            sa = sigmoid(conv([mean(feat,dim=1), max(feat,dim=1)]))  # (B,1,D,H,W)
            return feat * sa
        """
        # --- PSEUDOCODE: sequential channel then spatial attention ---
        raise NotImplementedError(
            "ChannelSpatialAttention.forward: released with full code."
        )


class TriDConv(nn.Module):
    """Tri-directional Convolution module (Eq. 1).

    Parameters
    ----------
    in_channels, out_channels : int
    branch_channels : int
        Channels produced by each of the four branches before fusion.
    k : int
        Length of the uniaxial anisotropic kernels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        branch_channels: int | None = None,
        k: int = 5,
    ):
        super().__init__()
        bc = branch_channels or out_channels
        # Four parallel branches: isotropic anchor + three uniaxial filters.
        self.phi_iso = _DirectionalBranch(in_channels, bc, axis=None)
        self.phi_x = _DirectionalBranch(in_channels, bc, axis=0, k=k)  # sagittal
        self.phi_y = _DirectionalBranch(in_channels, bc, axis=1, k=k)  # coronal
        self.phi_z = _DirectionalBranch(in_channels, bc, axis=2, k=k)  # axial

        # Psi_merge: cross-channel projection fusing the 4*bc concatenated maps.
        self.merge = nn.Conv3d(4 * bc, out_channels, kernel_size=1)
        # Region-adaptive modulation of the fused responses.
        self.attn = ChannelSpatialAttention(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Eq. (1): concat the four branches, project, then attention-modulate."""
        branches = torch.cat(
            [self.phi_iso(x), self.phi_x(x), self.phi_y(x), self.phi_z(x)],
            dim=1,  # channel-wise concatenation [.;.;.;.]
        )
        fused = self.merge(branches)          # Psi_merge
        return self.attn(fused)               # region-adaptive modulation
