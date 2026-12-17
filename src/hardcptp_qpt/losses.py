"""Training losses (paper, Sec. II B).

Total loss for the hard-CPTP model::

    L = lambda_proc * L_proc + lambda_0 * L_0 + lambda_smooth * L_smooth

with ``lambda_proc = 1``, ``lambda_0 = 0.1`` (identity anchor ``S(t=0) = 1``)
and ``lambda_smooth = 0.01`` (finite-difference smoothness prior with
``delta t = 1e-2``, ``delta gamma = 1e-3``, ``delta Omega = 1e-2``).
TP and Hermiticity penalties are kept as diagnostics with weight 0 because the
architecture enforces them. The unconstrained baseline uses ``L_proc`` only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .linalg import batch_complex_fro_sq, partial_trace_out_choi
from .physics import GAMMA_RANGE, OMEGA_RANGE, T_RANGE


@dataclass
class LossWeights:
    process: float = 1.0
    tp: float = 0.0
    step: float = 0.0
    identity: float = 0.1
    smooth: float = 0.01
    hermiticity: float = 0.0


#: Loss weights used for every reported experiment.
PAPER_WEIGHTS = LossWeights()


def relative_frobenius_loss(S_pred: torch.Tensor, S_gt: torch.Tensor,
                            eps: float = 1e-6) -> torch.Tensor:
    """Mean of ``|(S_pred - S_gt)_ij| / (|S_gt_ij| + eps)`` (disabled in the paper)."""
    return (torch.abs(S_pred - S_gt) / (torch.abs(S_gt) + eps)).mean()


class PhysicsInformedLoss:
    def __init__(self, d: int = 4, weights: Optional[LossWeights] = None):
        self.d = d
        self.d2 = d * d
        self.weights = weights or PAPER_WEIGHTS

    def process_loss(self, S_pred, S_gt):
        return batch_complex_fro_sq(S_pred - S_gt).mean()

    def trace_preservation_loss(self, C_pred):
        eye = torch.eye(self.d, dtype=C_pred.dtype, device=C_pred.device).unsqueeze(0)
        return batch_complex_fro_sq(partial_trace_out_choi(C_pred, d=self.d) - eye).mean()

    def hermiticity_loss(self, C_pred):
        return batch_complex_fro_sq(C_pred - C_pred.conj().transpose(-1, -2)).mean()

    def identity_anchor_loss(self, model, x):
        x0 = x.clone()
        x0[:, 0] = 0.0
        S0 = model(x0)["S"]
        eye = torch.eye(self.d2, dtype=S0.dtype, device=S0.device).unsqueeze(0)
        return batch_complex_fro_sq(S0 - eye).mean()

    def smoothness_loss(self, model, x, dt: float = 1e-2, dgamma: float = 1e-3,
                        dOmega: float = 1e-2):
        S = model(x)["S"]
        xt = x.clone(); xt[:, 0] = torch.clamp(xt[:, 0] + dt, *T_RANGE)
        xg = x.clone(); xg[:, 1] = torch.clamp(xg[:, 1] + dgamma, *GAMMA_RANGE)
        xo = x.clone(); xo[:, 2] = torch.clamp(xo[:, 2] + dOmega, *OMEGA_RANGE)
        return (batch_complex_fro_sq(model(xt)["S"] - S).mean()
                + batch_complex_fro_sq(model(xg)["S"] - S).mean()
                + batch_complex_fro_sq(model(xo)["S"] - S).mean())

    def total_loss(self, model, x, S_gt) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        out = model(x)
        C_pred, S_pred = out["C"], out["S"]
        terms: Dict[str, torch.Tensor] = {
            "process": self.process_loss(S_pred, S_gt),
            "tp": self.trace_preservation_loss(C_pred),
            "identity": self.identity_anchor_loss(model, x),
            "smooth": self.smoothness_loss(model, x),
            "hermiticity": self.hermiticity_loss(C_pred),
        }
        w = self.weights
        total = (w.process * terms["process"] + w.tp * terms["tp"]
                 + w.identity * terms["identity"] + w.smooth * terms["smooth"]
                 + w.hermiticity * terms["hermiticity"])
        return total, terms


class ExtendedLoss:
    """Physics loss plus an optional relative-Frobenius term (weight 0 in the paper)."""

    def __init__(self, d: int = 4, rel_weight: float = 0.0, rel_eps: float = 1e-6,
                 weights: Optional[LossWeights] = None):
        self.physics = PhysicsInformedLoss(d=d, weights=weights)
        self.rel_w = rel_weight
        self.rel_eps = rel_eps

    def __call__(self, model, xb, sb):
        total, terms = self.physics.total_loss(model, xb, sb)
        if self.rel_w > 0:
            rel = relative_frobenius_loss(model(xb)["S"], sb, eps=self.rel_eps)
            total = total + self.rel_w * rel
            terms["rel"] = rel
        else:
            terms["rel"] = torch.zeros((), dtype=sb.real.dtype, device=sb.device)
        return total, terms
