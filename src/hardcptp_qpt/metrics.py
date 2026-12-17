"""Reconstruction-accuracy and physicality metrics (paper, Sec. III)."""

from __future__ import annotations

import torch

from .linalg import batch_complex_fro_sq, hermitize, liouville_to_choi, partial_trace_out_choi

#: CP tolerance: a channel is CP-violating if min eig(C) < -CP_TOL.
CP_TOL = 1e-6
#: TP tolerance: TP-violating if ||Tr_out(C) - 1||_F > TP_TOL.
TP_TOL = 1e-2


def frobenius_error_mean(S_pred: torch.Tensor, S_gt: torch.Tensor) -> float:
    """Mean ``||S_pred - S_gt||_F`` over a batch (Eq. for epsilon_F)."""
    return float(torch.sqrt(batch_complex_fro_sq(S_pred - S_gt)).mean())


def process_fidelity_mean(S_pred: torch.Tensor, S_gt: torch.Tensor) -> float:
    """Mean normalised Hilbert-Schmidt overlap ``F`` over a batch.

    ``F = [Re Tr(S_pred^dag S_gt)]^2 / (Tr(S_pred^dag S_pred) Tr(S_gt^dag S_gt))``.
    """
    def hprod(A, B):
        return torch.real(torch.einsum("bij,bij->b", A.conj(), B))
    num = torch.abs(hprod(S_pred, S_gt)) ** 2
    den = hprod(S_pred, S_pred) * hprod(S_gt, S_gt) + 1e-30
    return float((num / den).mean())


def physicality_stats(S_pred: torch.Tensor, d: int = 4, cp_tol: float = CP_TOL,
                      tp_tol: float = TP_TOL) -> dict:
    """CP / TP / CPTP violation rates of a batch of predicted superoperators.

    The paper evaluates these in double precision; pass complex128 ``S_pred``
    (see :func:`hardcptp_qpt.models.to_double`).
    """
    C = hermitize(liouville_to_choi(S_pred, d=d))
    evals = torch.linalg.eigvalsh(C)
    min_ev = evals.min(dim=-1).values
    eye = torch.eye(d, dtype=C.dtype, device=C.device)
    tp_res = torch.linalg.norm(
        (partial_trace_out_choi(C, d=d) - eye).reshape(S_pred.shape[0], -1), dim=-1)

    cp_bad = min_ev < -cp_tol
    tp_bad = tp_res > tp_tol
    cptp_bad = cp_bad | tp_bad
    return {
        "cp_violation_fraction": float(cp_bad.float().mean()),
        "tp_violation_fraction": float(tp_bad.float().mean()),
        "cptp_violation_fraction": float(cptp_bad.float().mean()),
        "mean_neg_eigenvalue_mag": float(torch.clamp(min_ev, max=0).abs().mean()),
        "mean_tp_residual": float(tp_res.mean()),
        "min_eigenvalue": float(min_ev.min()),
        "evals": evals.detach().cpu().numpy(),
    }
