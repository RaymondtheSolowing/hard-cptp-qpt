"""Linear-algebra helpers for Choi / Liouville representations of qubit channels.

Conventions
-----------
* ``d`` is the Hilbert-space dimension (``d = 4`` for two qubits).
* Liouville superoperators ``S`` act on column-stacked density matrices,
  ``vec(Phi(rho)) = S vec(rho)``.
* The Choi matrix ``C`` and Liouville matrix ``S`` are related by the index
  reshuffle ``S_{ik,jl} = C_{ij,kl}`` (see :func:`choi_to_liouville`).
"""

from __future__ import annotations

import torch


def complex_fro_sq(x: torch.Tensor) -> torch.Tensor:
    """Squared Frobenius norm of a complex tensor (summed over all entries)."""
    return torch.sum(torch.real(x.conj() * x))


def batch_complex_fro_sq(x: torch.Tensor) -> torch.Tensor:
    """Squared Frobenius norm of each element of a batch, shape ``(B,)``."""
    dims = tuple(range(1, x.ndim))
    return torch.sum(torch.real(x.conj() * x), dim=dims)


def hermitize(C: torch.Tensor) -> torch.Tensor:
    """Hermitian part ``(C + C^dagger) / 2``."""
    return 0.5 * (C + C.conj().transpose(-1, -2))


def choi_to_liouville(C: torch.Tensor, d: int = 4) -> torch.Tensor:
    """Reshuffle a (batch of) Choi matrices into Liouville superoperators."""
    single = C.ndim == 2
    if single:
        C = C.unsqueeze(0)
    B = C.shape[0]
    S = C.reshape(B, d, d, d, d).permute(0, 1, 3, 2, 4).reshape(B, d * d, d * d)
    return S[0] if single else S


def liouville_to_choi(S: torch.Tensor, d: int = 4) -> torch.Tensor:
    """Inverse of :func:`choi_to_liouville` (the reshuffle is an involution)."""
    single = S.ndim == 2
    if single:
        S = S.unsqueeze(0)
    B = S.shape[0]
    C = S.reshape(B, d, d, d, d).permute(0, 1, 3, 2, 4).reshape(B, d * d, d * d)
    return C[0] if single else C


def partial_trace_out_choi(C: torch.Tensor, d: int = 4) -> torch.Tensor:
    """``Tr_out(C)``; equals the identity ``1_d`` for a trace-preserving map."""
    single = C.ndim == 2
    if single:
        C = C.unsqueeze(0)
    B = C.shape[0]
    C4 = C.reshape(B, d, d, d, d)
    out = torch.zeros(B, d, d, dtype=C.dtype, device=C.device)
    for i in range(d):
        out = out + C4[:, i, :, i, :]
    return out[0] if single else out


def project_psd(C: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """Project onto the positive-semidefinite cone by clipping eigenvalues."""
    evals, evecs = torch.linalg.eigh(hermitize(C))
    evals = torch.clamp(evals, min=eps)
    return (evecs * evals.unsqueeze(-2)) @ evecs.conj().transpose(-1, -2)


def project_tp_affine(
    C: torch.Tensor, d: int = 4, num_steps: int = 20, lr: float = 0.5
) -> torch.Tensor:
    """Iterative trace-preservation correction alternated with PSD projection.

    Each step subtracts ``lr * (Tr_out(C) - 1_d) (x) 1_d / d`` and re-projects
    onto the PSD cone. After a finite number of steps the result is CP but only
    approximately TP (this is the "post-hoc correction" baseline of the paper).
    """
    single = C.ndim == 2
    if single:
        C = C.unsqueeze(0)
    B = C.shape[0]
    eye = torch.eye(d, dtype=C.dtype, device=C.device).unsqueeze(0).expand(B, -1, -1)
    Ccorr = C.clone()
    for _ in range(num_steps):
        delta = partial_trace_out_choi(Ccorr, d=d) - eye
        lift = torch.zeros(B, d, d, d, d, dtype=C.dtype, device=C.device)
        for i in range(d):
            lift[:, i, :, i, :] = delta / d
        lift = lift.reshape(B, d * d, d * d)
        Ccorr = hermitize(Ccorr - lr * lift)
        Ccorr = project_psd(Ccorr)
    return Ccorr[0] if single else Ccorr


def cptp_projection_inference(C: torch.Tensor, d: int = 4) -> torch.Tensor:
    """Post-hoc CPTP correction of a Choi matrix (PSD projection + TP iterations)."""
    return hermitize(project_tp_affine(project_psd(hermitize(C)), d=d))


def project_superoperator_batch_to_cptp(S: torch.Tensor, d: int = 4) -> torch.Tensor:
    """Post-hoc correction in Liouville form: ``S -> C -> corrected C -> S``."""
    C = liouville_to_choi(S, d=d)
    return choi_to_liouville(cptp_projection_inference(C, d=d), d=d)


def normalize_kraus_trace_preserving(
    A_raw: torch.Tensor, d: int = 4, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a raw Choi factor into trace-preserving Kraus operators (hard TP).

    ``A_raw`` has shape ``(B, d^2, r)``; column ``mu`` is a vectorised Kraus
    operator ``K_mu``. The operators are right-normalised,
    ``K_mu -> K_mu G^{-1/2}`` with ``G = sum_mu K_mu^dagger K_mu``, so that
    ``sum_mu K_mu^dagger K_mu = 1_d``. Rebuilding ``C = A A^dagger`` from the
    normalised factor gives a channel that is CP and TP by construction.

    Returns ``(A, K)`` with ``A`` of shape ``(B, d^2, r)`` and ``K`` of shape
    ``(B, r, d, d)``.
    """
    B, d2, r = A_raw.shape
    if d2 != d * d:
        raise ValueError(f"Expected A_raw second dimension d^2={d * d}, got {d2}")

    K_raw = A_raw.permute(0, 2, 1).reshape(B, r, d, d)
    G = hermitize(torch.einsum("brij,brik->bjk", K_raw.conj(), K_raw))

    # The clamp protects early training if the Kraus stack is nearly singular.
    evals, evecs = torch.linalg.eigh(G)
    evals = torch.clamp(evals, min=eps)
    G_inv_sqrt = (evecs * torch.rsqrt(evals).unsqueeze(-2)) @ evecs.conj().transpose(-1, -2)

    K = torch.einsum("brij,bjk->brik", K_raw, G_inv_sqrt)
    A = K.reshape(B, r, d2).permute(0, 2, 1)
    return A, K
