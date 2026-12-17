"""Two-qubit concurrence dynamics from reconstructed channels (paper, Sec. IV)."""

from __future__ import annotations

import numpy as np

EPS = 1e-12
MAPE_CUTOFF = 1e-8


def initial_state_vector() -> np.ndarray:
    """``|psi0> = (6|00> + 2|01> + 7|10> + 3|11>) / sqrt(98)``, basis ``|00>,|01>,|10>,|11>``."""
    psi = np.array([6.0, 2.0, 7.0, 3.0], dtype=np.complex128)
    return psi / np.linalg.norm(psi)


def initial_state() -> np.ndarray:
    psi = initial_state_vector()
    return np.outer(psi, psi.conj())


def vec_col_major(rho: np.ndarray) -> np.ndarray:
    return rho.reshape(-1, order="F")


def mat_col_major(v: np.ndarray, d: int = 4) -> np.ndarray:
    return v.reshape((d, d), order="F")


def apply_superoperator(S: np.ndarray, rho0: np.ndarray) -> np.ndarray:
    """``rho(t) = mat(S vec(rho0))`` with column-stacking vectorisation."""
    return mat_col_major(S @ vec_col_major(rho0), d=rho0.shape[0])


def hermitize_and_trace_normalize(rho: np.ndarray) -> np.ndarray:
    """Remove small anti-Hermitian parts and normalise the trace (no PSD projection)."""
    rho_h = 0.5 * (rho + rho.conj().T)
    tr = np.trace(rho_h)
    if abs(tr) > EPS:
        rho_h = rho_h / tr
    return rho_h


def concurrence_q_and_c(rho: np.ndarray) -> tuple[float, float]:
    """Wootters' ``Q = l1 - l2 - l3 - l4`` and concurrence ``C = max(0, Q)``."""
    rho = hermitize_and_trace_normalize(rho)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    yy = np.kron(sy, sy)
    eigvals = np.linalg.eigvals(rho @ yy @ rho.conj() @ yy)
    roots = np.sort(np.sqrt(np.maximum(np.real(eigvals), 0.0)))[::-1]
    q = float(np.real(roots[0] - roots[1] - roots[2] - roots[3]))
    return q, float(max(0.0, q))


def concurrence(rho: np.ndarray) -> float:
    return concurrence_q_and_c(rho)[1]


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = y_true.ravel(), y_pred.ravel()
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot < EPS:
        return float("nan")
    return float(1.0 - np.sum((y_pred - y_true) ** 2) / ss_tot)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, cutoff: float = MAPE_CUTOFF) -> tuple[float, float]:
    """MAPE in percent where ``|y_true| > cutoff``; returns ``(mape, fraction_used)``."""
    y_true, y_pred = y_true.ravel(), y_pred.ravel()
    mask = np.abs(y_true) > cutoff
    if not np.any(mask):
        return float("nan"), 0.0
    return float(np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])) * 100.0), float(mask.mean())


def concurrence_metrics(C_gt: np.ndarray, C_pred: np.ndarray) -> dict[str, float]:
    """Metrics reported in Table I (R^2, RMSE, MAPE) plus MAE and max error."""
    m, frac = mape(C_gt, C_pred)
    return {
        "R2": r2_score(C_gt, C_pred),
        "RMSE": rmse(C_gt, C_pred),
        "MAPE_percent": m,
        "MAPE_fraction_used": frac,
        "MAE": float(np.mean(np.abs(C_pred - C_gt))),
        "MaxAbsErr": float(np.max(np.abs(C_pred - C_gt))),
    }
