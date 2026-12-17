"""Ground-truth two-qubit non-Markovian dissipative channel.

Two qubits coupled to a common bath with Ornstein-Uhlenbeck correlation
function ``alpha(t, s) = (gamma/2) exp[-(gamma + i Omega)|t - s|]`` and
collective Lindblad operator ``L = kappa_A sigma^A_- + kappa_B sigma^B_-``
(Appendix A of the paper). The time-local generator depends on four
coefficient functions ``F_1..F_4`` (plus an auxiliary ``Q``) obeying a closed
set of nonlinear ODEs; the channel follows from ``dS/dt = L(t) S``, ``S(0)=1``.

This module is a line-by-line translation of the original MATLAB model
(``F4_subsystem`` and ``superop_from_F``).

Default physical constants: ``kappa_A = kappa_B = 1`` and
``omega_A = omega_B = -0.5``. Training domain: ``t in [0, 4]``,
``gamma in [0.1, 1]``, ``Omega in [0, 5]``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.integrate import solve_ivp

# Parameter-space bounds used throughout the paper.
T_RANGE: Tuple[float, float] = (0.0, 4.0)
GAMMA_RANGE: Tuple[float, float] = (0.1, 1.0)
OMEGA_RANGE: Tuple[float, float] = (0.0, 5.0)


def sigma_minus() -> np.ndarray:
    return np.array([[0, 0], [1, 0]], dtype=np.complex128)


def sigma_z() -> np.ndarray:
    return np.array([[1, 0], [0, -1]], dtype=np.complex128)


def f4_subsystem_rhs(
    t: float, F: np.ndarray, Ka: float, Kb: float, Wa: float, Wb: float,
    gamma: float, Omega: float,
) -> np.ndarray:
    """Right-hand side of the ODEs for ``(F1, F2, F3, F4, Q)``."""
    F1, F2, F3, F4, Q = F
    dF = np.zeros(5, dtype=np.complex128)
    g = gamma + 1j * Omega

    dF[0] = gamma * Ka / 2 + (2j * Wa - g) * F1 \
        + Ka * (F1**2 + F4**2) + 2 * Kb * F3 * F4 - 1j * Kb * Q

    dF[1] = gamma * Kb / 2 + (2j * Wb - g) * F2 \
        + Kb * (F2**2 + F3**2) + 2 * Ka * F3 * F4 - 1j * Ka * Q

    dF[2] = Ka * (F3 - F2) * F1 + (Ka * F4 + Kb * F3) * F2 \
        + (2j * Wb + Ka * F4 + Kb * F2 - g) * F3 - 1j * Ka * Q

    dF[3] = Kb * (F4 - F1) * F2 + (Ka * F4 + Kb * F3) * F1 \
        + (2j * Wa + Ka * F1 + Kb * F3 - g) * F4 - 1j * Kb * Q

    dF[4] = -1j * gamma / 2 * (Ka * F3 + Kb * F4) \
        + 2 * (Ka * F1 + Kb * F2 + 1j * (Wa + Wb) - g) * Q

    return dF


def superop_from_F(F: np.ndarray, Ka: float, Kb: float, Wa: float, Wb: float) -> np.ndarray:
    """Time-local Liouvillian ``L(t)`` (16x16, column-stacking convention)."""
    F1, F2, F3, F4 = F[:4]
    sm, sz, I2 = sigma_minus(), sigma_z(), np.eye(2, dtype=np.complex128)
    I4 = np.eye(4, dtype=np.complex128)

    sm_A, sm_B = np.kron(sm, I2), np.kron(I2, sm)
    sz_A, sz_B = np.kron(sz, I2), np.kron(I2, sz)

    Lind = Ka * sm_A + Kb * sm_B
    H = Wa * sz_A + Wb * sz_B

    O1, O2, O3, O4 = sm_A, sm_B, sz_A @ sm_B, sz_B @ sm_A
    O_bar = F1 * O1 + F2 * O2 + F3 * O3 + F4 * O4
    O_bar_star = np.conj(F1) * O1 + np.conj(F2) * O2 + np.conj(F3) * O3 + np.conj(F4) * O4

    return (
        -1j * (np.kron(I4, H) - np.kron(H.T, I4))
        + np.kron(O_bar_star, Lind)
        - np.kron(Lind.T @ O_bar_star, I4)
        - np.kron(I4, Lind.conj().T @ O_bar)
        + np.kron(np.conj(Lind), O_bar)
    )


def coupled_FS_rhs(
    t: float, y: np.ndarray, Ka: float, Kb: float, Wa: float, Wb: float,
    gamma: float, Omega: float, d2: int = 16,
) -> np.ndarray:
    """Coupled ODE for ``F(t)`` and the propagator ``S(t)``: ``dS/dt = L(F(t)) S``."""
    F = y[:5]
    S = y[5:].reshape(d2, d2, order="F")
    dF = f4_subsystem_rhs(t, F, Ka, Kb, Wa, Wb, gamma, Omega)
    dS = superop_from_F(F, Ka, Kb, Wa, Wb) @ S
    return np.concatenate([dF, dS.reshape(-1, order="F")])


def solve_F_and_channel_at_time(
    t_eval: float, gamma: float, Omega: float,
    Ka: float = 1.0, Kb: float = 1.0, Wa: float = -0.5, Wb: float = -0.5,
    t_max: float = 4.0, rtol: float = 1e-8, atol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate with RK45 and return ``F(t_eval)``, ``L(t_eval)`` and ``S(t_eval)``."""
    d2 = 16
    y0 = np.concatenate([np.zeros(5, dtype=np.complex128),
                         np.eye(d2, dtype=np.complex128).reshape(-1, order="F")])
    sol = solve_ivp(
        fun=lambda tt, yy: coupled_FS_rhs(tt, yy, Ka, Kb, Wa, Wb, gamma, Omega, d2=d2),
        t_span=(0.0, t_max),
        y0=y0,
        t_eval=np.array([t_eval], dtype=float),
        method="RK45",
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(
            f"solve_ivp failed at gamma={gamma}, Omega={Omega}, t={t_eval}: {sol.message}")
    y = sol.y[:, -1]
    F = y[:5]
    S = y[5:].reshape(d2, d2, order="F")
    return F, superop_from_F(F, Ka, Kb, Wa, Wb), S


def ground_truth_channel(t: float, gamma: float, Omega: float, **kwargs) -> np.ndarray:
    """Convenience wrapper returning only the 16x16 Liouville superoperator ``S``."""
    return solve_F_and_channel_at_time(t, gamma, Omega, **kwargs)[2]


def generate_qpt_dataset(
    N: int,
    gamma_rng: Tuple[float, float] = GAMMA_RANGE,
    Omega_rng: Tuple[float, float] = OMEGA_RANGE,
    t_rng: Tuple[float, float] = T_RANGE,
    seed: int = 1,
    Ka: float = 1.0, Kb: float = 1.0, Wa: float = -0.5, Wb: float = -0.5,
) -> Dict[str, np.ndarray]:
    """Sample ``N`` points uniformly and compute the ground-truth channels.

    Returns a dict with ``X`` (``(N, 3)``, columns ``(t, gamma, Omega)``),
    ``L_target`` and ``S_target`` (both ``(N, 16, 16)`` complex), plus the
    physical constants. For a fixed ``seed`` the draws are identical to those
    used in the paper (gamma, Omega, t drawn in that order per sample).
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((N, 3), dtype=np.float64)
    L_target = np.zeros((N, 16, 16), dtype=np.complex128)
    S_target = np.zeros((N, 16, 16), dtype=np.complex128)

    for n in range(N):
        gamma = rng.uniform(*gamma_rng)
        Omega = rng.uniform(*Omega_rng)
        t = rng.uniform(*t_rng)
        _, L, S = solve_F_and_channel_at_time(
            t_eval=t, gamma=gamma, Omega=Omega, Ka=Ka, Kb=Kb, Wa=Wa, Wb=Wb, t_max=t_rng[1])
        X[n] = (t, gamma, Omega)
        L_target[n] = L
        S_target[n] = S

    return {
        "X": X, "L_target": L_target, "S_target": S_target,
        "Ka": np.array(Ka), "Kb": np.array(Kb), "Wa": np.array(Wa), "Wb": np.array(Wb),
        "gamma_rng": np.array(gamma_rng), "Omega_rng": np.array(Omega_rng),
        "t_rng": np.array(t_rng),
    }


def sample_inputs(N: int, seed: int,
                  gamma_rng: Tuple[float, float] = GAMMA_RANGE,
                  Omega_rng: Tuple[float, float] = OMEGA_RANGE,
                  t_rng: Tuple[float, float] = T_RANGE) -> np.ndarray:
    """The ``X`` array :func:`generate_qpt_dataset` would draw, without solving the ODE."""
    rng = np.random.default_rng(seed)
    X = np.zeros((N, 3), dtype=np.float64)
    for n in range(N):
        g = rng.uniform(*gamma_rng)
        O = rng.uniform(*Omega_rng)
        t = rng.uniform(*t_rng)
        X[n] = (t, g, O)
    return X
