"""Figs. 2-4 and Table I: concurrence dynamics from reconstructed channels.

Applies each N=512 surrogate from Part 1A to the initial state
``|psi0> = (6|00> + 2|01> + 7|10> + 3|11>)/sqrt(98)`` on an 81 x 37 grid
(``t in [0, 4]`` step 0.05, ``gamma in [0.1, 1]`` step 0.025, ``Omega = 1``)
and compares the concurrence with the ODE ground truth.

Output ``part1b_dissipative_entanglement_dynamics.mat`` feeds
``matlab/plot_figs2to4_part1b.m``; the printed metrics are Table I.
Quick-look matplotlib figures are written as PNG.

Runtime: about 5-15 minutes on a laptop CPU (dominated by the 2997 ODE solves).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.io

from ..checkpoints import hard_cptp_path, load_any_checkpoint, unconstrained_path
from ..entanglement import (apply_superoperator, concurrence_metrics, concurrence_q_and_c,
                            initial_state, initial_state_vector)
from ..models import predict_superoperator
from ..physics import solve_F_and_channel_at_time
from ..training import to_torch_real

T_MIN, T_MAX, DT = 0.0, 4.0, 0.05
GAMMA_MIN, GAMMA_MAX, DGAMMA = 0.1, 1.0, 0.025
OMEGA_FIXED = 1.0
GAMMA_CROSS_SECTION = 0.45
N_MODELS = 512

# key -> (label, rank or None for unconstrained, post-hoc correction?)
STRATEGIES = {
    "hard_cptp_r4": (r"Hard-CPTP $r=4$", 4, False),
    "hard_cptp_r8": (r"Hard-CPTP $r=8$", 8, False),
    "hard_cptp_r16": (r"Hard-CPTP $r=16$", 16, False),
    "unconstrained_raw": ("Unconstrained raw", None, False),
    "unconstrained_plus_projection": ("Unconstrained + correction", None, True),
}


def build_grid(quick: bool = False):
    if quick:
        return np.linspace(T_MIN, T_MAX, 21), np.linspace(GAMMA_MIN, GAMMA_MAX, 7)
    return (np.arange(T_MIN, T_MAX + 0.5 * DT, DT),
            np.arange(GAMMA_MIN, GAMMA_MAX + 0.5 * DGAMMA, DGAMMA))


def input_array(t_values, gamma_values, omega):
    """Rows ``(t, gamma, Omega)``; reshaping a result gives shape ``(n_gamma, n_t)``."""
    return np.array([[t, g, omega] for g in gamma_values for t in t_values], dtype=np.float64)


def ground_truth_maps(t_values, gamma_values, omega, rho0):
    n_g, n_t = len(gamma_values), len(t_values)
    Q, C = np.zeros((n_g, n_t)), np.zeros((n_g, n_t))
    total, count = n_g * n_t, 0
    for ig, g in enumerate(gamma_values):
        for it, t in enumerate(t_values):
            count += 1
            if count % 250 == 0 or count == total:
                print(f"  ground truth {count}/{total}")
            S = solve_F_and_channel_at_time(t_eval=float(t), gamma=float(g), Omega=float(omega))[2]
            Q[ig, it], C[ig, it] = concurrence_q_and_c(apply_superoperator(S, rho0))
    return Q, C


def predicted_maps(S_flat, rho0, n_g, n_t):
    Q, C = np.zeros((n_g, n_t)), np.zeros((n_g, n_t))
    for idx, S in enumerate(S_flat):
        Q[idx // n_t, idx % n_t], C[idx // n_t, idx % n_t] = concurrence_q_and_c(
            apply_superoperator(S, rho0))
    return Q, C


def save_mat(path, t, g, omega, Q_gt, C_gt, Q_maps, C_maps, metrics, labels):
    mat = {
        "t_grid": t, "gamma_grid": g, "Omega_fixed": np.array([omega]),
        "rho0": initial_state(), "psi0": initial_state_vector(),
        "Q_ground_truth": Q_gt, "C_ground_truth": C_gt,
        "strategy_names": np.array(list(C_maps), dtype=object),
        "strategy_labels": np.array([labels[k] for k in C_maps], dtype=object),
    }
    for k, C in C_maps.items():
        mat[f"Q_{k}"] = Q_maps[k]
        mat[f"C_{k}"] = C
        mat[f"AbsErrQ_{k}"] = np.abs(Q_maps[k] - Q_gt)
        mat[f"AbsErr_{k}"] = np.abs(C - C_gt)
        for name, v in metrics[k].items():
            mat[f"{k}_{name}"] = np.array([v], dtype=float)
    scipy.io.savemat(path, mat)
    print(f"Saved: {path}")


def quicklook_plots(out: Path, t, g, C_gt, C_maps, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, G = np.meshgrid(t, g)
    fig = plt.figure(figsize=(15, 9))
    panels = [("Ground truth", C_gt)] + [(labels[k], C_maps[k]) for k in C_maps]
    for i, (title, C) in enumerate(panels, start=1):
        ax = fig.add_subplot(2, 3, i, projection="3d")
        ax.plot_surface(T, G, C, cmap="viridis", linewidth=0)
        ax.set_title(title); ax.set_xlabel("$t$"); ax.set_ylabel(r"$\gamma$")
        ax.set_zlim(0.0, max(1e-6, C_gt.max() * 1.1)); ax.view_init(elev=28, azim=-130)
    fig.tight_layout(); fig.savefig(out / "fig2_concurrence_surfaces.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    axes = axes.ravel()
    vmax = max(float(np.abs(C_maps[k] - C_gt).max()) for k in C_maps)
    for i, k in enumerate(C_maps):
        im = axes[i].imshow(np.abs(C_maps[k] - C_gt), origin="lower", aspect="auto",
                            extent=[t[0], t[-1], g[0], g[-1]], vmin=0, vmax=vmax)
        axes[i].set_title(labels[k]); axes[i].set_xlabel("$t$"); axes[i].set_ylabel(r"$\gamma$")
        fig.colorbar(im, ax=axes[i])
    axes[-1].axis("off")
    fig.savefig(out / "fig3_concurrence_abs_error.png", dpi=150); plt.close(fig)

    ig = int(np.argmin(np.abs(g - GAMMA_CROSS_SECTION)))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(t, C_gt[ig], "k-", lw=2.5, label="Ground truth")
    for k, C in C_maps.items():
        ax.plot(t, C[ig], lw=1.8, label=labels[k])
    ax.set_xlabel("$t$"); ax.set_ylabel("Concurrence")
    ax.set_title(rf"$\gamma={g[ig]:.3g}$, $\Omega={OMEGA_FIXED:.3g}$")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out / "fig4_concurrence_cross_section.png", dpi=150); plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--N", type=int, default=N_MODELS, help="training-set size of the models used")
    p.add_argument("--quick", action="store_true", help="coarse 21 x 7 grid")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    t, g = build_grid(a.quick)
    rho0 = initial_state()
    print(f"Part 1B: grid {len(g)} gamma x {len(t)} t, Omega={OMEGA_FIXED}, models N={a.N}")
    Q_gt, C_gt = ground_truth_maps(t, g, OMEGA_FIXED, rho0)

    X = to_torch_real(input_array(t, g, OMEGA_FIXED))
    Q_maps, C_maps, metrics, labels = {}, {}, {}, {}
    for key, (label, rank, project) in STRATEGIES.items():
        path = hard_cptp_path(a.checkpoints, rank, a.N) if rank else unconstrained_path(a.checkpoints, a.N)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run Part 1A first (or download the checkpoints).")
        model = load_any_checkpoint(path)
        S = predict_superoperator(model, X, project_cptp=project).numpy().astype(np.complex128)
        Q_maps[key], C_maps[key] = predicted_maps(S, rho0, len(g), len(t))
        metrics[key], labels[key] = concurrence_metrics(C_gt, C_maps[key]), label

    print("\nTable I (concurrence reconstruction metrics)")
    print(f"  {'Strategy':<30} {'R^2':>8} {'RMSE x1e3':>10} {'MAPE %':>8}")
    for k, m in metrics.items():
        print(f"  {labels[k]:<30} {m['R2']:8.4f} {1e3 * m['RMSE']:10.2f} {m['MAPE_percent']:8.2f}")

    save_mat(a.out / "part1b_dissipative_entanglement_dynamics.mat", t, g, OMEGA_FIXED,
             Q_gt, C_gt, Q_maps, C_maps, metrics, labels)
    if not a.no_plots:
        quicklook_plots(a.out, t, g, C_gt, C_maps, labels)


if __name__ == "__main__":
    main()
