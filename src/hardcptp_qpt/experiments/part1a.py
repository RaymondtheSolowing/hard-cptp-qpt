"""Fig. 1: CPTP enforcement strategies versus training-set size N.

Trains, for each N in {32, 64, 128, 256, 512, 1024}:

* hard-CPTP Choi/Kraus surrogates with ranks r = 4, 8, 16,
* the unconstrained superoperator MLP,

and evaluates them (plus the post-hoc corrected unconstrained model) on a
fixed 300-point test set (seed 999). Accuracy metrics (F, epsilon_F) are
computed in the training precision (float32); physicality diagnostics (CP,
TP, CPTP violation rates) are computed with the trained networks cast to
float64, as stated in the paper.

Outputs (in ``--out``):

* ``part1a_cptp_strategy_vs_N.mat``  -- all metrics; input to ``matlab/plot_fig1_part1a.m``
* ``part1a_eigenvalues_N{N}.mat``    -- Choi spectra of every test channel
* ``part1a_cptp_strategy_vs_N.png``  -- quick-look matplotlib version of Fig. 1
* ``checkpoints/model_*_N{N}_best.pt`` -- trained models (used by Part 1B)

Full run: about 1.5 hours on a desktop CPU (18 hard-CPTP + 6 unconstrained models).
Use ``--quick`` for a minutes-long smoke test.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import torch

from ..checkpoints import (hard_cptp_path, save_checkpoint, save_unconstrained_checkpoint,
                           unconstrained_path)
from ..linalg import project_superoperator_batch_to_cptp
from ..metrics import frobenius_error_mean, physicality_stats, process_fidelity_mean
from ..models import HardCPTPSurrogate, predict_superoperator, to_double
from ..physics import generate_qpt_dataset
from ..training import (MAX_STEPS, MIN_EPOCHS, PATIENCE, build_and_train, make_train_val_split,
                        scaled_lr, set_reproducibility, to_torch_complex, to_torch_real,
                        train_unconstrained)

N_LIST = [32, 64, 128, 256, 512, 1024]
RANKS = [4, 8, 16]
N_TEST = 300
TEST_SEED = 999
SEED = 42

STRATEGIES_PLOTTED = ["Hard-CPTP r=4", "Hard-CPTP r=8", "Hard-CPTP r=16",
                      "Unconstrained raw", "Unconstrained + projection"]
METRICS = ["fidelity", "ferr", "cp_viol", "tp_viol", "cptp_viol", "mean_neg", "tp_res", "min_eig"]


@dataclass
class StrategyResult:
    name: str
    fidelity: float
    ferr: float
    cp_viol: float
    tp_viol: float
    cptp_viol: float
    mean_neg: float
    tp_res: float
    min_eig: float
    evals: np.ndarray


def mat_key(strategy: str) -> str:
    """'Hard-CPTP r=4 + projection' -> 'hard_cptp_r4_plus_projection' (MATLAB-safe)."""
    return (strategy.lower().replace("-", "_").replace(" ", "_")
            .replace("=", "").replace("+", "plus"))


def evaluate(name: str, S_acc: torch.Tensor, S_phys: torch.Tensor, S_gt: torch.Tensor) -> StrategyResult:
    """Accuracy from ``S_acc`` (float32) and physicality from ``S_phys`` (float64 by default)."""
    st = physicality_stats(S_phys)
    return StrategyResult(
        name=name,
        fidelity=process_fidelity_mean(S_acc, S_gt),
        ferr=frobenius_error_mean(S_acc, S_gt),
        cp_viol=st["cp_violation_fraction"], tp_viol=st["tp_violation_fraction"],
        cptp_viol=st["cptp_violation_fraction"], mean_neg=st["mean_neg_eigenvalue_mag"],
        tp_res=st["mean_tp_residual"], min_eig=st["min_eigenvalue"], evals=st["evals"])


def evaluate_model(model, label: str, X_test: torch.Tensor, S_gt: torch.Tensor,
                   phys_dtype: str = "float64", with_projection: bool = True) -> dict:
    """Evaluate one trained model (raw, and optionally post-hoc corrected)."""
    out = {}
    m64 = to_double(copy.deepcopy(model)) if phys_dtype == "float64" else model
    x_phys = X_test.double() if phys_dtype == "float64" else X_test
    variants = [(False, label)] + ([(True, f"{label} + projection")] if with_projection else [])
    for proj, name in variants:
        S_acc = predict_superoperator(model, X_test, project_cptp=proj)
        S_phys = predict_superoperator(m64, x_phys, project_cptp=proj)
        out[name] = evaluate(name, S_acc, S_phys, S_gt)
    return out


def compare_at_N(N, X_test, S_gt, ranks, ckpt_dir: Path, max_steps=MAX_STEPS,
                 patience=PATIENCE, min_epochs=MIN_EPOCHS, seed=SEED, phys_dtype="float64",
                 save_checkpoints=True) -> dict:
    lr = scaled_lr(N)
    split = make_train_val_split(N=N, seed=seed, val_fraction=0.2)
    print("\n" + "=" * 76 + f"\n  N = {N}    lr = {lr:.2e}\n" + "=" * 76)
    results: dict[str, StrategyResult] = {}

    for rank in ranks:
        print(f"\n  --- Hard-CPTP Choi/Kraus model, rank r={rank} ---")
        set_reproducibility(seed + 1000 * rank)
        model, history = build_and_train(
            N=N, seed=seed, max_steps=max_steps, patience=patience, min_epochs=min_epochs,
            lr=lr, rank=rank, hard_tp=True, log_every=100, split=split)
        if save_checkpoints:
            save_checkpoint(model, hard_cptp_path(ckpt_dir, rank, N), history=history)
        results.update(evaluate_model(model, f"Hard-CPTP r={rank}", X_test, S_gt, phys_dtype))

    print("\n  --- Unconstrained superoperator MLP ---")
    set_reproducibility(seed + 99999)
    free = train_unconstrained(*split, lr=lr, max_steps=max_steps, patience=patience,
                               min_epochs=min_epochs, log_every=100)
    if save_checkpoints:
        save_unconstrained_checkpoint(free, unconstrained_path(ckpt_dir, N))
    res = evaluate_model(free, "Unconstrained", X_test, S_gt, phys_dtype)
    results["Unconstrained raw"] = res["Unconstrained"]
    results["Unconstrained raw"].name = "Unconstrained raw"
    results["Unconstrained + projection"] = res["Unconstrained + projection"]

    print(f"\n  Results at N={N}:")
    print(f"  {'Strategy':<30} {'Fidelity':>10} {'Ferr':>10} {'CP viol':>9} "
          f"{'CPTP viol':>11} {'TP resid':>11}")
    for name, r in results.items():
        print(f"  {name:<30} {r.fidelity:10.6f} {r.ferr:10.6f} {r.cp_viol:9.4f} "
              f"{r.cptp_viol:11.4f} {r.tp_res:11.3e}")
    return {"N": N, "lr": lr, "results": results}


def evaluate_from_checkpoints(N, X_test, S_gt, ranks, ckpt_dir: Path,
                              phys_dtype="float64") -> dict:
    """Re-evaluate saved checkpoints without retraining (minutes instead of hours)."""
    from ..checkpoints import load_checkpoint, load_unconstrained_checkpoint
    results: dict[str, StrategyResult] = {}
    for rank in ranks:
        model, _ = load_checkpoint(hard_cptp_path(ckpt_dir, rank, N))
        results.update(evaluate_model(model, f"Hard-CPTP r={rank}", X_test, S_gt, phys_dtype))
    free = load_unconstrained_checkpoint(unconstrained_path(ckpt_dir, N))
    res = evaluate_model(free, "Unconstrained", X_test, S_gt, phys_dtype)
    results["Unconstrained raw"] = res["Unconstrained"]
    results["Unconstrained raw"].name = "Unconstrained raw"
    results["Unconstrained + projection"] = res["Unconstrained + projection"]
    print(f"  N={N}: " + "  ".join(f"{k}: F={r.fidelity:.6f} CPTPviol={r.cptp_viol:.3f}"
                                   for k, r in results.items() if "Hard" not in k or "proj" not in k))
    return {"N": N, "lr": scaled_lr(N), "results": results}


def collect(all_results, strategy, metric) -> np.ndarray:
    return np.array([getattr(item["results"][strategy], metric) for item in all_results], dtype=float)


def save_mat(all_results, path: Path) -> None:
    mat = {"N_list": np.array([r["N"] for r in all_results], dtype=float),
           "lr_list": np.array([r["lr"] for r in all_results], dtype=float)}
    for strategy in all_results[0]["results"]:
        for metric in METRICS:
            mat[f"{mat_key(strategy)}_{metric}"] = collect(all_results, strategy, metric)
    scipy.io.savemat(path, mat)
    print(f"Saved: {path}")


def save_eigenvalues(all_results, out: Path) -> None:
    for item in all_results:
        data = {"N": float(item["N"])}
        for strategy, res in item["results"].items():
            data[f"evals_{mat_key(strategy)}"] = res.evals
        p = out / f"part1a_eigenvalues_N{item['N']}.mat"
        scipy.io.savemat(p, data)
        print(f"Saved: {p}")


def plot_summary(all_results, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    N = np.array([r["N"] for r in all_results], dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    panels = [
        (axes[0, 0], "fidelity", "Process infidelity $1-F$", True, lambda v: 1 - v),
        (axes[0, 1], "ferr", r"Frobenius error $\|S_{\rm pred}-S_{\rm gt}\|_F$", True, None),
        (axes[1, 0], "cp_viol", "CP violation rate", False, None),
        (axes[1, 1], "cptp_viol", r"CPTP violation rate ($\epsilon_{\rm TP}=10^{-2}$)", False, None),
    ]
    for ax, metric, ylabel, logy, f in panels:
        for s in [s for s in STRATEGIES_PLOTTED if s in all_results[0]["results"]]:
            v = collect(all_results, s, metric)
            ax.plot(N, f(v) if f else v, marker="o", label=s)
        ax.set_xscale("log", base=2)
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(N)
        ax.set_xticklabels([str(int(x)) for x in N])
        ax.set_xlabel("Training set size N")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"), help="checkpoint folder")
    p.add_argument("--N", type=int, nargs="+", default=N_LIST, help="training-set sizes")
    p.add_argument("--ranks", type=int, nargs="+", default=RANKS, help="hard-CPTP Choi ranks")
    p.add_argument("--n-test", type=int, default=N_TEST)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--min-epochs", type=int, default=MIN_EPOCHS)
    p.add_argument("--phys-dtype", choices=["float64", "float32"], default="float64",
                   help="precision of the physicality diagnostics (paper: float64)")
    p.add_argument("--quick", action="store_true",
                   help="smoke test: N=32,64, ranks 4,8, 40 test points, 300 steps")
    p.add_argument("--no-checkpoints", action="store_true", help="do not save trained models")
    p.add_argument("--from-checkpoints", action="store_true",
                   help="skip training; evaluate the models already in --checkpoints")
    a = p.parse_args(argv)
    if a.quick:
        a.N, a.ranks, a.n_test = [32, 64], [4, 8], 40
        a.max_steps, a.patience, a.min_epochs = 300, 20, 10

    a.out.mkdir(parents=True, exist_ok=True)
    a.checkpoints.mkdir(parents=True, exist_ok=True)
    print(f"Part 1A (Fig. 1): N={a.N}, ranks={a.ranks}, physicality in {a.phys_dtype}")

    test = generate_qpt_dataset(N=a.n_test, seed=TEST_SEED)
    X_test, S_gt = to_torch_real(test["X"]), to_torch_complex(test["S_target"])

    if a.from_checkpoints:
        all_results = [evaluate_from_checkpoints(N, X_test, S_gt, a.ranks, a.checkpoints, a.phys_dtype)
                       for N in a.N]
    else:
        all_results = [compare_at_N(N, X_test, S_gt, a.ranks, a.checkpoints, a.max_steps, a.patience,
                                    a.min_epochs, SEED, a.phys_dtype, not a.no_checkpoints)
                       for N in a.N]
    save_mat(all_results, a.out / "part1a_cptp_strategy_vs_N.mat")
    save_eigenvalues(all_results, a.out)
    plot_summary(all_results, a.out / "part1a_cptp_strategy_vs_N.png")


if __name__ == "__main__":
    main()
