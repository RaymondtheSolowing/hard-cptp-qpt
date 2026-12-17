# hardcptp-qpt

Code for the paper

> **Hard-CPTP neural surrogates for physically valid reconstruction of non-Markovian quantum channels**
> Pranav Yogeswaran and Pengju Chen, Stevens Institute of Technology (submitted to *Academia Quantum*).

A multilayer perceptron learns the parameter-to-channel map
`(t, gamma, Omega) -> S(t, gamma, Omega)` of a two-qubit non-Markovian
dissipative channel. Complete positivity and trace preservation (CPTP) are
imposed inside the network: the output is a Choi factor whose columns are
normalised into trace-preserving Kraus operators, so every prediction is a
valid quantum channel. The paper compares this hard-CPTP model (Choi ranks
r = 4, 8, 16) with unconstrained regression and with post-hoc CPTP correction.

## Installation

```bash
git clone https://github.com/RaymondtheSolowing/hard-cptp-qpt.git
cd hard-cptp-qpt
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest                                               # 10 fast tests, a few seconds
```

Requires Python >= 3.9, NumPy, SciPy, PyTorch >= 2.0 and Matplotlib. A GPU is
not needed. The publication figures are drawn in MATLAB (R2020a or later for
`exportgraphics`).

## Reproducing the paper

| Paper item | What it shows | Python (writes to `results/`) | MATLAB plot script | Runtime (CPU) |
|---|---|---|---|---|
| **Fig. 1 (a)-(d)** | Infidelity, Frobenius error, CP and CPTP violation rates vs N for the five models | `hardcptp-fig1` (or `python scripts/reproduce_fig1.py`) | `matlab/plot_fig1_part1a.m` | ~1.5 h (training); ~1 min with `--from-checkpoints` |
| **Fig. 2 (a)-(f)** | Concurrence surfaces C(t, gamma), ground truth and five models | `hardcptp-entanglement` (or `python scripts/reproduce_figs2to4_table1.py`) | `matlab/plot_figs2to4_part1b.m` | ~5 min |
| **Fig. 3 (a)-(e)** | Absolute concurrence error heat maps | same run as Fig. 2 | same script | |
| **Fig. 4** | Concurrence cross-section at gamma = 0.45, Omega = 1 | same run as Fig. 2 | same script | |
| **Table I** | R^2, RMSE, MAPE of the concurrence | printed by `hardcptp-entanglement`; stored as `<model>_R2`, `<model>_RMSE`, `<model>_MAPE_percent` in the MAT file | | |

Typical workflow:

```bash
hardcptp-fig1                 # trains 24 models, saves them to checkpoints/, writes results/part1a_*.mat
hardcptp-entanglement         # uses the N = 512 checkpoints, prints Table I, writes results/part1b_*.mat
```

```matlab
cd results
run('../matlab/plot_fig1_part1a.m')      % Fig. 1
run('../matlab/plot_figs2to4_part1b.m')  % Figs. 2-4
```

Both Python commands accept `--help`; `--quick` runs a small smoke test.
Quick-look PNG versions of the figures are also written by the Python code.

The MAT files behind the published figures are in `results/paper/`; the MATLAB
scripts fall back to them if `results/` has no newer output, so the figures can
be redrawn without running any Python.

| Output file | Paper figure files |
|---|---|
| `part1a_infidelity_separate`, `part1a_frobenius_error_separate`, `part1a_cp_violation_separate_float64`, `part1a_cptp_violation_separate_float64` | `0a_Reconstruction_infidelity`, `0b_Reconstruction_error`, `0c_CP_violation`, `0d_CPTP_violation` |
| `surface_ground_truth`, `surface_hard_cptp_r{4,8,16}`, `surface_unconstrained_raw`, `surface_unconstrained_plus_correction` | `1a`-`1f_Two_qubit_ent_*` |
| `error_hard_cptp_r{4,8,16}`, `error_unconstrained_raw`, `error_unconstrained_plus_correction` | `2a`-`2e_Conc_Heat_*` |
| `entanglement_cross_section` | `Concurrence_cross_section` |

### Checks against the published numbers

Re-evaluating the original checkpoints with this package reproduces every
Fig. 1 accuracy value and violation rate, and Table I to the printed
precision. Retraining with the package is step-for-step identical to the
original scripts on the same machine (identical weights after training);
across different CPUs or PyTorch versions expect agreement only to
floating-point round-off.

### Trained checkpoints

The 24 trained models used in the paper (about 28 MB) are attached to the
[v1.0.0 release](https://github.com/RaymondtheSolowing/hard-cptp-qpt/releases/tag/v1.0.0)
as `checkpoints.zip`. Unzip it into `checkpoints/` to skip training:

```bash
hardcptp-fig1 --from-checkpoints
hardcptp-entanglement
```

## Settings used in the paper

| Setting | Value |
|---|---|
| Training domain | t in [0, 4], gamma in [0.1, 1], Omega in [0, 5]; kappa_A = kappa_B = 1, omega_A = omega_B = -0.5 |
| Training-set sizes | N in {32, 64, 128, 256, 512, 1024}, 80/20 train/validation split (seed 42) |
| Test set | 300 points, seed 999, shared by all models |
| Architecture | 5 linear layers: 4 hidden layers of 256 GELU units + output layer (`hidden_dim=256`, `depth=5`, the package defaults) |
| Hard-CPTP output | Choi factor of rank r in {4, 8, 16}, Kraus normalisation `K -> K G^{-1/2}` |
| Loss | lambda_proc = 1, lambda_0 = 0.1 (S(0) = identity), lambda_smooth = 0.01; unconstrained model: L_proc only |
| Optimiser | Adam, batch 32, weight decay 1e-4, cosine annealing to 1 % of the initial rate |
| Learning rate | eta(N) = 1e-3 sqrt(N / 512) |
| Stopping | patience 200 epochs, min 100 epochs, at most 2e4 gradient steps; best-validation weights restored |
| Physicality | CP violated if min eig(C) < -1e-6; TP violated if norm(Tr_out C - 1) > 1e-2; evaluated in float64 |
| Ground truth | RK45 (SciPy `solve_ivp`), rtol 1e-8, atol 1e-10 |

## Package layout

```
src/hardcptp_qpt/
    physics.py        ground-truth model: F-equations, Liouvillian, channel S(t)
    linalg.py         Choi/Liouville reshuffle, partial trace, Kraus normalisation, post-hoc projection
    models.py         HardCPTPSurrogate, UnconstrainedMLP, prediction helpers
    losses.py         process, identity-anchor and smoothness losses
    training.py       training loops and the learning-rate rule
    metrics.py        fidelity, Frobenius error, CP/TP/CPTP violation statistics
    entanglement.py   initial state, concurrence, R^2 / RMSE / MAPE
    checkpoints.py    save / load trained models
    experiments/
        part1a.py     Fig. 1
        part1b.py     Figs. 2-4 and Table I
scripts/              thin wrappers + quickstart example
matlab/               publication plotting scripts
results/paper/        MAT files behind the published figures
tests/                fast unit tests
```

Using the model in your own code:

```python
import torch
from hardcptp_qpt import build_and_train, predict_superoperator

model, history = build_and_train(N=512, rank=8)          # hidden_dim=256, depth=5 by default
S = predict_superoperator(model, torch.tensor([[1.5, 0.45, 1.0]]))  # (t, gamma, Omega) -> 16x16 S
```

See `scripts/quickstart.py` for a complete example.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

Released under the MIT License; see `LICENSE`.
