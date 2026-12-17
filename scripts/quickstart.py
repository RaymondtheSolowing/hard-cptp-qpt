"""Minimal example: train a hard-CPTP surrogate and query a channel (~1-2 min on CPU).

    python scripts/quickstart.py
"""
import torch

from hardcptp_qpt import (build_and_train, frobenius_error_mean, ground_truth_channel,
                          physicality_stats, predict_superoperator, process_fidelity_mean)
from hardcptp_qpt.models import to_double

torch.manual_seed(0)

# 1. Train on N = 128 sampled channels (paper architecture: 256 units, 5 layers, rank 8).
model, history = build_and_train(N=128, rank=8, max_steps=3000, patience=100, log_every=200)

# 2. Query the surrogate at an unseen parameter point (t, gamma, Omega).
x = torch.tensor([[1.5, 0.45, 1.0]])
S_pred = predict_superoperator(model, x)
S_true = torch.from_numpy(ground_truth_channel(1.5, 0.45, 1.0)).to(S_pred.dtype).unsqueeze(0)

print(f"fidelity F       = {process_fidelity_mean(S_pred, S_true):.6f}")
print(f"Frobenius error  = {frobenius_error_mean(S_pred, S_true):.4f}")

# 3. Physical validity holds by construction (checked in double precision).
st = physicality_stats(predict_superoperator(to_double(model), x.double()))
print(f"min Choi eigenvalue = {st['min_eigenvalue']:.2e},  TP residual = {st['mean_tp_residual']:.2e}")
