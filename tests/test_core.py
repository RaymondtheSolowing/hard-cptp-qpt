"""Fast checks of the CPTP machinery, the ground-truth model and the defaults."""

import numpy as np
import pytest
import torch

from hardcptp_qpt import (HardCPTPSurrogate, UnconstrainedMLP, choi_to_liouville,
                          ground_truth_channel, liouville_to_choi, partial_trace_out_choi,
                          physicality_stats)
from hardcptp_qpt.entanglement import concurrence, initial_state_vector
from hardcptp_qpt.linalg import project_superoperator_batch_to_cptp
from hardcptp_qpt.models import predict_superoperator, to_double
from hardcptp_qpt.training import build_and_train, scaled_lr


def test_reshuffle_is_involution():
    S = torch.randn(3, 16, 16, dtype=torch.complex128)
    assert torch.allclose(choi_to_liouville(liouville_to_choi(S)), S)


def test_paper_architecture_defaults():
    m = HardCPTPSurrogate()
    linears = [l for l in m.mlp.net if isinstance(l, torch.nn.Linear)]
    assert len(linears) == 5 and linears[0].out_features == 256
    u = UnconstrainedMLP()
    assert u.hidden_dim == 256 and u.depth == 5


@pytest.mark.parametrize("rank", [4, 8, 16])
def test_hard_cptp_output_is_cptp(rank):
    torch.manual_seed(0)
    model = to_double(HardCPTPSurrogate(rank=rank))
    x = torch.rand(50, 3, dtype=torch.float64) * torch.tensor([4.0, 0.9, 5.0]) + torch.tensor([0, 0.1, 0])
    S = predict_superoperator(model, x)
    st = physicality_stats(S)
    assert st["cptp_violation_fraction"] == 0.0
    assert st["min_eigenvalue"] > -1e-12
    assert st["mean_tp_residual"] < 1e-12


def test_ground_truth_identity_and_cptp():
    assert np.allclose(ground_truth_channel(0.0, 0.5, 2.0), np.eye(16), atol=1e-12)
    S = torch.from_numpy(ground_truth_channel(1.3, 0.4, 1.0)).unsqueeze(0)
    C = liouville_to_choi(S)
    assert torch.linalg.eigvalsh(0.5 * (C + C.mH)).min() > -1e-7
    assert torch.allclose(partial_trace_out_choi(C)[0], torch.eye(4, dtype=C.dtype), atol=1e-7)


def test_posthoc_projection_reduces_cp_violation():
    torch.manual_seed(1)
    S = predict_superoperator(to_double(UnconstrainedMLP()), torch.rand(20, 3, dtype=torch.float64))
    assert physicality_stats(S)["cp_violation_fraction"] > 0
    assert physicality_stats(project_superoperator_batch_to_cptp(S))["cp_violation_fraction"] == 0


def test_concurrence_limits():
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert concurrence(np.outer(bell, bell.conj())) == pytest.approx(1.0)
    prod = np.array([1, 0, 0, 0], dtype=complex)
    assert concurrence(np.outer(prod, prod)) == pytest.approx(0.0, abs=1e-12)
    psi = initial_state_vector()
    assert np.vdot(psi, psi).real == pytest.approx(1.0)
    # |psi0| = (6,2,7,3)/sqrt(98): C = 2|ad - bc| = 2|18 - 14|/98
    assert concurrence(np.outer(psi, psi.conj())) == pytest.approx(8 / 98)


def test_learning_rate_rule():
    assert scaled_lr(512) == pytest.approx(1e-3)
    assert scaled_lr(32) == pytest.approx(2.5e-4)


def test_tiny_training_run():
    torch.manual_seed(0)
    model, hist = build_and_train(N=10, max_steps=4, min_epochs=2, patience=2, log_every=1000)
    assert hist["best_epoch"] >= 1
    assert isinstance(model, HardCPTPSurrogate)
