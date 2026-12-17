"""Neural surrogates for the parameter-to-channel map ``(t, gamma, Omega) -> S``.

* :class:`HardCPTPSurrogate` -- the paper's hard-CPTP model. The MLP emits a
  raw Choi factor ``A_raw`` (``d^2 x r`` complex); its columns are normalised
  into trace-preserving Kraus operators, and ``C = A A^dagger`` is CP and TP
  by construction.
* :class:`UnconstrainedMLP` -- baseline that regresses the raw 16x16 complex
  superoperator directly.

Default architecture (paper, Sec. II B): ``hidden_dim=256`` and ``depth=5``,
i.e. five linear layers in total (four hidden layers of 256 GELU units plus
the structured output layer).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .linalg import (
    choi_to_liouville,
    cptp_projection_inference,
    hermitize,
    normalize_kraus_trace_preserving,
    project_superoperator_batch_to_cptp,
)

HIDDEN_DIM = 256
DEPTH = 5


class MLP(nn.Module):
    """Plain fully connected network with ``depth`` linear layers."""

    def __init__(self, in_dim: int, hidden_dim: int, depth: int, out_dim: int,
                 activation: str = "gelu"):
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
        act = nn.GELU if activation.lower() == "gelu" else nn.Tanh
        layers = [nn.Linear(in_dim, hidden_dim), act()]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), act()]
        layers += [nn.Linear(hidden_dim, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _standardize(x: torch.Tensor, mean: Optional[torch.Tensor],
                 std: Optional[torch.Tensor]) -> torch.Tensor:
    if mean is None or std is None:
        return x
    return (x - mean.to(x.device, x.dtype)) / (std.to(x.device, x.dtype) + 1e-12)


class HardCPTPSurrogate(nn.Module):
    """Hard-CPTP Choi/Kraus MLP surrogate.

    Parameters
    ----------
    d : Hilbert-space dimension (4 for two qubits).
    rank : Choi (Kraus) rank ``r``; ``r = d^2 = 16`` is full rank.
    hidden_dim, depth : MLP width and number of linear layers.
    input_mean, input_std : training-set statistics for input standardisation.
    hard_tp : if False, only CP is enforced (legacy soft-TP variant).
    """

    def __init__(
        self,
        d: int = 4,
        rank: int = 4,
        hidden_dim: int = HIDDEN_DIM,
        depth: int = DEPTH,
        activation: str = "gelu",
        input_mean: Optional[torch.Tensor] = None,
        input_std: Optional[torch.Tensor] = None,
        hard_tp: bool = True,
        tp_eps: float = 1e-8,
    ):
        super().__init__()
        self.d = d
        self.d2 = d * d
        self.rank = rank
        self.input_mean = input_mean
        self.input_std = input_std
        self.hard_tp = hard_tp
        self.tp_eps = tp_eps
        self.mlp = MLP(3, hidden_dim, depth, 2 * self.d2 * rank, activation=activation)

    def normalize_inputs(self, x: torch.Tensor) -> torch.Tensor:
        return _standardize(x, self.input_mean, self.input_std)

    def forward(self, x: torch.Tensor,
                inference_project_cptp: bool = False) -> Dict[str, torch.Tensor]:
        """Return a dict with keys ``A``, ``A_raw``, ``C``, ``S`` (and ``K`` if hard TP)."""
        B = x.shape[0]
        raw = self.mlp(self.normalize_inputs(x)).view(B, 2, self.d2, self.rank)
        A_raw = torch.complex(raw[:, 0], raw[:, 1])

        if self.hard_tp:
            A, K = normalize_kraus_trace_preserving(A_raw, d=self.d, eps=self.tp_eps)
        else:
            A, K = A_raw, None

        C = hermitize(A @ A.conj().transpose(-1, -2))
        if inference_project_cptp:
            C = cptp_projection_inference(C, d=self.d)
        out = {"A": A, "A_raw": A_raw, "C": C, "S": choi_to_liouville(C, d=self.d)}
        if K is not None:
            out["K"] = K
        return out


# Backwards-compatible alias for the name used in the original scripts.
PhysicallyInformedQPT = HardCPTPSurrogate


class UnconstrainedMLP(nn.Module):
    """Baseline: ``(t, gamma, Omega)`` -> raw 16x16 complex superoperator."""

    def __init__(
        self,
        hidden_dim: int = HIDDEN_DIM,
        depth: int = DEPTH,
        input_mean: Optional[torch.Tensor] = None,
        input_std: Optional[torch.Tensor] = None,
        d: int = 4,
    ):
        super().__init__()
        self.d = d
        self.d2 = d * d
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.input_mean = input_mean
        self.input_std = input_std
        layers = [nn.Linear(3, hidden_dim), nn.GELU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        layers += [nn.Linear(hidden_dim, 2 * self.d2 * self.d2)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _standardize(x, self.input_mean, self.input_std)
        B = x.shape[0]
        raw = self.net(x).view(B, 2, self.d2, self.d2)
        return torch.complex(raw[:, 0], raw[:, 1])


@torch.no_grad()
def predict_superoperator(model: nn.Module, x: torch.Tensor,
                          project_cptp: bool = False) -> torch.Tensor:
    """Predict ``S`` for a batch of inputs with either model type.

    ``project_cptp=True`` applies the post-hoc CPTP correction (for the
    hard-CPTP model the correction is applied to its Choi matrix).
    """
    model.eval()
    device = next(model.parameters()).device
    x = x.to(device)
    if isinstance(model, HardCPTPSurrogate):
        S = model(x, inference_project_cptp=project_cptp)["S"]
    else:
        S = model(x)
        if project_cptp:
            S = project_superoperator_batch_to_cptp(S, d=getattr(model, "d", 4))
    return S.detach().cpu()


@torch.no_grad()
def predict(model: HardCPTPSurrogate, x: torch.Tensor,
            inference_project_cptp: bool = True) -> Dict[str, torch.Tensor]:
    """Full output dict of a hard-CPTP model on CPU (as in the original scripts)."""
    model.eval()
    device = next(model.parameters()).device
    out = model(x.to(device), inference_project_cptp=inference_project_cptp)
    return {k: v.detach().cpu() for k, v in out.items()}


def to_double(model: nn.Module) -> nn.Module:
    """Cast a model (weights and input statistics) to float64 in place."""
    model.double()
    for name in ("input_mean", "input_std"):
        v = getattr(model, name, None)
        if v is not None:
            setattr(model, name, v.double())
    return model
