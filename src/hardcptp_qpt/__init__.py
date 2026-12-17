"""hardcptp_qpt: hard-CPTP neural surrogates for quantum process tomography.

Code accompanying "Hard-CPTP neural surrogates for physically valid
reconstruction of non-Markovian quantum channels" (P. Yogeswaran and P. Chen).
"""

from .checkpoints import load_any_checkpoint, load_checkpoint, save_checkpoint
from .linalg import (choi_to_liouville, cptp_projection_inference, liouville_to_choi,
                     normalize_kraus_trace_preserving, partial_trace_out_choi)
from .metrics import frobenius_error_mean, physicality_stats, process_fidelity_mean
from .models import (HardCPTPSurrogate, PhysicallyInformedQPT, UnconstrainedMLP,
                     predict_superoperator)
from .physics import generate_qpt_dataset, ground_truth_channel, solve_F_and_channel_at_time
from .training import build_and_train, scaled_lr, train_unconstrained

__version__ = "1.0.0"

__all__ = [
    "HardCPTPSurrogate", "PhysicallyInformedQPT", "UnconstrainedMLP", "predict_superoperator",
    "build_and_train", "train_unconstrained", "scaled_lr",
    "generate_qpt_dataset", "ground_truth_channel", "solve_F_and_channel_at_time",
    "choi_to_liouville", "liouville_to_choi", "partial_trace_out_choi",
    "normalize_kraus_trace_preserving", "cptp_projection_inference",
    "frobenius_error_mean", "process_fidelity_mean", "physicality_stats",
    "save_checkpoint", "load_checkpoint", "load_any_checkpoint",
]
