"""Reproduce Fig. 1 (CPTP strategies vs training-set size N).

Usage (from the repository root):

    python scripts/reproduce_fig1.py                    # full run, ~1.5 h on CPU
    python scripts/reproduce_fig1.py --from-checkpoints # re-evaluate saved models, ~1 min
    python scripts/reproduce_fig1.py --quick            # smoke test, ~1 min

Then plot the publication version in MATLAB:

    cd results; run('../matlab/plot_fig1_part1a.m')

Equivalent console command after `pip install .`: hardcptp-fig1
"""
import sys

from hardcptp_qpt.experiments.part1a import main

if __name__ == "__main__":
    main(sys.argv[1:])
