"""Reproduce Figs. 2-4 and Table I (concurrence dynamics, N = 512 models).

Needs the N=512 checkpoints in ./checkpoints (from reproduce_fig1.py, or the
released checkpoints). Usage (from the repository root):

    python scripts/reproduce_figs2to4_table1.py          # 81 x 37 grid, ~5 min
    python scripts/reproduce_figs2to4_table1.py --quick  # coarse grid

Table I is printed at the end. Then plot the publication figures in MATLAB:

    cd results; run('../matlab/plot_figs2to4_part1b.m')

Equivalent console command after `pip install .`: hardcptp-entanglement
"""
import sys

from hardcptp_qpt.experiments.part1b import main

if __name__ == "__main__":
    main(sys.argv[1:])
