# Cost of one molecular-dynamics step of the water model

Results in the paper: Fig. 3c and the lower part of the Methods table of the water model (wall time per MD step for
cells of 64 and 128 water molecules, against GPU4PySCF and CP2K).

Model: the water model (`m2c2oo_xc`, `m2c2oo_x`). In one job on one NVIDIA H200, 20 steps of the model's dynamics on
S₁ and on S₀ are timed against the reference functional in GPU4PySCF with the same warm start and convergence
thresholds (`scripts.pbeh40_exact_esmd --extrapolate 1 --warm-metric 1` for S₁, `scripts.pbeh40_exact_s0md` for S₀):
the S₀ density is extrapolated and converged by DIIS, and the S₁ minimization starts from the extrapolated orbitals.
The cell of 128 molecules is that of 64 doubled along x, with the copy displaced by a random offset of 0.02 Å. CP2K
8.1 is timed in its own dynamics on one 48-core Xeon 6342 node at 900 Ry without density smoothing.

## Commands

Cost of the parts of one calculation in supercells of the 64-molecule cell:

    python -m scripts.controls_m2_scaling <record>.npz --cells 1,1,1 2,1,1 --exchange-backend ao \
        --mesh-cache-gb auto <model files> --output scaling.jsonl

The MD steps are timed with `scripts.pbeh40_fast_md` (model) and the two reference drivers above;
`scripts/timing_summary.py` writes the summaries.

## Expected results

`expected/md_step_bench_w64.json`, `expected/md_step_bench_w128.json` (median step times and ratios) and
`expected/scaling_ao.jsonl` (cost of the parts of one calculation). Median wall time per MD step in seconds:

| step | water model, H200 | GPU4PySCF, H200 | ratio | water model, RTX 5090 | CP2K, 48 cores |
|---|---|---|---|---|---|
| 64 molecules, S₀ | 1.73 | 64.4 | 37 | 1.56 | 42 |
| 64 molecules, S₁ | 1.55 | 69.0 | 44 | 1.30 | 128 |
| 128 molecules, S₀ | 3.89 | 421 | 108 | | |
| 128 molecules, S₁ | 3.37 | 437 | 130 | | |
