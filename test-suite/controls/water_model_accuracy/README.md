# The water model: learned grids, accuracy on held-out configurations, rotations and the CP2K reference

Results in the paper: Methods Fig. 5b (force error of the learned terms of the water model against the number of grid
points per atom), the upper part of the Methods table of the water model (errors on held-out configurations), the
variation of the forces of the water model under rotation, and the agreement of CP2K with the GPU4PySCF reference.

Model: the water model (`m2c2oo_xc`, `m2c2oo_x`) on cells of 64 water molecules (192 atoms, 12.42 Å), against the
reference functional PBEh(40)-rVV10 in GPU4PySCF.

## Inputs

- Reference records of the configurations (positions, density, forces and orbitals; `<records>`), written by
  `scripts/generate_periodic_pbeh40_rvv10_record.py` (`docs/training.md`), and the S₁ references of four of them,
  written by `scripts/pbeh40_exact_roks.py`. Both are deposited with the model files
  (`water_test_references.tar.zst` of `test-suite/checkpoints.json`; directories `records` and `roks_ref`). The 11
  configurations of the grid comparison are listed in `configs/controls_m2/a1_frames.txt`, and the runs of the
  self-consistent checks in `configs/controls_m2/a1_runtime_tasks.txt`, `c1_runtime_tasks.txt` and
  `d_observables_tasks.txt`.
- Grid specifications: `configs/controls_m2/a1_semilocal.json`, `a1_exchange.json` and `runtime_specs.json`.
- Model files and the architecture file as in `05_water/`.

## Commands

The task lists and the grid specifications name their files through environment variables:

    source test-suite/common/env.sh
    export RECORDS=<records> ROKS_REF=<S1 references>
    export M2_XC=$CKPT_DIR/m2c2oo_xc.pt M2_X=$CKPT_DIR/m2c2oo_x.pt
    export K0_TABLES=$CKPT_DIR/m2_k0_tables.pt RVV10_KERNEL=$CKPT_DIR/m2_rvv10_kernel.dat
    ARCH=test-suite/common/inputs/m2_architecture_w64-qualify-o16-h8-a110.json
    MODEL="--checkpoint $M2_XC --exchange-checkpoint $M2_X --k0-tables $K0_TABLES --rvv10-kernel $RVV10_KERNEL \
        --exchange-drops 2 1 --architecture-config $ARCH"

Each grid at the reference density (11 configurations, tasks 0–10; `--only <names>` runs a part of the
specifications, e.g. `trained_o12h5a146d31 cold_o12h5a146d31` for the learned semilocal grid and the same grid before
training, and `xchart_o8h4a50 xcold_o8h4a50d21` for the exchange grid):

    python -m scripts.controls_m2_fixed_density --record-list configs/controls_m2/a1_frames.txt --task <k> \
        --specs configs/controls_m2/a1_semilocal.json --component semilocal --output out/a1/semilocal_<k>.jsonl \
        --save-forces --architecture-config $ARCH
    # the same with --specs configs/controls_m2/a1_exchange.json --component exchange --output out/a1/exchange_<k>.jsonl

Self-consistent calculations in S₀ and S₁ on held-out configurations, under rotations of the angular grids, and with
orbital energies:

    # tasks 0-55: S0 and S1 with one grid replaced
    python -m scripts.controls_m2_runtime --task-list configs/controls_m2/a1_runtime_tasks.txt --task <k> --s1 \
        --budget --density-error $MODEL --specs configs/controls_m2/runtime_specs.json --save-forces \
        --output out/a1rt/task_<k>.jsonl
    # tasks 0-3 and 28-31: the learned and the dense standard semilocal grid with the exact exchange
    python -m scripts.controls_m2_runtime --task-list configs/controls_m2/a1_runtime_tasks.txt --task <k> \
        --exact-exchange $MODEL --specs configs/controls_m2/runtime_specs.json --save-forces \
        --output out/a3/exx_<k>.jsonl
    # tasks 0-7: rotations, translations and rotated grids
    python -m scripts.controls_m2_runtime --task-list configs/controls_m2/c1_runtime_tasks.txt --task <k> --s1 \
        --s1-every 4 $MODEL --specs configs/controls_m2/runtime_specs.json --save-forces \
        --output out/c1rt/task_<k>.jsonl
    # tasks 0-13: forces and orbital energies on the 14 held-out configurations (--s1 for tasks 1, 11, 12 and 13)
    python -m scripts.controls_m2_runtime --task-list configs/controls_m2/d_observables_tasks.txt --task <k> \
        --observables --density-error [--s1] $MODEL --output out/d/task_<k>.jsonl
    python scripts/controls_m2_analyze.py --runs out --parts a1 a1rt c1 d --out analysis
    # part a3 (the same command with --parts a3) needs the exact-exchange runs and tasks 0-3 and 28-31 of a1rt

The runs with the exact exchange need a GPU with more than 32 GB of memory; every other task runs on 32 GB.

CP2K 8.1 at the settings of this work (900 Ry, no density smoothing) and at the deposited settings (400 Ry with
smoothing), single points and dynamics on one 48-core node per run:

    python -m scripts.controls_m2_cp2k sp --records <two records> --out cp2k --settings deposited plain900
    python -m scripts.controls_m2_cp2k md --records <record> --out cp2k --settings deposited plain900
    for d in cp2k/<record>/<setting>; do (cd $d && srun cp2k.popt -i input.inp -o output.log); done
    python -m scripts.controls_m2_cp2k collect --records <two records> --out cp2k --settings deposited plain900 \
        --output cp2k_admm_sp.json

## Expected results (`expected/`)

Each grid at the reference density (`m2_a1.json`; force RMSE in meV/Å):

| grid | points per atom | force RMSE |
|---|---|---|
| semilocal, learned | 827 | 8.5 |
| semilocal, same size before training | 827 | 610 |
| semilocal, standard grids | 887 / 2,012 / 12,080 | 101 / 6.3 / 0.9 |
| exchange, learned | 200 | 12.4 |
| exchange, same size before training | 200 | 127 |
| exchange, standard grids | 208 / 1,557 | 106 / 36.8 |

Exchange operator at the reference density on validation configurations (`training_validation.jsonl`: the records
of `scripts/train_w64_joint_grid.py` at its last update, 4,000, for the 24 of the 32 validation configurations that
it evaluates; fields `x_ov_rmse_mha` and `x_oo_rmse_mha`): RMSE of the occupied–virtual block 0.028 mHa and of the
occupied–occupied block 0.034 mHa.

Self-consistent calculations on held-out configurations (`m2_a1rt.json`, `m2_a3.json`): S₀ force RMSE 19.0 meV/Å on
four configurations and 15.7 meV/Å on ten; S₁ force RMSE 19.0 meV/Å on four configurations, of which 2.9 meV/Å in
the S₁ − S₀ part; vertical S₁ − S₀ energy 0.06–0.10 eV too low.

Orbital energies on 14 configurations (`m2_d.json`, `d/d_task_<k>.jsonl`): HOMO MAE 0.031 eV, LUMO MAE 0.055 eV.

Rotations of the angular grids (`m2_c1.json`): the forces vary by 12.9 meV/Å.

CP2K against GPU4PySCF (`cp2k_admm_sp.json`, `cp2k_admm_md.json`; these files also hold runs with the auxiliary
density matrix method, which the paper does not use): force RMSE 2.5 meV/Å at 900 Ry without density smoothing and
29–32 meV/Å at the deposited settings.

Tolerances for a rerun on another GPU: S₀ force RMSEs to 0.02 meV/Å, S₁ force RMSEs to 0.1 meV/Å (1 meV/Å for
single runs of the rotated or translated system), orbital energies to 0.2 meV.
