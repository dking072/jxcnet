# Learned grids against standard grids: the organic model

Results in the paper: Fig. 1b (force error of each learned term against the number of grid points per atom, for the
learned and for standard grids) and the Methods statement on the effect of training on grids of the same size.

Every number is the error of one learned term alone, evaluated at the reference density and orbitals of each of the
100 QM9 test molecules (`00_qm9_test100/inputs/qm9_test100_geometries.json`): the force at fixed density and the
blocks of the operator in the reference's canonical orbitals. References: the semilocal term on the reference grid
(level 4), the exact exchange of P − P₀ and the exact Coulomb energy of P − P₀. Grids: those of the trained organic
model (`m1_joint_6k`); the same architecture before training, at several sizes; and standard atom-centered grids
(Treutler–Ahlrichs radial shells, Lebedev angular points, Becke partitioning, with and without pruning).

## Commands

The runs need the reference records of the test molecules (`00_qm9_test100/README.md`) and a GPU with at least 24 GB.

    source test-suite/common/env.sh
    A1="python -m scripts.controls_a1_grid_errors $M1_CKPT --j-grid $M1_CKPT --cache tda_cache"
    $A1 --offset 0 --test 50 --output a1_000.jsonl            # all grids, molecules 0-49
    $A1 --offset 50 --test 50 --output a1_050.jsonl           # molecules 50-99
    G=test-suite/00_qm9_test100
    python scripts/controls_m1_figures.py a1 a1_000.jsonl a1_050.jsonl --geometries $G/inputs/qm9_test100_geometries.json \
        --json m1_a1_summary.json

Untrained exchange grids at all sizes (grids with 16 or more radial shells use the all-atom Becke partition):

    K="$A1 --components k --families trained cold --k-execution linear --test 100"
    $K --cold-k 3x26 4x38 6x50 8x74 10x110 12x146 14x194 --output k_linear_a1.jsonl
    $K --k-becke-cutoff 25 --cold-k 16x194 20x194 16x302 20x350 --output k_linear_a1_becke25.jsonl

Untrained Coulomb grid of the size of the trained one:

    $A1 --components j --families trained cold --test 100 --output a1_j_cold.jsonl

## Expected results

`expected/m1_a1_summary.json` (per term, family and grid), `expected/m1_a1_cold_k_linear.json` and
`expected/m1_a1_cold_j_plan.json`. Force RMSE in meV/Å:

| term | learned grid: points per atom, force RMSE | same size before training | standard grids |
|---|---|---|---|
| semilocal | 1,178; 7.1 | 443 | 10.9 at 7,265 points; 3.3 at 8,271 points |
| exchange | 300; 7.0 | 124 | 66 at 1,100 points; 5.7 at 3,104 points |
| Coulomb | 869; 6.5 | 88.7 | 5.2 at 11,937 points |

Training lowers the force error of the semilocal, exchange and Coulomb grids 62, 18 and 14 times at a fixed size.
