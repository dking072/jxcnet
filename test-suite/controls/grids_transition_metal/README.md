# Learned grids against standard grids: the transition-metal model

Results in the paper: Methods Fig. 5a (force error of each learned term against the number of grid points per atom
for the transition-metal model).

Every number is the error of one learned term alone, at the reference density and orbitals of each of the 50
validation complexes of the tmQM split (`data/manifests/tm_wave1_split_labelled_20261014.json`; 19–98 atoms, ten
metals): the force at fixed density and the blocks of the operator in the reference's canonical orbitals. References:
the semilocal part of B3LYP on the reference grid (level 4), the exact exchange of P − P₀ and the exact Coulomb energy
of P − P₀. Grids: those of the trained model (`m3_joint_jlevel_w3`); the same architecture before training; and
standard atom-centered grids (Treutler–Ahlrichs radial shells, Lebedev angular points, Becke partitioning, with and
without pruning). For the Coulomb term, the standard points are held fixed in space.

## Commands

The runs need the reference labels of the validation complexes, their reference terms and the free-atom densities
(`07_tmqm/README.md`, `docs/training.md`).

    A1="python -P scripts/controls_a1_tm_grid_errors.py $CKPT_DIR/m3_joint_jlevel_w3.pt \
        --teacher <labels> --bank <reference terms> \
        --free-atoms $CKPT_DIR/free_atoms_tm19_def2tzvp_b3lyp5_p0v1.pt"
    $A1 --offset 0 --limit 17 --output rows_0.jsonl
    $A1 --offset 17 --limit 17 --output rows_1.jsonl
    $A1 --offset 34 --limit 16 --output rows_2.jsonl
    $A1 --families cold --components k --cold-k 6x50 10x110 --limit 50 --output k10x110.jsonl
    python -P scripts/controls_a1_tm_grid_errors.py summarize rows_0.jsonl rows_1.jsonl rows_2.jsonl k10x110.jsonl \
        --compositions expected/m3_a1_compositions.json --json m3_a1_summary.json

## Expected results (50 complexes)

`expected/m3_a1_summary.json` (per term, family and grid; `expected/m3_a1_compositions.json` holds the element
counts of the complexes). Force RMSE in meV/Å:

| term | grid | points per atom | force RMSE |
|---|---|---:|---:|
| semilocal | learned | 1,371 | 10.4 |
| | same size before training | 1,371 | 517 |
| | standard, 974 points | 974 | 110 |
| | standard, 3,460 points | 3,460 | 22.4 |
| | standard, 7,624 points | 7,624 | 6.5 |
| exchange | learned | 300 | 3.6 |
| | same size before training | 300 | 85.8 |
| | before training, 1,100 points | 1,100 | 14.4 |
| Coulomb | learned | 1,371 | 9.6 |
| | same size before training | 1,371 | 74.6 |
| | standard, 974 points | 974 | 28.6 |
| | standard, 7,624 points | 7,624 | 7.8 |
