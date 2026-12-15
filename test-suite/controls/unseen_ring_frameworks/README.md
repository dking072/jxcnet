# Generalization of the organic model to unseen ring frameworks

Results in the paper: the ground-state force error on QM9 molecules whose ring frameworks are absent from the pool of
training molecules.

`inputs/qm9_scaffold_novel_frames.json` holds 97 QM9 molecules whose element-labelled and generic frameworks both
occur nowhere in the pool of training molecules, one per generic framework and without point-group symmetry, as in
training (`inputs/qm9_scaffold_novel_frames.meta.json` lists their identifiers and frameworks).

## Commands

Selection (CPU; needs `gdb9.sdf` of QM9):

    python -m scripts.select_qm9_scaffold_novel gdb9.sdf --count 100 --output qm9_scaffold_novel_frames.json

Model and reference (one GPU):

    source test-suite/common/env.sh
    python -m scripts.organics_force_audit run $M1_CKPT \
        test-suite/controls/unseen_ring_frameworks/inputs/qm9_scaffold_novel_frames.json \
        --output audit.jsonl --roots 3
    python -m scripts.organics_force_audit summarize audit.jsonl
    python scripts/analyze_e1_scaffold_novel.py audit.jsonl \
        test-suite/controls/unseen_ring_frameworks/inputs/qm9_scaffold_novel_frames.meta.json e1_novel.json

## Expected results

`expected/e1_scaffold_novel_audit_rtx5090.jsonl` (the rows of the model and of the reference) and
`expected/e1_scaffold_novel_rtx5090.json` (the analysis; bootstrap over molecules).

| set | molecules | ground-state force RMSE (meV/Å), with 95% interval |
|---|---|---|
| unseen ring frameworks | 97 | 16.4 [14.6, 19.1] |
| QM9 test molecules (`00_qm9_test100/`) | 100 | 12.6 [12.1, 13.2] |
