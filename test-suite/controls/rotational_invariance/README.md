# Rotational invariance of the organic model

Results in the paper: the Methods paragraph on the evaluation of rotational invariance (variation of the forces of
the organic model under rotation, compared with the reference at grid level 4).

The angular points of every grid lie on Lebedev directions that are fixed in the laboratory frame, so rotational
invariance holds only approximately. Thirty QM9 test molecules (`inputs/m1_c1_qm9test30.json`) are computed in the
identity frame and in 24 rotated frames, with the organic model (`m1_joint_6k`) and with the reference (grid level
4), and the forces are rotated back.

## Commands

    source test-suite/common/env.sh
    I=test-suite/controls/rotational_invariance/inputs
    python -m scripts.controls_c1_invariance model $M1_CKPT --molecules $I/m1_c1_qm9test30.json --output model_qm9.jsonl
    python -m scripts.controls_c1_invariance teacher --molecules $I/m1_c1_qm9test30.json --level 4 --output teacher4_qm9.jsonl
    python scripts/controls_m1_figures.py c1 model_qm9.jsonl --teacher level4=teacher4_qm9.jsonl --json c1.json

## Expected results

`expected/c1_qm9.json` (per molecule: the spread of the model and of the reference over the rotations). Medians over
the 30 molecules of the standard deviation over the identity frame and the 24 rotations:

| quantity | organic model | reference, grid level 4 |
|---|---|---|
| force (meV/Å) | 7.8 | 0.38 |
| total energy (mHa) | 0.134 | 0.0024 |
