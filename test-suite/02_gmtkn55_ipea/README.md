# 02 — GMTKN55 ionization energies and electron affinities of the organic model

Results in the paper: Fig. 2a (ΔSCF ionization energies and electron affinities of the G21IP and G21EA subsets), the
errors quoted for the isolated atoms of these subsets, and the forces of their molecular species (Methods).

The reactions of the G21IP and G21EA subsets of GMTKN55 whose species contain only H, C, N, O and F are computed as
differences of self-consistent energies with the organic model (`m1_joint_6k`) in its unrestricted Kohn–Sham runtime
(`scripts/qm9_cs_open_shell.py`) and with the reference (ωB97X-D/def2-SVPD, grid level 4). The model was trained on
closed-shell ground states only.

## Inputs

- `inputs/gmtkn55_ipea_hcnof_20261010.json`: the reactions and their species (`inputs/README.md`), written by

      python scripts/build_gmtkn55_ipea_manifest.py <GMTKN55 v1 checkout> <GMTKN55 v2 checkout> gmtkn55_ipea_hcnof_20261010.json

## Commands

Reference (CPU, five tasks):

    python -m scripts.gmtkn55_ipea_teacher test-suite/02_gmtkn55_ipea/inputs/gmtkn55_ipea_hcnof_20261010.json \
        --basis def2-svpd --output teacher_rows_0.jsonl --task 0 --tasks 5      # ... --task 4

Model (one GPU); the single atoms are run with `--only <species>`:

    source test-suite/common/env.sh
    python -m scripts.qm9_cs_open_shell $M1_CKPT \
        test-suite/02_gmtkn55_ipea/inputs/gmtkn55_ipea_hcnof_20261010.json --output model_rows.jsonl

Summary:

    python scripts/summarize_gmtkn55_dscf.py test-suite/02_gmtkn55_ipea/inputs/gmtkn55_ipea_hcnof_20261010.json \
        --teacher teacher_rows_*.jsonl --model model_rows.jsonl atom_rows.jsonl --json summary_dscf_v1.json

## Expected results

`expected/teacher_rows.jsonl` (reference), `expected/gmtkn55_model_uks_spinfix_rtx3090.jsonl` (model, the 75
molecular species), `expected/gmtkn55_model_uks_atoms_rtx5090.jsonl` (model, the 15 single atoms) and
`expected/summary_dscf_v1.json`. Model − reference, mean absolute deviation:

| reactions | number | kcal/mol | eV |
|---|---|---|---|
| G21IP, molecules | 10 | 1.22 | 0.053 |
| G21EA, molecules | 9 | 1.20 | 0.052 |
| G21IP, isolated atoms (H, C, N, O, F) | 5 | 2.60 | 0.113 |
| G21EA, isolated atoms (C, O, F) | 3 | 2.72 | 0.118 |

Tolerance: reaction energies ± 0.05 kcal/mol between reruns on the same class of GPU.

## Forces of the molecular species

The analytic forces of the 75 species with more than one atom (G21IP 30, G21EA 27, DIPCS10 18; 2–8 atoms) against the
analytic gradients of the reference (CPU PySCF, grid level 4 with grid response), each state started from the
reference's state, without dispersion on either side:

    python -m scripts.dscf_forces gmtkn-teacher test-suite/02_gmtkn55_ipea/inputs/gmtkn55_ipea_hcnof_20261010.json \
        --output force_reference.jsonl --dm-dir densities
    python -m scripts.dscf_forces gmtkn-model $M1_CKPT test-suite/02_gmtkn55_ipea/inputs/gmtkn55_ipea_hcnof_20261010.json \
        --teacher force_reference.jsonl --dm-dir densities --output force_model.jsonl
    python -m scripts.dscf_forces summarize --gmtkn force_model.jsonl --output-dir .

`expected/forces_molecular_species.json` (the `gmtkn55_forces.json` that `summarize` writes), force RMSE pooled over
the components of each group, in meV/Å:

| species | number | force RMSE |
|---|---|---|
| charged or open-shell | 61 | 48.1 |
| of which cations / dications / anions / neutral radicals | 20 / 12 / 9 / 20 | 48.8 / 42.8 / 65.6 / 44.9 |
| neutral closed-shell | 14 | 26.5 |
| all | 75 | 44.0 |

