# 01 — QUEST excitation energies of the organic model

Results in the paper: Fig. 2c (singlet and triplet TDA excitation energies of the QUEST molecules) and the accuracy
of the fine-tuned model on QUEST.

The closed-shell molecules of the QUEST database made of H, C, N, O and F are computed at their QUEST geometries with
the organic model (`m1_joint_6k`) and with the reference (GPU4PySCF ωB97X-D/def2-SVPD, TDA, grid level 4) in the same
job. Genuine double excitations, fluorescence states and states above the ten lowest reference roots are left out,
which leaves 509 singlets and 370 triplets.

## Inputs

- `inputs/quest_hcnof_singlets_20261010.json`: 109 molecules, 594 singlet states with the theoretical best estimate,
  nature, oscillator strength and the QUEST labels (`scripts/build_quest_manifest.py` from the QUEST database files).
- `inputs/quest_hcnof_triplets_20261011.json`: 103 molecules, 380 triplet states.
- `inputs/singlet_r40_molecules.txt`: molecules that are also run with 40 roots (see below).

## Commands

Reference and model TDA, one job per share of the molecules (`--task k --tasks N`); a cached reference
(`OUTPUT/teacher/*.npz`) is reused:

    source test-suite/common/env.sh
    I=test-suite/01_quest/inputs
    python -m scripts.benchmark_quest_fidelity $M1_CKPT $I/quest_hcnof_singlets_20261010.json \
        --output quest_singlet --roots 10
    python -m scripts.benchmark_quest_fidelity $M1_CKPT $I/quest_hcnof_triplets_20261011.json \
        --output quest_triplet --roots 10 --triplet
    python -m scripts.benchmark_quest_fidelity $M1_CKPT $I/quest_hcnof_singlets_20261010.json \
        --output quest_singlet_r40 --roots 40 --only $(paste -sd, $I/singlet_r40_molecules.txt)

Assignment of the QUEST states to reference roots (point-group characters of the TDA amplitudes, Rydberg character,
energy order within each irreducible representation; CPU) and the tables:

    python scripts/assign_quest_states.py $I/quest_hcnof_singlets_20261010.json quest_singlet singlet.json
    python scripts/assign_quest_states.py $I/quest_hcnof_triplets_20261011.json quest_triplet triplet.json \
        --convention-from singlet.json
    python scripts/assign_quest_states.py $I/quest_hcnof_singlets_20261010.json quest_singlet_r40 r40.json \
        --convention-from singlet.json
    python scripts/summarize_quest_benchmark.py singlet.json --json singlet.summary.json --csv singlet.states.csv
    python scripts/summarize_quest_benchmark.py triplet.json --triplet --json triplet.summary.json --csv triplet.states.csv

The axis convention of each molecule's symmetry labels is recorded in the `convention` column of
`expected/*.states.csv` and can be passed to later assignments with `--convention-from`.

A model root is matched to its assigned reference root when their transition densities overlap by at least 0.5.
Eight assigned states (six singlets, two triplets) have no such match among the model's ten roots, because the
matching model root is its eleventh or twelfth. They are found in runs with more roots, so that every assigned state
is counted:

    python -m scripts.benchmark_quest_fidelity $M1_CKPT $I/quest_hcnof_singlets_20261010.json \
        --output quest_singlet_furan --roots 40 --only furan
    python -m scripts.benchmark_quest_fidelity $M1_CKPT $I/quest_hcnof_triplets_20261011.json \
        --output quest_triplet_more --roots 30 --triplet --only carbon_monoxide,cyclazine
    E=test-suite/01_quest/expected
    python scripts/summarize_quest_more_roots.py $E/singlet_k12.states.csv --states-more $E/singlet_r40.states.csv \
        --rows $E/more_roots/singlet_furan_r40.rows.jsonl --csv $E/singlet_k12.more_roots.csv
    python scripts/summarize_quest_more_roots.py $E/triplet_k12.states.csv \
        --rows $E/more_roots/triplet_co_cyclazine_r30.rows.jsonl --csv $E/triplet_k12.more_roots.csv

The fine-tuned model: the ten-root commands with `M1_MODEL=m1pt_joint` (`expected/m1pt_*`), after sourcing
`test-suite/common/env.sh` again.

## Expected results

Per-state tables (`expected/*.states.csv`), summaries (`expected/*.summary.json`) and the eight states found with
more roots (`expected/*_k12.more_roots.csv`). Model − reference, in eV:

| set | files | states | MAE | RMSE |
|---|---|---|---|---|
| singlets, all assigned states (Fig. 2c) | `singlet_k12.*` | 509 | 0.025 | 0.033 |
| triplets, all assigned states (Fig. 2c) | `triplet_k12.*` | 370 | 0.042 | 0.049 |
| fine-tuned model, singlets (ten-root matches) | `m1pt_singlet_k12.*` | 502 | 0.024 | 0.033 |
| fine-tuned model, triplets (ten-root matches) | `m1pt_triplet_k12.*` | 366 | 0.042 | 0.050 |

Tolerances for a rerun: aggregate RMSE ± 0.002 eV; individual states ± 0.005 eV.
