# 07 — tmQM: the transition-metal model on held-out complexes

Results in the paper: Fig. 2a (vertical ionization potentials, electron affinities and singlet–triplet gaps of tmQM
complexes), Fig. 2b (forces of the ground, oxidized, reduced and triplet states), Fig. 2c (HOMO and LUMO energies),
Fig. 2d (absorption spectra), Fig. 2e (TDA excitation energies by metal), the oscillator-strength statistics of the
Methods, and the effect of the fine-tuning term of the Coulomb grid.

The transition-metal model (`m3_joint_jlevel_w3`) is compared with its reference, B3LYP-D3(BJ)/def2-TZVP (the VWN5
variant, `b3lyp5`; closed-shell singlets, grid level 4), on complexes that were not used in training. The
closed-shell ground states of the reference are from PySCF 2.13.1 or GPU4PySCF 1.8.1 (the same grids), and its TDA
roots and its oxidized, reduced, triplet and broken-symmetry states from GPU4PySCF 1.8.1.

## Data

- tmQM complexes of the 3d metals with H, C, N, O, F, P, S, Cl and Si ligands
  (`data/manifests/tmqm_3d_wave1_20261012.json`); split `data/manifests/tm_wave1_split_labelled_20261014.json`: 1,314
  training and 50 validation complexes; test complexes are never loaded by the trainer.
- `inputs/tm_groundstate50.extxyz` (ground-state forces), `inputs/tm_tda80.extxyz` (TDA excited states) and
  `inputs/tm_dscf42.extxyz` and `inputs/tm_dscf_cu4.extxyz` (ΔSCF energies and forces); see `inputs/README.md`.
- Reference labels: `scripts/generate_tm_teacher_labels.py` (closed-shell ground states) and
  `scripts/generate_tm_transfer_labels.py` (vertical ΔSCF states and TDA roots). The labels of the test and
  validation complexes are deposited with the model files (`tmqm_test_references.tar.zst` of
  `test-suite/checkpoints.json`): unpacked, its directory `teacher_labels` is the `<labels>` of the commands below
  and `transfer_labels` their `<transfer labels>`.

## Commands

The runtime (`scripts/runtime_model.py`) uses the model's learned Coulomb grid, the tabulated free-atom exchange, D3(BJ)
dispersion and an SCF from the free-atom density. Complexes of more than about 42 atoms need more than 24 GB of GPU
memory.

    source test-suite/common/env.sh
    export MLES_FUNCTIONAL=b3lyp5 MLES_ML_J=0 \
        MLES_PAIR_RI_TABLES=$CKPT_DIR/pair_ri_k0_tm19_def2tzvp_b17_f32.pt
    python -m scripts.tm_eval_groundstate $CKPT_DIR/m3_joint_jlevel_w3.pt \
        --free-atoms $CKPT_DIR/free_atoms_tm19_def2tzvp_b3lyp5_p0v1.pt --teacher <labels> \
        --selection data/manifests/tm_test_groundstate_selection_20261014.json --j learned --output ground.json

The other sets use the same checkpoint, free atoms and `--j learned` (`$M3` below): the TDA roots of the test
complexes, the lowest triplets of the validation complexes, the ΔSCF energies from the reference's state, and the
forces of the open-shell states:

    M3="$CKPT_DIR/m3_joint_jlevel_w3.pt --free-atoms $CKPT_DIR/free_atoms_tm19_def2tzvp_b3lyp5_p0v1.pt --j learned"
    python -m scripts.tm_eval_tda $M3 --transfer <transfer labels> --output tda.json
    python -m scripts.tm_eval_tda $M3 --teacher <labels> --set validation --output val.json
    python -m scripts.tm_eval_dscf $M3 --teacher <labels> --transfer <transfer labels> --guess teacher \
        --output dscf.json
    python -m scripts.dscf_forces tm-model $CKPT_DIR/m3_joint_jlevel_w3.pt --transfer <transfer labels> \
        --output forces.jsonl
    # the reduced state of GUYJES, whose SCF stops at a residual of 2.7e-6 in the run above and is left out there
    python -m scripts.dscf_forces tm-model $CKPT_DIR/m3_joint_jlevel_w3.pt --transfer <transfer labels> \
        --only GUYJES:red --scf-tolerance 3e-6 --output forces_guyjes_red.jsonl
    python -m scripts.dscf_forces summarize --tm forces.jsonl,forces_guyjes_red.jsonl --output-dir summary   # later files win

`--shard i/n` splits a set over GPUs, `--max-atoms N` restricts it to complexes of at most N atoms, and every script
resumes from its `--output`. Tables: `scripts/summarize_tm_transfer.py tda|dscf|ground`, `scripts/dscf_forces.py
summarize` and `scripts/compare_tm_uvvis_runs.py`.

## Expected results (`expected/`)

Excited states and orbital energies, model − reference in eV (`w3s_tda_00.json`, 80 test complexes; `w3s_val_00.json`,
validation complexes):

| set | quantity | number | MAE |
|---|---|---|---|
| test | S₁–S₁₀ | 800 | 0.022 |
| test | T₁–T₅ | 400 | 0.028 |
| test | HOMO / LUMO | 80 | 0.012 / 0.015 |
| validation | T₁ | 44 | 0.023 |

Ground state (`w3s_gs_00.json`, `w3s_gs_big_*.json`; 50 test complexes): force RMSE 17.5 meV/Å.

Vertical ΔSCF states from the reference's state (`w3s_dscftg2_00.json`) and their forces
(`dscf_forces/tmprod_*.jsonl`, `dscf_forces/summary/tmqm_forces.json`):

| state | number | energy MAE (eV) | force RMSE (meV/Å) |
|---|---|---|---|
| oxidized | 46 | 0.019 | 18.3 |
| reduced | 37 | 0.011 | 20.8 |
| triplet | 46 | 0.030 | 28.7 |

In the force runs all but one of these states converge below a residual of 10⁻⁶. The SCF of one reduced complex stays
at a residual of 2.5 × 10⁻⁶, and its force is evaluated there (`dscf_forces/guyjes_red/`). The energies come from a
separate run with a threshold of 3 × 10⁻⁵ (`w3s_dscftg2_00.json`), in which 29 of the 129 states stop above 10⁻⁶.

Broken-symmetry states of the 16 test complexes whose reference has a negative lowest triplet (`w3s_dscftg2_00.json`,
`states.bs`; spin-unrestricted SCF with equal numbers of α and β electrons, started from the reference's state; the
energy is relative to the closed-shell state). The model and the reference agree in all 16 on whether the symmetry
breaks. In eight it does not, and the energy difference is zero in both. In the other eight the reference lowers the
energy by 0.13–1.32 eV with ⟨S²⟩ of 0.64–1.01 (model 0.56–1.00), and the model's lowering has an MAE of 0.054 eV
(mean signed error +0.052 eV, largest 0.116 eV); over all 16 the MAE is 0.027 eV.

Absorption spectra of the test complexes (`uvvis_tm_model.jsonl`, `uvvis_compare.json`): for the 78 bright roots
with no other root within 0.1 eV, the median relative deviation of the oscillator strength is 2.5%, and the median
cosine similarity of the spectra is 0.9996.

Before the fine-tuning of the Coulomb grid (`base_s_val_00.json`, `base_s_gs_*.json`), the T₁ MAE of the validation
complexes is 0.056 eV and the ground-state force RMSE 16.4 meV/Å; the fine-tune lowers the T₁ MAE to 0.023 eV at a
cost of 1.1 meV/Å in the ground-state forces.

The validation T₁ statistic covers the 44 of the 50 complexes whose closed-shell reference state is stable (a positive
lowest triplet root). Four of the other six carry a negative root in their labels. The labels of LEXBAU and WORZIP
hold their second to fourth roots: re-solved from the stored orbitals with 1, 3 and 12 roots, the reference has a
lowest root of −0.621 and −0.556 eV (`val_reference_triplets_resolved.json`, GPU4PySCF 1.8.1; the same solve
reproduces the negative root stored for XADXOP):

    python -m scripts.resolve_tm_reference_triplets <labels> resolved.json LEXBAU,WORZIP,XADXOP
    python -m scripts.summarize_tm_validation_triplets expected/base_s_val_00.json expected/w3s_val_00.json \
        resolved.json --output val_triplets_summary.json

With these roots (`val_triplets_summary.json`), the T₁ MAE before and after the fine-tune is:

| complexes | number | before (eV) | after (eV) |
|---|---|---|---|
| stable reference | 44 | 0.056 | 0.023 |
| unstable reference | 6 | 0.115 | 0.110 |
| all | 50 | 0.063 | 0.033 |

Tolerances for a rerun on another GPU: the MAEs above to 0.0002 eV, per-complex force RMSEs to 0.1 meV/Å, and single
roots and orbital energies to 1 meV, except in complexes whose SCF stops close to its threshold (three of the 80
test complexes on an RTX 5090, by up to 5 meV).
