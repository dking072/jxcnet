# 00 — QM9 test set: ground- and excited-state forces of the organic model

Results in the paper: Fig. 2b (S₀, S₁ and S₂ forces of the QM9 test molecules), the Methods paragraph on forces of
near-degenerate states, and the accuracy of the fine-tuned model on QM9.

The 100 held-out QM9 test molecules (`data/manifests/qm9_wb97xd_def2svpd_c1_2092_100_100_20260927.json`, field
`selected_ids.test`) are evaluated with the organic model (`m1_joint_6k`) against ωB97X-D/def2-SVPD (grid level 4; PySCF for
the ground state, GPU4PySCF for the excited states) at the default settings of `test-suite/common/env.sh`.

## Inputs

- `inputs/qm9_test100_geometries.json`: `{config_id: {numbers, positions_ang, teacher_energy_total_ha}}`, the
  geometries (Å) of the 100 molecules.

## Reference calculations

The reference records of this test are deposited with the model files (`qm9_test_references.tar.zst` of
`test-suite/checkpoints.json`): unpacked, its directories `teacher_bank/records`, `tda_reference`, `teacher_s3` and
`teacher_s5` are the ones the commands below write and read. To regenerate them:

Ground state (energies, forces, densities and orbitals; PySCF on the CPU, 2–20 minutes per molecule on four threads,
about 15 hours for the 100 molecules in one process):

    python -m scripts.generate_qm9_wb97xd_bank --manifest data/manifests/qm9_wb97xd_def2svpd_3000_20260925.json \
        --config-ids $(python -c "import json;print(' '.join(json.load(open('test-suite/00_qm9_test100/inputs/qm9_test100_geometries.json'))))") \
        --num-shards 1 --output teacher_bank

Excited states (five TDA roots, analytic S₁ and S₂ gradients, grid level 4):

    python -m scripts.generate_qm9_tda_force_reference test-suite/00_qm9_test100/inputs/qm9_test100_geometries.json \
        --output tda_reference --states 1 2 --roots 5 --grid-level 4

`expected/teacher_tda_roots_ev.json` lists the five reference roots of each molecule (eV).

## Model calculations (one GPU)

    source test-suite/common/env.sh
    python -m scripts.check_qm9_cs_linear_runtime $M1_CKPT --teacher-dir teacher_bank/records \
        --molecules 100 --modes linear --output m1_qm9_test100_ground.json
    python -m scripts.compare_qm9_excited_forces $M1_CKPT tda_reference --linear \
        --states 1 2 --teacher-dir teacher_bank/records --output m1_qm9_test100_excited.json

The fine-tuned model: the same two commands with `M1_MODEL=m1pt_joint` (`expected/m1pt_*`); source
`test-suite/common/env.sh` again after changing `M1_MODEL`, since it sets the model's J grid when it is sourced.

The model step takes its molecules from the reference directory and always solves five roots, so it has neither
`--roots` nor `--only`; `--teacher-dir` points it at the ground-state records (without it, it looks for the training
banks under `datasets/`, which are not distributed).

The ground-state run reports, per molecule, the S₀ force error, the errors of the Fock-matrix blocks in the
reference's canonical orbitals, and the HOMO and LUMO errors. The excited-state run reports, per state, the error of
the root and of the total force.

## Forces of near-degenerate states

Where roots lie close together, the force of a single adiabatic state depends on how the states mix, which a small
gap error changes; the force averaged over the cluster of near-degenerate states does not. Clusters are consecutive
reference roots less than 0.2 eV apart.

    python -m scripts.generate_qm9_tda_force_reference test-suite/00_qm9_test100/inputs/qm9_test100_geometries.json \
        --output teacher_s3 --states 1 2 3 --roots 5 --grid-level 4
    python -m scripts.compare_qm9_excited_forces $M1_CKPT teacher_s3 --linear --states 1 2 3 \
        --teacher-dir teacher_bank/records --save-forces forces_s3 --output model_s3.json
    # S1-S5 of the 19 molecules whose S2 cluster reaches S4
    python -m scripts.generate_qm9_tda_force_reference test-suite/00_qm9_test100/inputs/qm9_test100_geometries.json \
        --output teacher_s5 --states 1 2 3 4 5 --roots 6 --grid-level 4 \
        --only qm9_005520 qm9_005539 qm9_011712 qm9_015283 qm9_017706 qm9_041542 qm9_048193 qm9_053598 \
               qm9_053664 qm9_056909 qm9_078822 qm9_080188 qm9_091755 qm9_099426 qm9_100694 qm9_105452 \
               qm9_109802 qm9_123161 qm9_132007
    python -m scripts.compare_qm9_excited_forces $M1_CKPT teacher_s5 --linear --states 1 2 3 4 5 \
        --teacher-dir teacher_bank/records --save-forces forces_s5 --output model_s5.json
    python -m scripts.analyze_qm9_state_pairs model_s3.json model_s5.json --forces forces_s3 forces_s5 \
        --output m1_qm9_test100_state_clusters.json

## Expected results

Force RMSEs pool all atoms and components (`expected/m1_qm9_test100_{ground,excited}.json`,
`expected/m1pt_qm9_test100_{ground,excited}.json`).

| QM9 test molecules | organic model | fine-tuned model |
|---|---|---|
| S₀ force RMSE (meV/Å) | 12.62 | 11.13 |
| occupied–virtual / occupied–occupied Fock error (mHa) | 0.167 / 0.108 | 0.161 / 0.101 |
| S₁ force RMSE, 93 states with no root within 0.1 eV (meV/Å) | 24.43 | 23.08 |
| S₁ root error, RMS (eV) | 0.0229 | 0.0234 |

Forces of the oxidized, reduced and triplet states (Fig. 2b; `tex/paper/figures/data/dscf_forces_qm9.json`):
20.9, 39.7 and 33.4 meV/Å over the 100 molecules. The SCF of two anions (`qm9_096369`, `qm9_123161`) stops at
residuals of 8.0 × 10⁻⁶ and 1.6 × 10⁻⁵ after 200 iterations, and their forces are evaluated there; every other state
reaches 10⁻⁶.

Near-degenerate states (`expected/m1_qm9_test100_state_clusters.json`; total-force RMSE in meV/Å, number of molecules
in parentheses):

| | no root within 0.2 eV | in a cluster: force of the state | in a cluster: cluster-averaged force |
|---|---|---|---|
| S₁ | 24.0 (83) | 291.7 (17) | 26.3 |
| S₂ | 27.6 (48) | 207.3 (46) | 30.8 |

Six S₂ clusters reach S₆ and are not included. With the cluster-averaged force where a state lies in a cluster, the
RMSEs are 24.4 meV/Å for S₁ and 29.2 meV/Å for S₂ (Fig. 2b).

Tolerances for a rerun on another GPU: S₀ RMSE ± 0.1 meV/Å, S₁ and S₂ RMSE ± 0.5 meV/Å, roots ± 0.5 meV.
