# The organic model on larger molecules

Results in the paper: the ground-state force errors of four molecules of 113–196 atoms and of molecules of 38–122
atoms (Results and the Methods paragraph on the QM9 data).

The organic model (`m1_joint_6k`), trained on QM9 molecules of at most nine heavy atoms, is compared with the
reference (GPU4PySCF ωB97X-D/def2-SVPD, grid level 4) at RDKit ETKDG + MMFF geometries
(`scripts/build_large_molecule_geometries.py`).

## Inputs

`inputs/large_molecules_benchmark.json`: `{id: {numbers, positions_ang, smiles, teacher}}` for paclitaxel,
erythromycin, Ala₁₆ and cyclosporin A, with the reference's total energy, forces (Ha/Å) and HOMO and LUMO energies.
The model run reads the full reference records (densities and orbitals), which are regenerated with

    python -m scripts.generate_large_wb97xd_reference geometries.json --output large_ref   # one GPU

## Commands (one GPU with at least 24 GB)

    source test-suite/common/env.sh
    python -m scripts.check_qm9_cs_linear_runtime $M1_CKPT --teacher-dir large_ref/records \
        --molecules 4 --modes linear --output large_molecules_m1.json

The molecules of 38–122 atoms are run in the same way (`--molecules 8`).

## Expected results

`expected/large_molecules_m1.json`:

| molecule | atoms | force RMSE (meV/Å) |
|---|---|---|
| paclitaxel | 113 | 43.6 |
| erythromycin | 118 | 48.7 |
| Ala₁₆ | 172 | 37.5 |
| cyclosporin A | 196 | 44.2 |

`expected/mid_size_molecules_m1.json`:

| molecule | atoms | force RMSE (meV/Å) |
|---|---|---|
| dodecane | 38 | 16.5 |
| tetracosane | 74 | 13.7 |
| tetracontane | 122 | 13.3 |
| Ala₄ | 52 | 15.8 |
| Ala₈ | 92 | 16.1 |
| cholesterol | 74 | 24.0 |
| β-carotene | 96 | 19.6 |
| atorvastatin | 76 | 26.3 |
