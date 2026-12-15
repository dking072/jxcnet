# The organic model in other basis sets

Results in the paper: Methods Fig. 8 and the Methods paragraph on other basis sets.

Model: the organic model (`m1_joint_6k`), trained at ωB97X-D/def2-SVPD.

The networks read atomic numbers and positions only, so the three point sets of a geometry are the same in every AO
basis. What depends on the basis is everything evaluated on them (densities, products of basis functions, the overlap
fit of the exchange weights) and the exact terms. The checkpoint is run, unchanged, in def2-SVP, def2-SVPD
(the training basis), def2-TZVP and def2-TZVPD and each run is compared with a ωB97X-D reference in the same basis
(GPU4PySCF, grid level 4, SCF 1e-10, five singlet TDA roots). Molecules: 16 of the QM9 test molecules, spread evenly over
the sorted identifiers. The error measures are those of `00_qm9_test100`.

What is adapted to the basis:
- the free-atom densities `P0` (regenerated per basis with the recipe of the def2-SVPD bank; the regenerated def2-SVPD
  bank equals the training bank to 8e-13);
- the free-atom exchange `K[P0]`, by exact integrals in every basis (`MLES_K0_MODE=exact`): the pair-RI tables of the
  runtime exist for def2-SVPD only, and the same treatment in all four bases isolates the learned terms;
- the local one-electron tables (built per basis on the fly).

Nothing else changes: same checkpoint, same point sets, same pair ranges; the dual weights of the exchange chart are
fitted to the overlap of the basis in use at every geometry, as always.

## Commands

    source test-suite/common/env.sh
    GEOM=test-suite/00_qm9_test100/inputs/qm9_test100_geometries.json
    for basis in def2-svp def2-svpd def2-tzvp def2-tzvpd; do
      tag=${basis//-/}
      python -m scripts.generate_fhi_aims_free_atoms --elements 1 6 7 8 9 --basis $basis --xc wb97xd \
          --radial-points 2048 --grid-level 7 --convergence-tolerance 1e-12 \
          --output free_atoms_hcnof_${tag}_wb97xd_r2048.pt
      python -m scripts.controls_m1_basis_transfer teacher --basis $basis --geometries $GEOM --molecules 16 \
          --output teacher_$tag
      python -m scripts.controls_m1_basis_transfer model $M1_CKPT --basis $basis --k0 exact --teacher teacher_$tag \
          --free-atoms free_atoms_hcnof_${tag}_wb97xd_r2048.pt --output model_${tag}_exact.json
      python -m scripts.controls_m1_basis_transfer terms $M1_CKPT --basis $basis --teacher teacher_$tag \
          --molecules 8 --free-atoms free_atoms_hcnof_${tag}_wb97xd_r2048.pt --output terms_$tag.json
    done
    # the tabulated free-atom exchange of the runtime, training basis only
    python -m scripts.controls_m1_basis_transfer model $M1_CKPT --basis def2-svpd --k0 pair_ri \
        --teacher teacher_def2svpd --free-atoms free_atoms_hcnof_def2svpd_wb97xd_r2048.pt \
        --output model_def2svpd_pair_ri.json
    python -m scripts.controls_m1_basis_transfer summary model_*.json terms_*.json --output basis_transfer_m1.json
    python scripts/plot_paper_figures.py fig6          # reads tex/paper/figures/data/basis_transfer_m1.json

Expected:
`expected/basis_transfer_m1.json` (the summary; also `tex/paper/figures/data/basis_transfer_m1.json`).

## Expected results

Self-consistent runs, 16 molecules (forces: RMSE over components; Fock blocks: RMS over molecules, reference orbitals;
roots: the five lowest singlets with no other reference root within 0.1 eV):

| basis | AOs (mean) | S0 force (meV/Å) | Fock OV / OO / VV (mHa) | HOMO / LUMO mean (eV) | HOMO / LUMO RMS (eV) | gap RMS (eV) | S1 RMS (eV) | roots RMS (eV) / states |
|---|---|---|---|---|---|---|---|---|
| def2-SVP | 162 | 15.5 | 0.105 / 0.122 / 0.198 | -0.012 / +0.002 | 0.012 / 0.005 | 0.015 | 0.024 | 0.027 / 56 |
| def2-SVPD (training) | 243 | 12.0 | 0.125 / 0.109 / 0.090 | -0.008 / -0.004 | 0.009 / 0.006 | 0.008 | 0.015 | 0.019 / 54 |
| def2-TZVP | 314 | 55.2 | 0.607 / 0.624 / 0.300 | -0.032 / +0.019 | 0.038 / 0.022 | 0.056 | 0.030 | 0.029 / 58 |
| def2-TZVPD | 395 | 79.2 | 0.637 / 0.630 / 1.256 | -0.039 / +0.080 | 0.044 / 0.085 | 0.126 | 0.070 | 0.077 / 54 |
| def2-SVPD, pair-RI `K[P0]` | 243 | 12.1 | 0.159 / 0.108 / 0.124 | -0.008 / -0.006 | 0.009 / 0.008 | 0.007 | 0.015 | 0.019 / 54 |

Operator error of each learned term at the reference density, OV and lowest-26 VV blocks (mHa; 8 of the 16
molecules), and the relative error of the exchange chart's overlap fit, ‖Σ_p a_p c_p c_pᵀ − S‖ / ‖S‖:

| basis | semilocal OV / VV | Coulomb OV / VV | exchange OV / VV | sum OV / VV | chart overlap fit |
|---|---|---|---|---|---|
| def2-SVP | 0.042 / 0.050 | 0.054 / 0.236 | 0.076 / 0.081 | 0.096 / 0.205 | 0.34% |
| def2-SVPD (training) | 0.036 / 0.034 | 0.064 / 0.096 | 0.089 / 0.055 | 0.111 / 0.095 | 0.30% |
| def2-TZVP | 0.319 / 0.082 | 0.111 / 0.225 | 0.492 / 0.202 | 0.598 / 0.237 | 1.88% |
| def2-TZVPD | 0.283 / 0.096 | 0.199 / 1.433 | 0.511 / 0.144 | 0.614 / 1.407 | 1.44% |

A model for another basis set has to be trained in it.
