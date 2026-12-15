# Training labels: per-term labels against the labels of the summed terms (organic model)

Results in the paper: Methods Fig. 7 and the Methods paragraph on operator label partitioning.

The loss of the paper judges each learned term (semilocal, exchange, Coulomb) on its own operator and its
own fixed-density force. Are these per-term labels needed, or do the labels of an ordinary data set suffice: total
energies and forces, with or without the Fock matrix?

## The three trainings

Two controls repeat the training of `m1_joint_6k` (`docs/training.md`: one joint cold start, 1,314 QM9 molecules,
6,000 updates of four molecules, the same architecture, grids, optimizer, schedule, seed and rotation augmentation,
and the label-free overlap term of the exchange grid, weight 0.1). Only the labelled part of the loss differs:

| key | `--loss` | labelled part of the loss |
|---|---|---|
| `m1_joint_6k` | `component` (default) | for each of the three terms, its operator blocks (OO, OV and the lowest 26 virtuals, reference MO basis) and its fixed-density force; no energy |
| `m1ctl_efo` | `total-efo` | the energy, the fixed-density force and the operator blocks of the sum of the three terms |
| `m1ctl_ef` | `total-ef` | the energy and the fixed-density force of the sum of the three terms |

In the controls the three terms are judged only through their sum, so that their errors can cancel. The targets are
the sums of the per-term targets of the QM9 bank, at the reference density (no SCF in the training, as for
`m1_joint_6k`). Every other part of the energy is exact in the runtime, so these are the labels that a data set of
total energies and forces (and Fock matrices) at converged densities provides. Force and operator errors enter with
the units and weights of the paper's loss (50 meV/Å; 0.6 mHa, OO at one tenth of OV); the energy error enters as
0.1 (ΔE / mHa)² / N_atoms. The published model has no energy term.

    R="--components b97,k,jgrid --steps 6000 --warmup 100 --cosine --b97-angular 146 --b97-mode full \
       --cell-saturation 2.2 --k-gram-iterations 64 --b97-shell-plan s0_26 \
       --j-grid-shell-plan heavy0=6,heavy1=26,heavy2=26,heavy3=26,heavy11=26,hydrogen0=26 --reset-core --freeze core \
       --rotation-augment --no-extension --train-ids data/manifests/qm9_m1_train1314.json --k-overlap-weight 0.1"
    python -m scripts.train_qm9_cs $R --loss total-efo --eval-every 200 --output m1ctl_efo
    python -m scripts.train_qm9_cs $R --loss total-ef  --eval-every 200 --output m1ctl_ef

The summed loss is back-propagated one term at a time with the other terms as constants, which gives the gradient of the
joint loss (checked against a single backward pass: relative difference 10⁻⁵ and below). Checkpoints:
`test-suite/checkpoints.json` (`m1ctl_efo`, `m1ctl_ef`).

## Evaluation

Each control is run through the tests of Fig. 2a–c of the paper with its own checkpoint, with the commands and reference data of
those tests:

    M1_MODEL=m1ctl_efo source test-suite/common/env.sh        # or m1ctl_ef

- `00_qm9_test100`: ground state (`check_qm9_cs_linear_runtime`), S₁ and S₂ forces and the averages over
  near-degenerate groups (`compare_qm9_excited_forces`, `analyze_qm9_state_pairs`);
- the vertical cation, anion and triplet of the QM9 test molecules (`scripts/dscf_forces.py gmtkn-model`,
  `summarize`);
- `02_gmtkn55_ipea`: ΔSCF ionization energies and electron affinities (`qm9_cs_open_shell`,
  `summarize_gmtkn55_dscf.py`);
- `01_quest`: singlets and triplets with twelve roots (`benchmark_quest_fidelity`, `assign_quest_states.py`,
  `summarize_quest_benchmark.py`), and the HOMO and LUMO of the 109 molecules (`uvvis_oscillators.py`, no roots).

The outputs are in `expected/total_efo/` and `expected/total_ef/` under the names of the corresponding files of
tests 0–2. `expected/validation_reference_density.json` holds the final validation rows of the three trainings.

    python scripts/plot_paper_figures.py fig_label_controls     # figure; statistics in tex/paper/figures/data/numbers.json

## Expected results

Every statistic is taken over the same structures and states for the three models (`label_set_stats` in
`scripts/plot_paper_figures.py`): an open-shell state counts where the SCF of all three converges (the anion of
`qm9_013231` does not with `m1ctl_efo`), and a QUEST state where all three have a matching root among their twelve
computed roots (501 of 509 singlets, 368 of 370 triplets; no run with more roots was made for the controls).

| statistic | n | `m1_joint_6k` | `m1ctl_efo` | `m1ctl_ef` |
|---|---|---|---|---|
| S₀ force RMSE, QM9 test (meV/Å) | 100 | 12.6 | 13.4 | 31.8 |
| S₁ force RMSE (group averages) | 100 | 24.4 | 23.2 | 57.6 |
| S₂ force RMSE (group averages) | 94 | 29.2 | 30.9 | 62.0 |
| cation force RMSE | 100 | 20.9 | 25.2 | 45.6 |
| anion force RMSE | 99 | 38.5 | 42.6 | 118.1 |
| triplet force RMSE | 100 | 33.4 | 35.4 | 58.8 |
| GMTKN55 ionization energies, molecules, MAE (eV) | 10 | 0.053 | 0.051 | 0.073 |
| GMTKN55 electron affinities, molecules, MAE (eV) | 9 | 0.052 | 0.065 | 0.059 |
| QUEST singlets, MAE (eV) | 501 | 0.025 | 0.024 | 0.032 |
| QUEST triplets, MAE (eV) | 368 | 0.042 | 0.048 | 0.052 |
| QUEST HOMO / LUMO / gap, MAE (eV) | 109 | 0.010 / 0.011 / 0.020 | 0.011 / 0.010 / 0.015 | 0.014 / 0.043 / 0.043 |

Over all 100 anions `m1_joint_6k` has 39.7 meV/Å (Fig. 2b) and `m1ctl_ef` 117.7 meV/Å. The self-consistent Fock
matrix of the QM9 test molecules has OV errors of 0.16, 0.15 and 0.47 mHa.

At the reference density (100 validation molecules, update 6,000; force RMSE in meV/Å, OV block in mHa):

| | `m1_joint_6k` | `m1ctl_efo` | `m1ctl_ef` |
|---|---|---|---|
| force of the sum | 10.5 | 12.3 | 12.3 |
| force of the semilocal / exchange / Coulomb term | 6.9 / 6.2 / 6.6 | 18.9 / 17.2 / 22.0 | 80.4 / 21.8 / 92.1 |
| OV block of the sum | 0.121 | 0.115 | 0.425 |
| OV block of the semilocal / exchange / Coulomb term | 0.034 / 0.102 / 0.064 | 0.146 / 0.115 / 0.184 | 0.419 / 0.129 / 0.416 |

With energies and forces alone, the force of the sum at the reference density is as accurate as with the Fock
matrix (12.3 meV/Å), but the semilocal and Coulomb terms carry force errors of 80 and 92 meV/Å that cancel in the sum,
and the operator of the sum is 3.7 times less accurate. In the SCF the density then moves away from that of the
reference, and the ground-state force error is 31.8 meV/Å. With the Fock matrix of the sum in the loss, the errors of
the terms still cancel in part (17–22 meV/Å per term against 12.3 for the sum), and the self-consistent results are
within 1–2 meV/Å and 0.01 eV of the per-term training in the closed-shell and excited singlet states; the cation
force (25.2 against 20.9 meV/Å), the electron affinities and the triplet excitation energies are less accurate.

The trainings were run once each; the variation between seeds was not measured.
