# Reference labels and training

All three models are trained the same way: each learned component (semilocal quadrature, exchange chart, J grid) is
fitted at the reference's converged density against **its own exact counterpart**, namely the component's Fock-operator
blocks in the reference's canonical orbitals (occupied–virtual, virtual–virtual and, with a smaller weight,
occupied–occupied) and its fixed-density force. The total energy is never a target. So the labels are not only
energies and forces. They are reference records with the converged density and orbitals, plus the exact component
operators and forces evaluated at that density.

The checkpoints of the organic and transition-metal models record the arguments of their training runs
(`torch.load(path)["args"]`); the two files of the water model hold only `controller_state`, `rule` and `step`. The
recipes below are the arguments of the runs. Paths are placeholders: `$BANK` is a directory of reference records, `$OUT`
a run directory.

The training labels are not part of the repository; the scripts below generate them.

## Organic model: ωB97X-D/def2-SVPD, QM9

**Data.** `m1_joint_6k` is trained on 1,314 QM9 molecules (`data/manifests/qm9_m1_train1314.json`, a subset of the
2,092-molecule training cohort; QM9 is CC0), with 100 validation and 100 test molecules. The geometries and split are
in `data/third_party/qm9/`. The pool of candidate molecules is
`data/manifests/qm9_wb97xd_def2svpd_3000_20260925.json`.

**Labels.**

| step | script | job |
|---|---|---|
| selection manifests, cohort and split | `scripts/prepare_qm9_wb97xd_manifest.py`, `scripts/prepare_qm9_nonsymmetric_cohort.py` | CPU |
| reference records: SCF, density, orbitals, fixed-P component forces (PySCF, grid level 4, CHG dispersion) | `scripts/generate_qm9_wb97xd_bank.py` | CPU |
| exact reference components of the free-atom density P₀ (exchange K₀, semilocal, Coulomb J₀) | `scripts/generate_qm9_{k0,sl0,j0}_reference_bank.py` | GPU |
| free-atom densities P₀ (H, C, N, O, F) | `scripts/generate_fhi_aims_free_atoms.py` | CPU |
| pair-RI K₀ tables (integral-free reference exchange at run time) | `scripts/build_pair_ri_k0_tables.py` | CPU/GPU |

**Training: one joint cold start (`m1_joint_6k`).** The trunk, the B97 grid heads, the exchange-chart heads and the
J-grid heads start from their initial values and train together in one run of `scripts/train_qm9_cs.py`: 6,000
updates, batch 4, AdamW, 100 warm-up updates and a cosine schedule, gradient clip 100, one random rigid rotation per
molecule, seed 20261007. It takes about 6.5 h on one GPU.

    python scripts/train_qm9_cs.py --output $OUT --components b97,k,jgrid --steps 6000 --warmup 100 --cosine \
        --b97-angular 146 --b97-mode full --cell-saturation 2.2 --k-gram-iterations 64 --b97-shell-plan s0_26 \
        --j-grid-shell-plan heavy0=6,heavy1=26,heavy2=26,heavy3=26,heavy11=26,hydrogen0=26 \
        --reset-core --freeze core --rotation-augment --no-extension \
        --train-ids data/manifests/qm9_m1_train1314.json --k-overlap-weight 0.1

- **Grids.** B97: 12 radial shells on C/N/O/F and 5 on H, 146 directions, the innermost shell on 26 (`s0_26`). Exchange
  chart: 6 shells on 50 directions (300 points per atom). J grid: the B97 template with the shell subsets of
  `--j-grid-shell-plan`.
- **Radii.** Each head predicts, for every atom and direction, a log-scale and a monotonic rational-quadratic
  spline (8 bins: bin heights and knot slopes) that deform the Treutler–Ahlrichs radii. The radii are then limited at
  the boundary with neighbouring atoms (`--cell-saturation 2.2`, `cell_saturated_radii` in
  `model/pbe_operator/hub_spoke_grid.py`): r → r / (1 + (r/L)²)^½ with L = 2.2 times the distance along the direction
  to the boundary of the atom's Becke cell, and the weights carry the Jacobian. This step has no parameter.
- **Charges of the J grid.** The Coulomb energy of P − P₀ sees the charges of P − P₀ − diag(c), with
  c_μ = [(P − P₀)(S_J − S)]_μμ / (S_J)_μμ and S_J the overlap integrated on the J grid, so that the charges sum to
  Tr[S(P − P₀)] exactly (`GaussianCellJ(charge="ao")` in `scripts/qm9_gaussian_cell_j.py`, in training and at run
  time).
- **Exchange weights.** The chart's point weights are the overlap duals alone: the fit of the AO overlap,
  S ≈ Σ_p a_p c_p c_pᵀ over the chart rows c_p (64 product-Gram iterations). The dualizer is the identity
  (`--reset-core --freeze core`): no learned transformation of the chart follows the fit.
- **Loss.** Each component has its own exact target at the reference density: the Fock-operator blocks in the reference's
  canonical orbitals and the fixed-density force of the B97 integrand, of the exchange of P − P₀ and of the Coulomb
  energy of P − P₀ (J grid; its gradient does not reach the trunk). The exchange loss has one more term that needs no
  label: 0.1 times the mean square of Xᵀ(Σ_p a_p c_p c_pᵀ − S)X divided by (5·10⁻³)², where X = S^(−1/2)
  orthonormalises the AO basis (`--k-overlap-weight 0.1`, `ColdComponentBoundary.k_overlap_residual`). It is the error
  with which the chart reproduces the orthonormality of any orthonormal orbital set of the basis, occupied or virtual.
  The blocks enter as mean squares in units of 0.6 mHa with weights 1 (occupied–virtual, all virtual orbitals), 1
  (virtual–virtual, the 26 lowest virtual orbitals only) and 0.1 (occupied–occupied), and the force in units of
  50 meV/Å (`teacher_errors` and `teacher_loss` in `scripts/qm9_cs_contract.py`). Learning rates: 10⁻⁴ for the trunk
  and the J-grid heads, 2·10⁻⁴ for the B97 and exchange heads.
- **Result.** One file holds the trunk, the three head sets and the J grid; the runtime reads the J grid from the
  same file (`M1_MODEL=m1_joint_6k` in `test-suite/common/env.sh`).
- **Label controls.** `--loss total-efo` and `--loss total-ef` replace the per-term targets by those of the sum of
  the three terms: its energy, fixed-density force and operator blocks, or its energy and force alone (energy weight
  `--ef-energy-weight`, default 0.1). With the arguments above they give the checkpoints `m1ctl_efo` and `m1ctl_ef`
  of `test-suite/controls/label_sets/` (Methods Fig. 7).

**Proton-transfer fine-tune.** The 668 proton-transfer frames of 38 molecules are in
`data/third_party/m1_pt_frames/`. The molecules come from `scripts/build_pt_pilot.py` and
`scripts/build_pt_pilot_manifest.py`, and the four QM9 label generators above produce their labels.
From `m1_joint_6k` (800 updates of batch 4, warm-up 50, cosine schedule, rotation augmentation, 40% of each batch
from the proton-transfer frames and the rest from the model's own 1,314 training molecules,
`--train-ids data/manifests/qm9_m1_train1314.json --extra-fraction 0.4 --seed 20261011`; two GPUs):
- the fine-tuned model (`m1pt_joint`, tests 03 and 04): `train_qm9_cs.py --components b97,k,jgrid
  --freeze core --lr-trunk 2e-5 --lr-b97 1e-4 --lr-k 2e-5 --lr-jgrid 2e-5 --k-overlap-weight 0.1 --thc-pair-cutoff 12
  --init-from $CKPT_DIR/m1_joint_6k.pt` with `QM9_EXTRA_ROOT=<PT bank>` and the J-grid shell plan of the base model.
  The J-grid heads share the trunk, so they train with it; the run's best checkpoint is a complete joint-format file.
The exact commands are the `training` entries of `test-suite/checkpoints.json`.

## Water model: PBEh(40)-rVV10/DZVP-GTH, liquid water

**Reference.** The functional of Díaz Mirón *et al.* is 0.6 PBE exchange plus 0.4 exact exchange with a 6 Å truncated
Coulomb kernel, PBE correlation and rVV10, with UZH GTH-PBE0 pseudopotentials and a Γ point. The training labels come
from our GPU implementation of the exact components:

- GPU4PySCF multigrid for the semilocal and Hartree terms;
- FFT truncated-Coulomb exchange (`scripts/periodic_truncated_exx.py`);
- CP2K's rVV10 kernel table (`scripts/periodic_rvv10_cp2k.py`).

CP2K 8.1 at 900 Ry without density smoothing (`scripts/cp2k_pbeh40_teacher.py`) reproduces these labels to 2.5 meV/Å
and is the reference for dynamics.

**Data.** The W64 geometry bank is `data/third_party/w64_water_m2/` (327 training, 32 validation and 14 test frames;
the test frames are listed in `configs/m2_joint_exclude.txt` and never loaded).

| step | script | job |
|---|---|---|
| geometry bank and task maps | `scripts/build_hydrated_electron_geometries.py`, `scripts/make_hydrated_electron_task_maps.py` | CPU |
| self-consistent records with exact component targets | `scripts/generate_periodic_pbeh40_rvv10_record.py` | GPU (≥ 80 GB) |
| validation | `scripts/validate_pbeh40_rvv10_record.py`, `scripts/validate_pbeh40_rvv10_components.py`, `scripts/compare_cp2k_pbeh40_record.py` | CPU / CP2K |
| periodic pair-RI K₀ tables (`m2_k0_tables`) | `scripts/build_periodic_pair_ri_k0_tables.py` | GPU, seconds |
| slim records for the trainer | `scripts/export_pbeh40_joint_slim.py` | CPU |

**Training** (`scripts/train_w64_joint_grid.py`; one GPU, about 4,000 updates). The
start is cold: a random shared trunk with both head sets (semilocal grid 12/5 shells × 146 directions with the inner
3/1 removed, 827 points per atom; exchange chart 8/4 × 50 with the inner 2/1 removed, 200 points per atom). The run used:

    python -m scripts.train_w64_joint_grid --output $OUT --records <slim W64 records> \
        --exclude configs/m2_joint_exclude.txt --tables <periodic pair-RI K0 tables> \
        --architecture-config test-suite/common/inputs/m2_architecture_w64-qualify-o16-h8-a110.json \
        --trunk-from x --loss m2oo --lr-trunk 1e-4 --lr-xc 2e-4 --lr-x 2e-4 --warmup 100 --steps 4000 --eval-every 200

`--loss m2oo` combines the force, OV and VV terms with the occupied–occupied block at 0.1 times the OV weight. The VV
block is that of the valence virtual orbitals and enters the semilocal term only. Each update uses one configuration,
and the configurations are not rotated. The run
writes the two runtime checkpoints `best_xc.pt` (`m2c2oo_xc`) and `best_x.pt` (`m2c2oo_x`). Their trunks are bitwise
identical, and the runtime evaluates the trunk once. The accuracy on held-out configurations is in
`test-suite/controls/water_model_accuracy/`.

## Transition-metal model: B3LYP-D3(BJ)/def2-TZVP, tmQM

**Data.** The candidate pool is 4,000 tmQM complexes of the 3d metals with H, C, N, O, F, P, S, Cl and Si ligands
(`data/manifests/tmqm_3d_wave1_20261012.json`). The split holds the 1,460 labelled complexes
(`data/manifests/tm_wave1_split_labelled_20261014.json`, `scripts/build_tm_split_labelled.py`): 1,314 train, 50
validation, and every other complex as test. The training and validation geometries are in
`data/third_party/tmqm/`.

| step | script |
|---|---|
| manifest and split | `scripts/build_tmqm_manifest.py`, `scripts/build_tm_split.py`, `scripts/build_tm_split_labelled.py` |
| reference labels: B3LYP5 (spelled out: 0.2 HF + 0.08 Slater + 0.72 B88, 0.81 LYP + 0.19 VWN5) + D3(BJ), def2-TZVP, closed-shell singlets, grid level 4; `--backend cpu` (PySCF 2.13.1; 879 of the 1,314 training complexes) or `--backend gpu` (GPU4PySCF 1.8.1; 435), with the same grids | `scripts/generate_tm_teacher_labels.py` |
| component reference bank: exact J and K of P and of P − P₀ in the canonical reference orbitals | `scripts/generate_tm_reference_bank.py` |
| free-atom P₀ for 19 elements (Sc–Cr 4s¹3dⁿ⁺¹, Mn–Ni 4s⁰3dⁿ⁺², Cu 4s¹3d¹⁰, Zn 4s²3d¹⁰) | `scripts/generate_fhi_aims_free_atoms.py --configurations` |
| pair-RI K₀ tables | `scripts/build_pair_ri_k0_tables.py --basis def2-tzvp …` |

**Training: one joint cold start, then a fine-tune of the Coulomb grid (`m3_joint_jlevel_w3`).** As for the organic model, the trunk, the B97 grid
heads, the exchange-chart heads and the J-grid heads start from their initial values and train together in one run of
`scripts/train_tm_cs.py`: 6,000 updates, batch 4, cosine schedule, one random rigid rotation per complex, the J grid
from the first update.

    python scripts/train_tm_cs.py --output $OUT --bank <reference bank> --free-atoms <free atoms> \
        --teacher <labels>/wave1 --teacher <labels>/wave1_cpu --split data/manifests/tm_wave1_split_labelled_20261014.json \
        --components b97,k,j --steps 6000 --batch 4 --eval-every 250 --eval-limit 50 --b97-angular 146 \
        --heavy-shells 12 --hydrogen-shells 5 --k-shells 6 --k-angular 50 --k-identity --bounded --b97-local \
        --b97-ao-dtype float32 --becke-dtype float32 --rotation-augment --cosine --resume-replay \
        --k-overlap-weight 0.1

- **Exchange weights.** As in the organic model: the chart's point weights are the overlap duals alone, with the identity dualizer
  (`--k-identity`), and the exchange loss carries the label-free overlap term at weight 0.1.
- **Loss.** Each component has its own exact target at the reference density (operator blocks in the reference's canonical
  orbitals and the fixed-density forces), from closed-shell ground-state labels only.
- **J-level fine-tune.** The J-grid heads of the update-6,000 checkpoint (`last.pt`) are fine-tuned for 600 updates
  with the trunk, the semilocal heads and the exchange heads frozen. The loss is the J loss (fixed-density J force and
  operator blocks) plus a first-order term for the orbital levels within 3 eV of the gap at weight 3, which removes
  the LUMO and triplet bias of the base (validation LUMO +0.027 → −0.008 eV mean, T₁ MAE 0.056 → 0.023 eV). Same data
  and grid options as above:

        python scripts/train_tm_cs.py --output $OUT_J <data and grid options as above> \
            --init-from $OUT/last.pt --components j --lr-trunk 0 --lr-b97 0 --lr-k 0 --lr-core 0 \
            --lr-jgrid 5e-5 --warmup 20 --cosine --steps 600 --eval-every 150 --j-level-weight 3
        python scripts/build_m3_jlevel_checkpoint.py $OUT_J/last.pt --base $OUT/last.pt \
            --base-sha256 0288e8eb22a555b4df9286eed31a99e9292f674df9c7c429086b8de0d01f7da7 --output m3_joint_jlevel_w3.pt

  The second command checks the base's SHA-256 and that the frozen parts are unchanged, then replaces the J-grid
  heads (rebuilt from the run files, it reproduces every tensor of `m3_joint_jlevel_w3`). No second-derivative
  (kernel) target is used.

## Data that are not in the repository

The reference labels are tens of gigabytes and are not in the repository. The generators, manifests and
splits above reproduce them.
