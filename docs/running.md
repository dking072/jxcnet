# Running the models

Run everything from the repository root after

    export CKPT_DIR=/path/to/checkpoints        # the files of test-suite/checkpoints.json
    source test-suite/common/env.sh

`common/env.sh` puts the repository and the Equiformer trunk on `PYTHONPATH`. It also sets the runtime defaults of the organic model: the
learned Coulomb grid (`MLES_J_GRID`), the memory chunking of the trunk, and per-job compile caches.
`M1_MODEL` selects the checkpoint of the organic model before sourcing (default `m1_joint_6k`; `m1pt_joint` for the
fine-tuned model): the script exports its path as `M1_CKPT`.

## The organic and transition-metal models: molecules

`scripts/molecular_calculator.py` is a thin interface to the molecular runtime. It runs the SCF, singlet TDA roots and
analytic forces of the ground state and of any root:

    python -m scripts.molecular_calculator $CKPT_DIR/m1_joint_6k.pt molecule.xyz --roots 5 --forces 0 1 \
        --output result.json          # S0 energy, five TDA roots, S0 and S1 forces
    python -m scripts.molecular_calculator $CKPT_DIR/m3_joint_jlevel_w3.pt complex.xyz --charge 0 --roots 10

The same from Python, or as an ASE calculator:

```python
from ase.io import read
from scripts.molecular_calculator import MolecularModel

model = MolecularModel("m1_joint_6k.pt")                   # or m3_joint_jlevel_w3.pt
atoms = read("molecule.xyz")
out = model.compute(atoms.numbers, atoms.positions, roots=5, force_states=(0, 1))
out["energy_ha"], out["excitation_energies_ev"], out["forces_ha_per_ang"][1]

atoms.calc = model.ase_calculator(state=1)                  # S1 surface: eV and eV/Å
```

What happens underneath (the path every test uses):

| step | code |
|---|---|
| load a checkpoint with its runtime settings (functional, basis, free atoms, tables, numerics per model) | `scripts/runtime_model.py: load_runtime_model` |
| one geometry: learned grids from the trunk, one-electron and free-atom terms, F(P) | `scripts/qm9_cs_runtime.py: GeometryContext` |
| SCF | `GeometryContext.scf` (dense linear algebra, smooth near-null metric: `scripts/smooth_metric.py`) |
| TDA singlets and triplets | `scripts/qm9_cs_tda.py: QM9TDA` |
| analytic ground and excited-state forces (Z-vector, Lagrangian) | `scripts/qm9_cs_excited_force.py: ground_and_excited_forces` |
| open shells (UKS; ΔSCF ionization, electron attachment, triplets) | `scripts/qm9_cs_open_shell.py` |

**Dynamics.** Curvature-driven surface hopping (with fewest-switches hopping and energy-based decoherence) of
molecules uses `scripts/nonadiabatic_ktsh.py`. Its commands are in
`test-suite/04_nonadiabatic/README.md`, and constant-energy dynamics is in `test-suite/controls/energy_conservation_organic/`. S₁-relaxed
scans and optimizations use `scripts/espt_methyl_salicylate.py` (test 03).

**Memory.** Evaluations over many molecules in one process keep per-composition caches;
`scripts.runtime_model.release_compositions()` drops them between molecules. Complexes of more than about 88 atoms
need more than 32 GB of GPU memory for the force.

**Scope.** The organic model is for closed-shell molecules of H, C, N, O and F near equilibrium; it is trained on QM9
molecules of at most nine heavy atoms and tested up to 196 atoms. The transition-metal model is for closed-shell
complexes of the 3d metals with H, C, N, O, F, P, S, Cl and Si ligands. The forces of near-degenerate excited states
(gap below 0.2 eV) are best compared as averages over the states (paper, Fig. 2b).

## The water model: periodic water

The periodic runtime is `scripts/pbeh40_fast_scf.py` (Γ-point SCF and forces), `scripts/pbeh40_fast_roks.py` (ROKS S₁)
and `scripts/pbeh40_fast_md.py` (MD). The checkpoints are passed explicitly:

    M2="--checkpoint $CKPT_DIR/m2c2oo_xc.pt --exchange-checkpoint $CKPT_DIR/m2c2oo_x.pt \
        --k0-tables $CKPT_DIR/m2_k0_tables.pt --rvv10-kernel $CKPT_DIR/m2_rvv10_kernel.dat \
        --architecture-config test-suite/common/inputs/m2_architecture_w64-qualify-o16-h8-a110.json"

Start frames are packed from extended XYZ (cell, positions, and optionally a second frame from which velocities are
recovered):

    python -I test-suite/06_hydrated_electron/inputs/pack_si_frames.py \
        test-suite/06_hydrated_electron/inputs/deposited_frames01.extxyz si_frames.npz

    # liquid water, S0, 300 K (test 05)
    python -m scripts.pbeh40_fast_md si_frames.npz --si-id 0 --masses cp2k --thermostat bussi --temperature 300 \
        --steps 2000 --output water300 $M2
    # ROKS S1 dynamics of photoexcited water until the S1/S0 crossing (test 06)
    python -m scripts.pbeh40_fast_md si_frames.npz --si-id 7 --masses ase --state s1 --s0-gap --gap-stop-ev 0.0 \
        --electron-every 10 --steps 2000 --output esmd_7 $M2

Each run writes `md.jsonl` (energies, temperature, drift, SCF cycles, timings per step), `trajectory.xyz` (positions
and forces) and `checkpoint.pt` (restart). `--steps 1` gives a single point. Supercells are built by
`scripts/controls_m2_scaling.py --cells`. S₁ dynamics of 64 water molecules needs about 18 GB of GPU memory.

## Reference calculations

The references are PySCF for the ground states of the organic model (`scripts/generate_qm9_wb97xd_bank.py`, CPU),
GPU4PySCF for its excited states and timings and for the transition-metal model
(`scripts/generate_qm9_tda_force_reference.py`, `scripts/generate_tm_teacher_labels.py`), and for the water model our
implementation of PBEh(40)-rVV10 in GPU4PySCF (`scripts/generate_periodic_pbeh40_rvv10_record.py`,
`scripts/pbeh40_exact_*.py`) and CP2K 8.1 (`scripts/cp2k_pbeh40_teacher.py`). See [`training.md`](training.md).

## Environment variables

| variable | meaning |
|---|---|
| `CKPT_DIR` | model files and tables of `test-suite/checkpoints.json` |
| `MLES_DATA` | local data directory (reference labels) |
| `MLES_CACHE` | cache root (default `$XDG_CACHE_HOME`, else `~/.cache`) |
| `MLES_DATA_ROOTS` | further colon-separated directories searched for data files (`scripts/data_files.py`) |
