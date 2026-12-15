# 06 — Hydrated-electron dynamics in photoexcited water with the water model

Results in the paper: Fig. 3d and 3e (mechanisms of the S₁/S₀ crossing, their shares and the survival on S₁), the
rows of the Methods table on the model's own trajectory frames, and the reruns with GPU4PySCF and CP2K from the
model's initial state.

The excited-state dynamics of Díaz Mirón et al. (Nat. Commun. 17, 3764 (2026); deposited data
https://doi.org/10.5281/zenodo.17714130) is repeated with the water model (`m2c2oo_xc`, `m2c2oo_x`), and the same
analysis is applied to the model's and to the deposited trajectories.

## Protocol

- The 101 deposited trajectories of 64 water molecules in a cubic cell of 12.42 Å: positions of frames 0 and 1, with
  the initial velocities recovered from these two frames.
- Restricted open-shell Kohn–Sham dynamics on S₁ at constant energy with steps of 0.5 fs, and an S₀ calculation at
  every step for the gap.
- The crossing is marked when the gap falls below 0.2 eV; the runs stop at a gap of zero or at 1 ps.
- A crossing is assigned to hydrogen-atom transfer (HAT) when the centre of the excited electron lies within 0.6 Å of
  the nearest hydrogen, and to proton-coupled electron transfer (PCET) otherwise.

## Inputs

`inputs/deposited_frames01.extxyz` (frames 0 and 1 of the 101 deposited trajectories; see `inputs/README.md`):

    python -I test-suite/06_hydrated_electron/inputs/pack_si_frames.py \
        test-suite/06_hydrated_electron/inputs/deposited_frames01.extxyz si_frames.npz

The analysis of the deposited runs reads the full deposited trajectories and energies from the deposit. Model files
and architecture file as in `05_water/`.

## Commands (one task per trajectory, 0–100)

    python -m scripts.pbeh40_fast_md si_frames.npz --si-id <id> --masses ase --state s1 --s0-gap \
        --gap-stop-ev 0.0 --gap-mark-ev 0.2 --electron-every 10 --steps 2000 --checkpoint-every 20 \
        --output esmd/traj_<id> --checkpoint <m2c2oo_xc> --exchange-checkpoint <m2c2oo_x> \
        --k0-tables <m2_k0_tables> --rvv10-kernel <m2_rvv10_kernel> \
        --architecture-config test-suite/common/inputs/m2_architecture_w64-qualify-o16-h8-a110.json

Vertical excitation energies at the 101 starting configurations:

    python -m scripts.hydrated_electron_vertical --input si_frames.npz --output vertical_<k>.jsonl --task <k> --tasks 4 \
        [the same model options]

Mechanisms and statistics, with the same code for the deposited and the model trajectories:

    python -m scripts.hydrated_electron_esmd_analysis --si-dir <deposit>/01_ESMDtrajectories --esmd-dir esmd \
        --crossing mark --vertical vertical_{0..3}.jsonl --output esmd_mark.json
    python scripts/esmd_final.py esmd_mark.json --output final_mechanism_c2oo_20261027.json
    python scripts/esmd_paired_stats.py final_mechanism_c2oo_20261027.json --output paired_stats_c2oo_20261027.json

Checks with the reference functional: the gap and the S₁ forces of GPU4PySCF at frames of the model's trajectories
(`scripts.hydrated_electron_exact_gap`), GPU4PySCF dynamics from the model's initial state
(`scripts.pbeh40_exact_esmd`, 80 fs), and CP2K dynamics from the model's initial state
(`scripts/cp2k_esmd_matched_start.py`, 120 fs); the trajectories are compared with `scripts.esmd_mechanism_compare`.

## Expected results

`final_mechanism_c2oo_20261027.json` and `paired_stats_c2oo_20261027.json`:

| | deposited | water model |
|---|---|---|
| vertical S₁ − S₀ energy at the 101 starting configurations (eV) | 8.07 ± 0.19 | 7.97 ± 0.20 |
| trajectories that cross / remain on S₁ at 1 ps | 99 / 2 | 96 / 5 |
| crossings by HAT / PCET | 53 / 46 | 53 / 43 |
| the 94 trajectories classified with both: HAT / PCET | 55.3% / 44.7% | 56.4% / 43.6% |
| same mechanism in the individual trajectories | | 79.8% |
| mean time on S₁ up to 1 ps (fs) | 219 | 189 |

`exact_gap_c2oo_20261029.json`: at eight frames of the model's trajectories, six of them at its crossings, the S₁
force RMSE against GPU4PySCF is 15.5–20.3 meV/Å and the gap error is −0.070 ± 0.031 eV.

`exact_continuations_c2oo_20261029.json` and `matched_start_audit_c2oo_20261029.json`: on the trajectories tested on
which the model and the deposited runs disagree, GPU4PySCF (four trajectories) and CP2K (five trajectories, at 900 Ry
without density smoothing and at the deposited settings) follow the mechanism of the model when started from its
initial state.
