# Test 06 inputs: the deposited starting frames

**Source.** G. Díaz Mirón et al., Nat. Commun. 17, 3764 (2026); deposited data
https://doi.org/10.5281/zenodo.17714130, archive
`si.zip` (SHA-256 `99c1d07d0976cb8c81bbbcd7aae7ff3162a6d97e19c62f8aa2712e940c293ca5`), files
`01_ESMDtrajectories/trajectory_<k>.xyz`, k = 0–100.

The source is distributed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

## Files

| file | content |
|---|---|
| `deposited_frames01.extxyz` | frames 0 and 1 (t = 0 and 0.5 fs) of each of the 101 deposited ROKS trajectories: 202 frames of 64 H₂O |
| `pack_si_frames.py` | writes `si_frames.npz`, the input of the test's commands, from that file |

Extended XYZ (ASE-readable), Å, cubic cell 12.42 Å (`boxSize` of the deposited `input_ESMD.inp`; the trajectory
files carry no cell), `pbc="T T T"`. Keys: `id` (`traj<k>_frame<f>`), `trajectory` (k), `frame` (0 / 1), `time_fs`,
`source`. Coordinates are copied verbatim (the deposit rounds them to 0.001 Å); the trailing Cl of every deposited
frame, the electron-centre marker, is dropped, as in `scripts.hydrated_electron_vertical --pack`. Nothing else of
the deposit is stored here: the full trajectories and energies, which the mechanism analysis reads, stay in the
deposit.

## Use

    python -I test-suite/06_hydrated_electron/inputs/pack_si_frames.py \
        test-suite/06_hydrated_electron/inputs/deposited_frames01.extxyz si_frames.npz \
        [--deposit <deposit>/01_ESMDtrajectories]

The result is bitwise identical to `--pack` of the deposit (checked against the `si_frames.npz` the runs used),
except that the deposited CP2K vertical gaps (`reference_gap_ev`, from `energies_<k>.dat`) are NaN unless
`--deposit` is given; only the vertical comparison against CP2K reads them. Test 05 starts from trajectory 0,
frame 0 of the same file. The training configurations of the water model derived from this deposit are in
`data/third_party/w64_water_m2/`.
