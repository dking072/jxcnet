# Configurations of 64 water molecules for the water model

The 374 periodic configurations of 64 water molecules on which the reference labels of the water model were
computed (`docs/training.md`). Geometry manifest: `data/manifests/hydrated_electron_geometry_manifest_v1.json`
(written by `scripts/build_hydrated_electron_geometries.py`); every frame matches its `positions_sha256` there.

**Sources.**
- G. Díaz Mirón et al., Nat. Commun. 17, 3764 (2026); deposited data https://doi.org/10.5281/zenodo.17714130,
  `01_ESMDtrajectories/trajectory_<k>.xyz`: class `esmd_t0` (frame 0 of each of the 101 trajectories) and `esmd_s0`
  (40 later frames), in the cell of 12.42 Å.
- N. H. Đào et al., Digital Discovery 5, 4989 (2026); data set https://doi.org/10.5281/zenodo.17509496: classes
  `zenodo_near1g` (cells within 0.5% of 12.42 Å, rescaled about the molecular centres to 12.42 Å) and
  `zenodo_density` (native cubic cells of 11.5–14.1 Å); `source_frame_index` is the frame of the source file.
- Our perturbations of `esmd_t0` frames (`parent`, `operation`): `thermal` (Gaussian displacements), `hbond_defect`
  (one molecule rotated), `compressed_oo`, `proton_shared`, `ion_pair` and `oh_stretch`; parameters in the manifest.

Both sources are distributed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), which applies to the frames
taken from them.

## File

`w64_geometry_bank_v1.extxyz`: extended XYZ (ASE-readable), Å, `Lattice` = the cubic cell, `pbc="T T T"`. Keys:
`id` (the record name), `class`, `m2_split`, and `source`, `step`, `time_fs`, `source_frame_index`, `parent`,
`operation` where they apply. Positions are the float64 values of the bank, written exactly.

`m2_split` (trainer `scripts/train_w64_joint_grid.py`): `test` = the 14 frames of `configs/m2_joint_exclude.txt`
(never loaded); `validation` = the trainer's crc32
hold-out of the record names (`crc32(name + ".npz") % 10 == 0`, 32 frames; it evaluates the first 24);
`train` = the other 327 labelled frames; `not_labelled` = `w64_zenodo_density_0038` (no record).
