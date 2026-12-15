# Geometries from other data sets

Geometries of the data sets on which the models are trained and tested, with their provenance. They are stored as
extended XYZ (`ase.io.read(path, ":")`; Å; identifiers that match the manifests; `Lattice` and `pbc` for periodic
cells) or as the JSON files that the tests read. The licence of each source, named in the table, applies to the data
taken from it. The files are selections of the sources in another file format; the README of each directory states
every change of the coordinates.

| data set | files | number | used for | source |
|---|---|---|---|---|
| QM9 | `qm9/m1_qm9_geometries.extxyz`, `qm9/m1_split.json` | 2,292 | training, validation and test of the organic model | Ramakrishnan et al., Sci. Data 1, 140022 (2014); CC0 |
| QM9, unseen ring frameworks | `test-suite/controls/unseen_ring_frameworks/inputs/` | 97 | generalization of the organic model | as above |
| QUEST | `test-suite/01_quest/inputs/` | 109 molecules | excitation energies | Loos et al., J. Chem. Theory Comput. 21, 8010 (2025); https://github.com/pfloos/QUESTDB; CC BY-SA 4.0 |
| GMTKN55 (G21IP, G21EA) | `test-suite/02_gmtkn55_ipea/inputs/` | 90 species | ionization energies and electron affinities | Goerigk et al., Phys. Chem. Chem. Phys. 19, 32184 (2017); https://github.com/grimme-lab/GMTKN55; CC BY 4.0 |
| tmQM, training and validation | `tmqm/m3_train_validation.extxyz` | 1,364 | training of the transition-metal model | Balcells and Skjelstad, J. Chem. Inf. Model. 60, 6135 (2020); https://github.com/uiocompcat/tmQM; MIT licence (`tmqm/LICENSE-tmQM.txt`) |
| tmQM, test complexes | `test-suite/07_tmqm/inputs/` | 176 | tests of the transition-metal model | as above |
| hydrated-electron trajectories, frames 0 and 1 | `test-suite/06_hydrated_electron/inputs/deposited_frames01.extxyz` | 202 | starting configurations of tests 05 and 06 | Díaz Mirón et al., Nat. Commun. 17, 3764 (2026); https://doi.org/10.5281/zenodo.17714130; CC BY 4.0 |
| configurations of 64 water molecules | `w64_water_m2/w64_geometry_bank_v1.extxyz` | 374 | training of the water model | the deposit above and Đào et al., Digital Discovery 5, 4989 (2026), https://doi.org/10.5281/zenodo.17509496, with our perturbations; both deposits CC BY 4.0 |

Licence texts: CC0, https://creativecommons.org/publicdomain/zero/1.0/; CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/; CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/. The
reference excitation energies, ionization energies and electron affinities stored with the QUEST and GMTKN55 inputs
are data of these sources as well.

Our own geometries: the proton-transfer geometries of `m1_pt_frames/`, the starting geometries and initial conditions
of tests 03 and 04, and the larger molecules and droplets of the controls (RDKit geometries built from SMILES).
