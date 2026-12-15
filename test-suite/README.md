# Test suite

Protocols, commands, inputs and expected outputs for every result of the paper. `docs/reproducing.md` maps each
figure and table to its directory.

## Layout

| path | content |
|---|---|
| `ENVIRONMENT.md` | software versions and environment variables |
| `checkpoints.json` | the model files the tests need: role, file name, SHA-256 and size |
| `common/` | the environment script shared by the tests and the architecture file of the water model |
| `third_party/` | the patch applied to EquiformerV3 |
| `NN_<test>/`, `controls/<name>/` | one directory per result: `README.md` (protocol, commands, expected results), `inputs/` and `expected/` |

## Tests

| directory | content | model |
|---|---|---|
| `00_qm9_test100/` | ground- and excited-state forces of the QM9 test molecules | organic |
| `01_quest/` | singlet and triplet excitation energies of the QUEST molecules | organic |
| `02_gmtkn55_ipea/` | ionization energies and electron affinities of GMTKN55 | organic |
| `03_espt/` | proton-transfer energetics of methyl salicylate | organic and its fine-tune |
| `04_nonadiabatic/` | surface hopping in pyrazine and methyl salicylate | organic and its fine-tune |
| `05_water/` | radial distribution functions and infrared spectrum of liquid water | water |
| `06_hydrated_electron/` | hydrated-electron dynamics in photoexcited water | water |
| `07_tmqm/` | held-out tmQM complexes: excited, oxidized, reduced and triplet states | transition-metal |

## Controls

| directory | content | model |
|---|---|---|
| `controls/grids_organic/` | learned against standard grids | organic |
| `controls/grids_transition_metal/` | learned against standard grids | transition-metal |
| `controls/water_model_accuracy/` | learned against standard grids, accuracy on held-out configurations, rotations, CP2K | water |
| `controls/timing_organic/` | wall time against GPU4PySCF and against interatomic potentials | organic |
| `controls/water_md_step_timing/` | wall time of one MD step against GPU4PySCF and CP2K | water |
| `controls/label_sets/` | training on the labels of the summed terms | organic |
| `controls/basis_sets/` | the trained model in other basis sets | organic |
| `controls/rotational_invariance/` | variation of the forces under rotation | organic |
| `controls/energy_conservation_organic/` | finite differences and constant-energy dynamics | organic, transition-metal |
| `controls/energy_conservation_water/` | drift of constant-energy S₁ dynamics | water |
| `controls/unseen_ring_frameworks/` | QM9 molecules with ring frameworks absent from training | organic |
| `controls/large_molecules/` | molecules of 38–196 atoms | organic |

## Models

The model files are listed in `checkpoints.json`: the organic model (`m1_joint_6k`) and its fine-tune on
proton-transfer geometries (`m1pt_joint`), the water model (`m2c2oo_xc`, `m2c2oo_x` and its two tables) and the
transition-metal model (`m3_joint_jlevel_w3`), with their free-atom densities and exchange tables. In the code and in
the recorded outputs the reference calculation is called the teacher.
