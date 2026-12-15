# JXCNet: Electronic Structure from Machine-Learned Energy Functionals

Code, test suite and manuscript sources for

> D. S. King, C. Venturella, C. Hillenbrand and T. Zhu, *Electronic Structure from Machine-Learned Energy Functionals*
> (2026). Manuscript: [`tex/paper/`](tex/paper/) (`main.pdf`).

JXCNet keeps the Kohn–Sham energy of a hybrid density functional and learns how its expensive two-electron terms are
evaluated:

- a **grid for the semilocal exchange–correlation energy**,
- a **grid for the Coulomb energy** of the deformation density matrix δP = P − P₀ (Gaussian charges with an analytic
  interaction),
- a **grid for the exact exchange** of δP, in the form of tensor hypercontraction.

A network (EquiformerV3) predicts the three grids from the geometry. Each term is trained on its operator and its
force at the reference's converged ground-state density. The one-electron terms and the terms of the free-atom
density matrix P₀ are computed analytically. The model is one energy functional E(P; R), so that the Fock matrix, the
forces, TDA excitations, ΔSCF states and restricted open-shell S₁ gradients follow by differentiation. All three
models are trained on closed-shell ground states only.

## Models

| model | reference | systems | training data | files (`test-suite/checkpoints.json`) |
|---|---|---|---|---|
| organic | ωB97X-D/def2-SVPD | organic molecules of H, C, N, O and F | 1,314 QM9 molecules | `m1_joint_6k`; fine-tuned on proton-transfer geometries: `m1pt_joint` |
| water (periodic) | PBEh(40)-rVV10/DZVP-GTH, Γ point | liquid water | 327 configurations of 64 water molecules | `m2c2oo_xc`, `m2c2oo_x`, `m2_k0_tables`, `m2_rvv10_kernel` |
| transition-metal | B3LYP-D3(BJ)/def2-TZVP | closed-shell complexes of the 3d metals | 1,314 tmQM complexes | `m3_joint_jlevel_w3` |

The organic and the transition-metal model run on the molecular runtime (`scripts/runtime_model.py`,
`scripts/molecular_calculator.py`), the water model on the periodic runtime (`scripts/pbeh40_fast_*.py`). The rVV10
kernel table (`m2_rvv10_kernel`) is CP2K's and is deposited with the model files under CP2K's licence
([`LICENSES/README.md`](LICENSES/README.md)).

## Repository layout

| path | content |
|---|---|
| `model/` | the library: learned grids, the adapters of the EquiformerV3 trunk, free-atom terms, dispersion, periodic exchange and meshes |
| `scripts/` | runtimes, generators of the reference labels, trainers, the drivers of every test, and the figure script |
| `test-suite/` | one directory per result of the paper: protocol, commands, inputs and expected outputs |
| `configs/` | grid layouts and task lists used by the tests |
| `data/` | manifests and splits of the data sets, and third-party geometries ([`data/third_party/README.md`](data/third_party/README.md)) |
| `tex/paper/` | the manuscript, its figures and the data behind them |
| `tests/` | unit tests (`python -m pytest -q -m "not slow"`) |
| `docs/` | installation, running, training and reproduction guides ([`docs/README.md`](docs/README.md)) |

## Installation

See [`docs/installation.md`](docs/installation.md) (versions in [`test-suite/ENVIRONMENT.md`](test-suite/ENVIRONMENT.md)).
In short: Python ≥ 3.11 and the packages of `pyproject.toml` (tested with Python 3.12, PyTorch 2.11 with CUDA,
PySCF 2.13, GPU4PySCF 1.7–1.8 for the references, e3nn 0.5.8 or 0.6.0 and ASE 3.29), and the EquiformerV3 trunk at a
pinned commit with the patch of this repository:

    git clone https://github.com/atomicarchitects/equiformer_v3 third_party/equiformer_v3
    git -C third_party/equiformer_v3 checkout a7300c58df683dc99cb48027d5bfd4c887486c48
    git -C third_party/equiformer_v3 apply ../../test-suite/third_party/equiformer_v3-a7300c5.patch

## Reproducing the paper

Every figure and table is drawn from committed files: the expected outputs of the test suite and, for a few
figure panels, the extracts in `tex/paper/figures/data/`. [`docs/reproducing.md`](docs/reproducing.md) maps each
figure and table to the directory that produced it. From the committed data alone (CPU, minutes):

    export PYTHONPATH=$PWD
    python scripts/plot_paper_figures.py all     # the figures of the paper -> tex/paper/figures/
    cd tex/paper && make                         # main.pdf (tectonic)

Rerunning a test needs the model files of `test-suite/checkpoints.json` (Zenodo,
https://doi.org/10.5281/zenodo.25113253) in a directory named by `CKPT_DIR`; each test directory gives its commands.
The same record holds the reference data of the QM9, tmQM and water test sets.

## Licence

Copyright (C) 2026 The JXCNet authors.

JXCNet is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License ([`LICENSE`](LICENSE)) for
more details.

This licence covers the files of this repository, with these qualifications.

- **Code derived from other programs** carries the notices of its sources
  ([`LICENSES/README.md`](LICENSES/README.md)). The rVV10 module (`scripts/periodic_rvv10_cp2k.py`,
  `scripts/periodic_rvv10_fused.py`) is a port of CP2K's routine and is under CP2K's licence, the GPL version 2 or
  later. The Becke partition of `model/grids/becke.py` is a port of PySCF's; the file is under this licence and keeps
  PySCF's Apache-2.0 notice. The functional definitions of `model/xc/wb97xd_torch.py` follow Libxc's (MPL-2.0). The
  patch `test-suite/third_party/equiformer_v3-a7300c5.patch` is under the MIT licence of EquiformerV3; the
  EquiformerV3 code is not part of this repository.
- **Data from other sources** are not under this licence and keep the terms of their sources: the geometries and
  reference values taken from other data sets ([`data/third_party/README.md`](data/third_party/README.md) names the
  licences) and the experimental infrared spectrum of water `tex/paper/figures/data/water_ir_bertie_lan_1996.dat`.
- **The manuscript** (`main.tex`, `main.pdf`, the reference list and the figure files of `tex/paper/`) is not
  under this licence; its copyright stays with the authors.

The model files and the reference archives of the Zenodo record are distributed under the same licence, except the
rVV10 kernel table, which is CP2K's (GPL version 2 or later).
