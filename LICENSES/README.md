# Licences of code derived from other programs

The repository is distributed under the GNU General Public License, version 3 or later ([`LICENSE`](../LICENSE)).
The files below are derived from other programs and carry the notices of those programs. The licence texts in this
directory apply to these files only.

| file | derived from | licence | text |
|---|---|---|---|
| `scripts/periodic_rvv10_cp2k.py` | the rVV10 branch of `src/qs_dispersion_nonloc.F` of CP2K (https://www.cp2k.org) | GPL-2.0-or-later (CP2K's licence) | `GPL-2.0-or-later.txt` |
| `scripts/periodic_rvv10_fused.py` | `scripts/periodic_rvv10_cp2k.py` | GPL-2.0-or-later | `GPL-2.0-or-later.txt` |
| `model/grids/becke.py` (the Becke partition) and `bragg_a_matrix` of `model/grids/atom_grid.py` | `get_partition` of `pyscf/dft/gen_grid.py` and `treutler_atomic_radii_adjust` of `pyscf/dft/radi.py` of PySCF (https://pyscf.org) | GPL-3.0-or-later for the files; the ported parts keep PySCF's Apache-2.0 notice | `Apache-2.0.txt`, `PySCF-NOTICE.txt` |
| `test-suite/third_party/equiformer_v3-a7300c5.patch` | a patch of EquiformerV3 (https://github.com/atomicarchitects/equiformer_v3, commit a7300c58), with parts of its files | MIT | `EquiformerV3-MIT.txt` |
| `model/xc/wb97xd_torch.py` (the functional definitions) | the Maple definitions of Libxc 6.2.2 and 7.0.0 | MPL-2.0, which permits distribution under the GPL in this combination (section 3.3) | https://mozilla.org/MPL/2.0/ |

The GPL-2.0-or-later, the Apache-2.0, the MPL-2.0 and the MIT licence all permit the combination with code under the
GPL version 3; the Apache-2.0 does not permit it with version 2 alone.

The rVV10 kernel table that the water model reads (`m2_rvv10_kernel.dat`, deposited with the model files) is
`data/rVV10_kernel_table.dat` of CP2K, unchanged, and is distributed under the GPL-2.0-or-later as well.
