# QM9 molecules of the organic model

**Source.** R. Ramakrishnan, P. O. Dral, M. Rupp and O. A. von Lilienfeld, "Quantum chemistry structures and
properties of 134 kilo molecules", Sci. Data 1, 140022 (2014); archive `dsgdb9nsd.xyz.tar.bz2`
(https://doi.org/10.6084/m9.figshare.978904), SHA-256
`3a63848ac80691bdb8d41834b575afad345b9300d7a2db0c38adb7f6eaa8360c`. The geometries are those stored in QM9,
unchanged. QM9 is distributed under CC0.

## Files

| file | content |
|---|---|
| `m1_qm9_geometries.extxyz` | 2,292 molecules: the training pool (2,092), validation (100) and test (100) |
| `m1_split.json` | the identifiers of the three sets |

Extended XYZ (Å). Keys: `id` (`qm9_<index>`, the QM9 index), `split` (train / validation / test), `subset`,
`source_index`, `archive_member`, `charge` and `multiplicity`.

## Selection

From a selection of 3,000 QM9 molecules (`data/manifests/qm9_wb97xd_def2svpd_3000_20260925.json`; stratified by the
number of heavy atoms and by N, O and F content), the molecules without point-group symmetry form the pool, from which
100 validation and 100 test molecules are drawn (`data/manifests/qm9_wb97xd_def2svpd_c1_2092_100_100_20260927.json`).
The organic model is trained on 1,314 molecules of the training pool (`data/manifests/qm9_m1_train1314.json`). The
test set is that of `test-suite/00_qm9_test100/`.
