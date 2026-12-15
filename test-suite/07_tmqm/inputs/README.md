# Test 07 inputs: the held-out tmQM complexes

Geometries of the complexes evaluated in this test, as extended XYZ (Å). Keys: `id`, `split`, `metal`, `charge`,
`multiplicity` (of the closed-shell reference state), `source`, and `states` where other states are computed at the
same geometry (`uks:ox`: charge + 1 doublet; `uks:red`: charge − 1 doublet; `uks:triplet`).

| file | complexes | used for |
|---|---|---|
| `tm_groundstate50.extxyz` | 50 (five per metal, over three size bins; `data/manifests/tm_test_groundstate_selection_20261014.json`) | ground-state forces |
| `tm_tda80.extxyz` | 80 (`data/manifests/tm_transfer_selection_20261013.json`, `tda`) | ten singlet and five triplet TDA roots |
| `tm_dscf42.extxyz`, `tm_dscf_cu4.extxyz` | 42 + 4 (the same manifest, `dscf`) | vertical oxidation, reduction (not for anions) and the lowest triplet |

**Selection.** The rules use the reference calculations only. A complex is eligible if it is a test complex of the
split, its reference SCF converged and the lowest triplet TDA root of the reference is positive (a closed-shell
reference that is stable towards a triplet). Within a set, complexes are taken in the order of a seeded SHA-256 hash
of their identifier.

- `tm_tda80`: every eligible complex of at most 70 atoms that was labelled when the set was drawn.
- `tm_dscf42`: the first five eligible complexes of at most 60 atoms per metal (two for Mn, none for Sc).
- `tm_dscf_cu4`: four Cu(I) complexes chosen by formula, one [Cu(dmp)₂]⁺ and three [Cu(phen)₂]⁺ (`special` in the
  manifest); they were kept out of the training pool. Only their oxidized and triplet states are computed.
- `tm_groundstate50`: five eligible complexes per metal over the size bins ≤ 40, 41–70 and > 70 atoms (2, 2 and 1),
  outside the other sets.

The 16 test complexes whose reference has a negative lowest triplet form the set `bs` of the manifest: for these, the
energy of the broken-symmetry state relative to the closed-shell state is compared (Methods).

**Source.** The coordinates are copied from the tmQM data set (D. Balcells and B. B. Skjelstad, J. Chem. Inf. Model.
60, 6135 (2020); https://github.com/uiocompcat/tmQM). All are test complexes of
`data/manifests/tm_wave1_split_labelled_20261014.json` or were kept out of the training pool altogether. The training
and validation complexes are in `data/third_party/tmqm/`. tmQM is distributed under the MIT licence
(`data/third_party/tmqm/LICENSE-tmQM.txt`).
