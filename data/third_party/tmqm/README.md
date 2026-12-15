# tmQM complexes of the transition-metal model (training and validation)

**Source.** D. Balcells and B. B. Skjelstad, "tmQM dataset—quantum geometries and properties of 18,000 transition
metal complexes", J. Chem. Inf. Model. 60, 6135–6146 (2020); the 2024 release of the data
(https://github.com/uiocompcat/tmQM), files `tmQM_X1.xyz.gz`, `tmQM_X2.xyz.gz` and `tmQM_X3.xyz.gz`. The geometries
are those of tmQM, unchanged; the identifiers are the reference codes of the Cambridge Structural Database. tmQM is
distributed under the MIT licence (`LICENSE-tmQM.txt`).

## Files

| file | content |
|---|---|
| `m3_train_validation.extxyz` | 1,314 training and 50 validation complexes |

Extended XYZ (Å). Keys: `id`, `split` (train / validation), `metal`, `charge`, `multiplicity` and `source` (tmQM
file). The held-out test complexes are in `test-suite/07_tmqm/inputs/`.

## Selection

1. Pool (`data/manifests/tmqm_3d_wave1_20261012.json`, `scripts/build_tmqm_manifest.py`): 4,000 complexes drawn from
   the complexes of the 3d metals (Sc–Zn) with only H, C, N, O, F, P, S, Cl and Si as other elements, 1–100 atoms and
   charges of −1 to +1.
2. Split (`data/manifests/tm_wave1_split_labelled_20261014.json`, `scripts/build_tm_split_labelled.py`): 50
   validation complexes (drawn evenly over the metals and over sizes) and 1,314 training complexes among the 1,460
   labelled complexes; every other complex is a test complex and is never loaded by the trainer.

The training set includes charged complexes (1,041 neutral, 210 cations and 63 anions).
