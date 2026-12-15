# Test 01 inputs: QUEST molecules

**Source.** M. Véril, A. Scemama, M. Caffarel, F. Lipparini, M. Boggio-Pasqua, D. Jacquemin and P.-F. Loos,
"QUESTDB: a database of highly accurate excitation energies for the electronic structure community", WIREs
Comput. Mol. Sci. 11, e1517 (2021); repository https://github.com/pfloos/QUESTDB (geometries `geometries/xyz/*.xyz`
and the database tables), read as data by `scripts/build_quest_manifest.py`. QUESTDB is distributed under CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/); the two JSON files are extracts of it in another format and keep
that licence.

| file | content |
|---|---|
| `quest_hcnof_singlets_20261010.json` | 109 closed-shell neutral H/C/N/O/F molecules at their QUEST geometries, 594 singlet states: TBE/aug-cc-pVTZ, state label, nature (V/R), oscillator strength, %T1, the database's TD-DFT values |
| `quest_hcnof_triplets_20261011.json` | the same geometries for 103 molecules, 380 triplet states |
| `singlet_r40_molecules.txt` | the 25 molecules with singlet states outside the 10 reference roots (our list) |

JSON list, one entry per molecule: `id`, `numbers`, `positions_ang` (Å, as in the QUEST xyz files), `states`.
