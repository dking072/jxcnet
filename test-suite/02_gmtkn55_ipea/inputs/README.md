# Test 02 inputs: GMTKN55 ionization energies and electron affinities

**Source.** L. Goerigk, A. Hansen, C. Bauer, S. Ehrlich, A. Najibi and S. Grimme, "A look at the density functional
theory zoo with the advanced GMTKN55 database for general main group thermochemistry, kinetics and noncovalent
interactions", Phys. Chem. Chem. Phys. 19, 32184–32215 (2017); repository https://github.com/grimme-lab/GMTKN55,
branches v1 (the 2017 references) and v2 (revised references): `struc.xyz`, `.CHRG`, `.UHF` and the subsets' `.res`
reaction files, read as data by `scripts/build_gmtkn55_ipea_manifest.py`. GMTKN55 is distributed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).

`gmtkn55_ipea_hcnof_20261010.json`: the G21IP, G21EA and DIPCS10 reactions whose species contain only H/C/N/O/F
(33 reactions: 15 / 12 / 6), with both references in kcal/mol, and their 90 species (`species`: `symbols`,
`numbers`, `positions_ang` in Å as in `struc.xyz`, `charge`, `unpaired`). Species with `@` in their id
(e.g. `G21IP/IP_59@8`) are ours: the cation at the neutral geometry, the neutral at the anion geometry and the
dication at the neutral geometry, used for vertical energies.
