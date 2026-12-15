#!/usr/bin/env python3
"""Large H/C/N/O/F molecules for size-transfer qualification (RDKit ETKDG + MMFF geometries).

Off-equilibrium for the DFT teacher by construction (MMFF minima), like thermal frames.
Writes {config_id: {numbers, positions_ang, smiles}} JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MOLECULES = {
    "alkane_c12": "C" * 12,
    "alkane_c24": "C" * 24,
    "alkane_c40": "C" * 40,
    "ala4": "CC(=O)" + "N[C@@H](C)C(=O)" * 4 + "NC",
    "ala8": "CC(=O)" + "N[C@@H](C)C(=O)" * 8 + "NC",
    "ala16": "CC(=O)" + "N[C@@H](C)C(=O)" * 16 + "NC",
    "cholesterol": "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
    "atorvastatin": "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O",
    "beta_carotene": "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC=CC=C(C)C=CC=C(C)C=CC2=C(CCCC2(C)C)C)C)C",
    "paclitaxel": ("CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)"
                   "OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)OC(=O)C"),
    "erythromycin": ("CCC1C(C(C(C(=O)C(CC(C(C(C(C(C(=O)O1)C)OC2CC(C(C(O2)C)O)(C)OC)C)OC3C(C(CC(O3)C)N(C)C)O)"
                     "(C)O)C)C)O)(C)O"),
    "cyclosporin_a": ("CCC1C(=O)N(CC(=O)N(C(C(=O)NC(C(=O)N(C(C(=O)NC(C(=O)NC(C(=O)N(C(C(=O)N(C(C(=O)N(C(C(=O)"
                      "N(C(C(=O)N1)C(C(C)CC=CC)O)C)C(C)C)C)CC(C)C)C)CC(C)C)C)C)C)CC(C)C)C)C(C)C)CC(C)C)C)C"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261008)
    a = p.parse_args()
    from rdkit import Chem
    from rdkit.Chem import AllChem
    out = {}
    for name, smiles in MOLECULES.items():
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        params = AllChem.ETKDGv3()
        params.randomSeed = a.seed
        if AllChem.EmbedMolecule(mol, params) != 0:
            params.useRandomCoords = True          # large flexible molecules
            if AllChem.EmbedMolecule(mol, params) != 0:
                raise RuntimeError(f"embedding failed: {name}")
        AllChem.MMFFOptimizeMolecule(mol, maxIters=5000)
        conf = mol.GetConformer()
        out[name] = dict(numbers=[atom.GetAtomicNum() for atom in mol.GetAtoms()],
                         positions_ang=[list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())],
                         smiles=smiles)
        print(name, mol.GetNumAtoms(), flush=True)
    args_out = a.output
    args_out.parent.mkdir(parents=True, exist_ok=True)
    args_out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
