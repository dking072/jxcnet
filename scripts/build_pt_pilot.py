#!/usr/bin/env python3
"""Proton-transfer pilot molecules (H/C/N/O/F, closed shell, one intramolecular X-H...Y hydrogen bond; X, Y = N, O):
RDKit/MMFF conformer with the hydrogen bond formed, roles (donor heavy atom, proton, acceptor) for
scripts/espt_methyl_salicylate.py (--geometry; its role names o_phenol / h / o_carbonyl are donor / proton / acceptor).

Methyl salicylate and 3-hydroxyflavone are hold-outs and are not in the list.

Usage: build_pt_pilot.py --output-dir data/manifests/pt_pilot     (RDKit; run where it is installed)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MOLECULES = {
    # value: SMILES, or (SMILES, acceptor atomic number) where the closest-acceptor rule would pick the wrong rotamer
    # O-H...O=C
    "salicylaldehyde": "O=Cc1ccccc1O",
    "salicylic_acid": "OC(=O)c1ccccc1O",
    "hydroxyacetophenone": "CC(=O)c1ccccc1O",
    "salicylamide": "NC(=O)c1ccccc1O",
    "n_methylsalicylamide": "CNC(=O)c1ccccc1O",
    "hydroxybenzophenone": "O=C(c1ccccc1)c1ccccc1O",
    "malonaldehyde": "O=CC=CO",
    "acetylacetone_enol": "CC(=O)C=C(C)O",
    "maltol": "Cc1occc(=O)c1O",
    "hydroxychromone": "O=c1c(O)coc2ccccc12",
    "methyl_hydroxychromone": "Cc1oc2ccccc2c(=O)c1O",
    "tropolone": "O=c1cccccc1O",
    "hydroxyanthraquinone": "O=C1c2ccccc2C(=O)c2c(O)cccc12",
    "hydroxynaphthaldehyde": "O=Cc1c(O)ccc2ccccc12",
    "fluorosalicylaldehyde": "O=Cc1cc(F)ccc1O",
    "methyl_hydroxynaphthoate": "COC(=O)c1cc2ccccc2cc1O",
    "methylsalicylaldehyde": "Cc1ccc(O)c(C=O)c1",
    "o_vanillin": "COc1cccc(C=O)c1O",
    "hydroxypicolinaldehyde": "O=Cc1ncccc1O",
    "hydroxyindanone": "O=C1CCc2cccc(O)c21",
    "acetylnaphthol": "CC(=O)c1ccc2ccccc2c1O",
    "hydroxychalcone": "O=C(C=Cc1ccccc1)c1ccccc1O",
    "o_nitrophenol": "O=[N+]([O-])c1ccccc1O",
    "hydroxypicolinic_acid": "OC(=O)c1ncccc1O",
    # O-H...N
    "hbo": ("Oc1ccccc1-c1nc2ccccc2o1", 7),
    "hbi": "Oc1ccccc1-c1nc2ccccc2[nH]1",
    "salicylidene_methylamine": "CN=Cc1ccccc1O",
    "salicylideneaniline": "Oc1ccccc1C=Nc1ccccc1",
    "hydroxyphenylpyridine": "Oc1ccccc1-c1ccccn1",
    "hydroxybenzoquinoline": "Oc1cccc2ccc3cccnc3c12",
    "hydroxyquinoline": "Oc1cccc2cccnc12",
    "hydroxyphenyloxazole": ("Oc1ccccc1-c1ncco1", 7),
    "hydroxyazobenzene": ("Oc1ccccc1N=Nc1ccccc1", 7),
    # N-H...O / N-H...N
    "aminobenzaldehyde": "Nc1ccccc1C=O",
    "aminoacetophenone": "CC(=O)c1ccccc1N",
    "methylaminobenzaldehyde": "CNc1ccccc1C=O",
    "aminophenylbenzoxazole": ("Nc1ccccc1-c1nc2ccccc2o1", 7),
    "aminopentenone": "CC(=O)C=C(C)N",
    "aminoacrolein": "NC=CC=O",
    "aminopyridine_imine": "CN=Cc1cccnc1N",
}


def hbond_conformer(smiles, seed=7, confs=40, acceptor_z=None):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=confs, randomSeed=seed))
    AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    donors = [(h.GetIdx(), x.GetIdx()) for x in mol.GetAtoms() if x.GetSymbol() in "NO"
              for h in x.GetNeighbors() if h.GetSymbol() == "H"]
    acceptors = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() in "NO"
                 and (acceptor_z is None or a.GetAtomicNum() == acceptor_z)]
    best = None
    for cid in ids:
        x = np.asarray(mol.GetConformer(cid).GetPositions())
        for h, d in donors:
            for acc in acceptors:
                if acc == d or len(Chem.GetShortestPath(mol, d, acc)) - 1 < 3:
                    continue
                r = float(np.linalg.norm(x[h] - x[acc]))
                if best is None or r < best[0]:
                    best = (r, cid, h, d, acc)
    r, cid, h, d, acc = best
    return numbers, np.asarray(mol.GetConformer(cid).GetPositions()), dict(o_phenol=d, h=h, o_carbonyl=acc), r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for name, entry in MOLECULES.items():
        smiles, acceptor_z = entry if isinstance(entry, tuple) else (entry, None)
        numbers, x, roles, r = hbond_conformer(smiles, acceptor_z=acceptor_z)
        (a.output_dir / f"{name}.json").write_text(json.dumps(dict(name=name, smiles=smiles, numbers=numbers,
                                                                   positions_ang=x.round(6).tolist(), roles=roles)))
        index.append(dict(name=name, smiles=smiles, atoms=len(numbers), hbond_ang=round(r, 3),
                          donor=int(numbers[roles["o_phenol"]]), acceptor=int(numbers[roles["o_carbonyl"]])))
        print(f"{name:28s} {len(numbers):3d} atoms  H...acceptor {r:.2f} A  donor Z{numbers[roles['o_phenol']]} "
              f"acceptor Z{numbers[roles['o_carbonyl']]}")
    (a.output_dir / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
