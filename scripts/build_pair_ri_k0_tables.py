#!/usr/bin/env python3
"""Offline build of the integral-free pair-atomic RI K0 tables (model/hybrid/pair_ri_exchange.py).

P0 blocks are the rigid neutral free-atom references of the banks.  PySCF
integrals are used here only; the runtime evaluates tables.

Organic model (default): H/C/N/O/F, def2-SVPD, the QM9 free atoms, both exchange ranges.
Transition-metal model: ``--basis def2-tzvp --free-atoms <TM bank> --pairs mononuclear --full-range-only
--dtype float32``: only the element pairs that occur together in mononuclear complexes (metal-ligand both ways,
ligand-ligand; no metal-metal two-centre tables), and no erf metric (B3LYP exchange is full range).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

METALS = ("Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("--elements", nargs="+", default=["H", "C", "N", "O", "F"])
    p.add_argument("--basis", default="def2-svpd")
    p.add_argument("--free-atoms", default=None,
                   help="FreeAtomReferenceBank of the P0 blocks (default: the QM9 def2-SVPD wB97X-D bank)")
    p.add_argument("--pairs", choices=("all", "mononuclear"), default="all")
    p.add_argument("--full-range-only", action="store_true")
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--aux-beta", type=float, default=2.0)
    p.add_argument("--fit-r-max", type=float, default=20.0)
    p.add_argument("--fit-spacing", type=float, default=0.05)
    p.add_argument("--metric-r-max", type=float, default=25.0)
    p.add_argument("--metric-spacing", type=float, default=0.1)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    from pyscf import gto, lib
    lib.num_threads(a.threads)
    from model.hybrid.pair_ri_exchange import build_pair_ri_exchange_tables
    blocks = {}
    if a.free_atoms is None:
        from scripts.qm9_cs_runtime import _free_atom_reference
        for symbol in a.elements:
            z = gto.charge(symbol)
            atom = gto.M(atom=[(z, (0, 0, 0))], basis=a.basis, unit="Bohr", spin=z % 2, verbose=0)
            blocks[symbol] = _free_atom_reference(atom, (z,))
    else:
        from model.nao.aims_hartree import FreeAtomReferenceBank
        bank = FreeAtomReferenceBank.load(a.free_atoms)
        for symbol in a.elements:
            z = gto.charge(symbol)
            atom = gto.M(atom=[(z, (0, 0, 0))], basis=a.basis, unit="Bohr", spin=z % 2, verbose=0)
            overlap = torch.from_numpy(atom.intor_symmetric("int1e_ovlp"))
            blocks[symbol] = bank.promolecular_density_matrix(
                torch.tensor([z]), torch.from_numpy(atom.aoslice_by_atom()), torch.zeros_like(overlap),
                overlap=overlap).numpy()
    fit_pairs = metric_pairs = None
    if a.pairs == "mononuclear":
        metals = [s for s in a.elements if s in METALS]
        ligands = [s for s in a.elements if s not in METALS]
        fit_pairs = [(x, y) for x in ligands for y in ligands]
        fit_pairs += [(m, x) for m in metals for x in ligands] + [(x, m) for m in metals for x in ligands]
        metric_pairs = [(x, y) for i, x in enumerate(ligands) for y in ligands[i:]]
        metric_pairs += [(m, x) for m in metals for x in ligands]
    tick = time.perf_counter()
    tables = build_pair_ri_exchange_tables(
        blocks, basis=a.basis, aux_beta=a.aux_beta, fit_r_max=a.fit_r_max, fit_spacing=a.fit_spacing,
        metric_r_max=a.metric_r_max, metric_spacing=a.metric_spacing, dtype=getattr(torch, a.dtype),
        fit_pairs=fit_pairs, metric_pairs=metric_pairs, long_range=not a.full_range_only,
        log=lambda s: print(f"[{time.perf_counter() - tick:7.1f}s] {s}", flush=True))
    torch.save(tables.state(), a.output)
    print("saved", a.output, f"{time.perf_counter() - tick:.1f}s")


if __name__ == "__main__":
    main()
