#!/usr/bin/env python3
"""Offline build of the pair-atomic RI K0 tables for periodic GTH cells (PBEh(40)-rVV10 water; HSE06 MatPES).

P0 blocks are the spherical fractional-occupation GTH atoms of scripts/periodic_atomic_reference.py.  The tables are
those of model/hybrid/pair_ri_exchange.py (product fits in the full Coulomb metric, full-range auxiliary
metric); the truncated (R_c = 6 A) kernel is not tabulated: K[P0_C] couples only products that overlap the compact
valence natural orbitals of C, whose separations stay well inside R_c (checked against the exact uniform-mesh
truncated exchange, scripts/periodic_pair_ri_k0.py).  PySCF integrals are used here only.

HSE06 (--omega -0.11, PySCF's sign for the short-range erfc(w r)/r kernel): the second ("long_range") channel is
then the short-range one, K_SR[P0] = operator channel (0, 1); its metric decays to 6e-8 of the block scale by
35 bohr (--metric-r-max 35), so the runtime's multipole continuation adds nothing.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("--basis", default="gth-dzvp")
    p.add_argument("--pseudo", type=Path, default=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"),
                   help="CP2K potential file or a PySCF name (gth-pbe)")
    p.add_argument("--omega", type=float, default=0.2,
                   help="second channel: erf(w r)/r for w > 0, erfc(|w| r)/r for w < 0 (HSE06: -0.11)")
    p.add_argument("--xc", default="pbe0", help="functional of the reference atoms")
    p.add_argument("--elements", nargs="+", default=["H", "O"])
    p.add_argument("--aux-beta", type=float, default=1.7)
    p.add_argument("--fit-r-max", type=float, default=16.0)
    p.add_argument("--fit-spacing", type=float, default=0.05)
    p.add_argument("--metric-r-max", type=float, default=25.0)
    p.add_argument("--metric-spacing", type=float, default=0.05)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    from pyscf import lib
    lib.num_threads(a.threads)
    from model.hybrid.pair_ri_exchange import build_pair_ri_exchange_tables
    from scripts.periodic_atomic_reference import atomic_density
    blocks = {s: atomic_density(s, a.basis, a.pseudo, a.xc) for s in a.elements}
    tick = time.perf_counter()
    tables = build_pair_ri_exchange_tables(
        blocks, basis=a.basis, aux_beta=a.aux_beta, omega=a.omega, fit_r_max=a.fit_r_max, fit_spacing=a.fit_spacing,
        metric_r_max=a.metric_r_max, metric_spacing=a.metric_spacing,
        log=lambda s: print(f"[{time.perf_counter() - tick:7.1f}s] {s}", flush=True))
    state = tables.state()
    state["reference"] = dict(basis=a.basis, pseudo=str(a.pseudo), xc=a.xc, atoms="spherical fractional occupation",
                              omega=a.omega)
    torch.save(state, a.output)
    print("saved", a.output, f"{time.perf_counter() - tick:.1f}s")


if __name__ == "__main__":
    main()
