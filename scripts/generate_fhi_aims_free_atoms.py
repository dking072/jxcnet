#!/usr/bin/env python
"""Generate species-level spherical free-atom references."""

from __future__ import annotations

import argparse
from pathlib import Path

from model.nao.aims_hartree import FreeAtomReferenceBank
from model.nao.free_atom_reference import build_pyscf_free_atom_tables


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--elements", type=int, nargs="+", default=[1, 6, 8])
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--xc", default="pbe")
    parser.add_argument("--radial-points", type=int, default=2048)
    parser.add_argument("--maximum-radius-bohr", type=float, default=30.0)
    parser.add_argument("--grid-level", type=int, default=7)
    parser.add_argument("--convergence-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--configurations", default=None,
                        help='JSON {"Z": [s, p, d, f]} overriding the spherical-RHF ground configuration per element '
                             )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common = dict(
        basis=args.basis,
        radial_points=args.radial_points,
        maximum_radius_bohr=args.maximum_radius_bohr,
        grid_level=args.grid_level,
        convergence_tolerance=args.convergence_tolerance,
    )
    if args.configurations:
        import json
        from model.nao.free_atom_reference import build_pyscf_free_atom_table
        overrides = {int(k): v for k, v in json.loads(args.configurations).items()}
        tables = {int(z): build_pyscf_free_atom_table(int(z), xc=args.xc, configuration=overrides.get(int(z)),
                                                      **common)
                  for z in sorted(set(args.elements))}
    else:
        tables = build_pyscf_free_atom_tables(
            args.elements,
            xc=args.xc,
            **common,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    FreeAtomReferenceBank(tables).save(str(args.output))
    for number, table in tables.items():
        print(
            f"Z={number:3d} Ne={table.electron_count:7.3f} "
            f"n(Rmax)={float(table.density[-1]):.3e} "
            f"v(Rmax)={float(table.hartree_potential[-1]):.12e}"
        )
    print(args.output)


if __name__ == "__main__":
    main()
