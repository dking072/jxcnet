"""Lowest triplet TDA roots of the reference (GPU4PySCF B3LYP/def2-TZVP, grid level 4), re-solved from the occupied
orbitals stored in the labels of tmQM complexes.

    python -m scripts.resolve_tm_reference_triplets LABELS OUT CODES

LABELS is the directory of the label files (<code>.npz), CODES a comma-separated list.  The SCF restarts from the
stored density and the triplet TDA is solved with 1, 3 and 12 roots, all roots kept (a negative root is a triplet
instability of the closed-shell state).  The record holds, next to the new roots, the roots stored in the label.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from scripts.generate_tm_teacher_labels import HA_EV, XC, backend, build_mol, host


def main():
    labels, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    codes = sys.argv[3].split(",")
    xp, dft, tda_class = backend("gpu")
    import gpu4pyscf
    from pyscf.data.elements import ELEMENTS

    out = dict(gpu4pyscf=gpu4pyscf.__version__)
    for code in codes:
        label = np.load(labels / f"{code}.npz")
        meta = json.loads(str(label["meta"]))
        mol = build_mol([ELEMENTS[int(z)] for z in label["numbers"]], np.asarray(label["positions_ang"]),
                        int(meta["charge"]), "def2-tzvp")
        mf = dft.RKS(mol, xc=XC)
        mf.grids.level = 4
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-10, 3e-6, 100
        c = np.asarray(label["mo_coeff_occ"])
        dm0 = 2.0 * c @ c.T
        tick = time.time()
        mf.kernel(dm0=xp.asarray(dm0))
        eps = np.sort(host(mf.mo_energy))
        nocc = mol.nelectron // 2
        rec = dict(natoms=int(mol.natm), nao=int(mol.nao), scf_converged=bool(mf.converged), e_tot=float(mf.e_tot),
                   stored_scf=meta.get("scf_attempts"),
                   density_change_max=float(np.abs(host(mf.make_rdm1()) - dm0).max()),
                   homo_ev=float(eps[nocc - 1]) * HA_EV, lumo_ev=float(eps[nocc]) * HA_EV,
                   stored_gap_ev=meta.get("homo_lumo_gap_ev"), stored_triplets_ev=meta.get("tda_triplet_ev"),
                   scf_seconds=round(time.time() - tick, 1))
        print(code, "scf", json.dumps(rec), flush=True)
        for n in (1, 3, 12):
            tick = time.time()
            td = tda_class(mf)
            td.singlet = False
            td.nstates = n
            td.positive_eig_threshold = -np.inf
            td.kernel()
            rec[f"roots{n}"] = dict(ev=[float(e) * HA_EV for e in host(td.e).ravel()],
                                    converged=[bool(x) for x in np.atleast_1d(host(td.converged)).ravel()],
                                    seconds=round(time.time() - tick, 1))
            print(code, f"roots{n}", json.dumps(rec[f"roots{n}"]), flush=True)
            out[code] = rec
            out_path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
