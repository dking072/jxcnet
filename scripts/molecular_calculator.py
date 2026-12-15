#!/usr/bin/env python3
"""Energies, forces and excitations of one molecule with the organic or the transition-metal model: a Python API, an ASE
calculator and a command line.  A thin layer over the runtime the tests use (scripts.runtime_model,
scripts.qm9_cs_runtime.GeometryContext, scripts.qm9_cs_tda.QM9TDA, scripts.qm9_cs_excited_force).

Command line (repository root, after ``source test-suite/common/env.sh``)::

    python -m scripts.molecular_calculator $CKPT_DIR/m1_joint_6k.pt molecule.xyz --roots 5 --forces 0 1 \\
        --output result.json
    python -m scripts.molecular_calculator $CKPT_DIR/m3_joint_jlevel_w3.pt complex.xyz --charge 0 --roots 10

``--forces 0 1`` asks for the S0 and S1 forces (state 0 = ground state, k = k-th singlet TDA root).  The geometry is
any file ASE reads (Å).  Both checkpoints carry their learned Coulomb grid (common/env.sh sets ``MLES_J_GRID`` to
the checkpoint of the organic model).  The models are closed-shell
(RKS) here; open shells: scripts/qm9_cs_open_shell.py.

Python::

    from scripts.molecular_calculator import MolecularModel
    m = MolecularModel("m1_joint_6k.pt")
    out = m.compute(numbers, positions_ang, roots=5, force_states=(0, 1))
    out["energy_ha"], out["excitation_energies_ev"], out["forces_ha_per_ang"][1]

ASE::

    atoms.calc = m.ase_calculator(state=1)     # S1 energy (eV) and forces (eV/Å)

Units: energies in Hartree (``*_ha``) or eV (``*_ev``), forces in Hartree/Å.  The total energy includes nuclear
repulsion and the model's dispersion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
BOHR_ANG = 0.529177210903


class MolecularModel:
    """An M1 or M3 checkpoint on the production runtime (settings per model from scripts.runtime_model)."""

    def __init__(self, checkpoint, device="cuda"):
        # GPU4PySCF before torch (shared cuSOLVER). The runtime's reference operators need it, and the trainer modules
        # the model loader imports would otherwise hide it (FOCK_INFERENCE_DISABLE_GPU4PYSCF).
        from gpu4pyscf import dft as _gpu  # noqa: F401
        from scripts.runtime_model import load_runtime_model
        self.model, self.settings, self.options = load_runtime_model(checkpoint, device=device)

    def compute(self, numbers, positions_ang, *, charge=0, roots=0, force_states=(0,), scf_tolerance=5e-7,
                tda_tolerance=1e-5):
        """SCF, ``roots`` singlet TDA roots and the total forces of ``force_states`` (0: ground state; k >= 1: the k-th
        root, which needs roots >= k).  Returns a dict of plain Python values."""
        import torch
        from scripts.qm9_cs_excited_force import ground_and_excited_forces
        from scripts.qm9_cs_runtime import GeometryContext
        from scripts.qm9_cs_tda import QM9TDA
        from scripts.runtime_model import context_options
        excited = sorted(s for s in force_states if s > 0)
        if excited and max(excited) > roots:
            raise ValueError(f"force of state {max(excited)} needs roots >= {max(excited)}")
        ctx = GeometryContext(self.model, [int(z) for z in numbers], np.asarray(positions_ang, dtype=float),
                              charge=int(charge), **context_options(self.settings, self.options))
        scf = ctx.scf(tolerance=scf_tolerance, solver=self.options["solver"],
                      lindep_threshold=self.options.get("lindep"))
        tda = QM9TDA(ctx, scf)
        out: dict = dict(natoms=len(numbers), charge=int(charge))
        amplitudes = torch.zeros(0, 1, 1, device=ctx.device)
        if roots:
            sol = tda.solve(roots=roots, tolerance=tda_tolerance, maximum_subspace=max(160, 24 * roots))
            out["excitation_energies_ev"] = [float(w) * HA_EV for w in sol.eigenvalues]
            if excited:
                amplitudes = sol.eigenvectors[[s - 1 for s in excited]]
        rows, _ = ground_and_excited_forces(ctx, scf, tda, amplitudes)
        out["energy_ha"] = float(rows[0]["ground_energy_ha"])
        forces = {}
        if 0 in force_states:
            if excited:          # the ground force of a call with roots comes from a separate ground-only pass
                ground, _ = ground_and_excited_forces(ctx, scf, tda, torch.zeros(0, 1, 1, device=ctx.device))
                forces[0] = ground[0]["force"]
            else:
                forces[0] = rows[0]["force"]
        for row, s in zip(rows if excited else [], excited):
            out.setdefault("state_energies_ha", {})[s] = float(row["energy_ha"])
            forces[s] = row["force"]
        out["forces_ha_per_ang"] = {s: (np.asarray(_numpy(f)) / BOHR_ANG).tolist() for s, f in forces.items()}
        return out

    def ase_calculator(self, state=0, charge=0, roots=None):
        """ASE calculator of one state (0: ground; k: k-th singlet root): energy in eV, forces in eV/Å."""
        from ase.calculators.calculator import Calculator, all_changes
        model = self

        class _Calc(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                r = model.compute(self.atoms.numbers, self.atoms.positions, charge=charge,
                                  roots=max(state, roots or 0), force_states=(state,))
                e = r["energy_ha"] if state == 0 else r["state_energies_ha"][state]
                self.results = dict(energy=e * HA_EV,
                                    forces=np.asarray(r["forces_ha_per_ang"][state]) * HA_EV)
        return _Calc()


def _numpy(x):
    try:
        return x.detach().double().cpu().numpy()
    except AttributeError:
        return np.asarray(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("geometry", help="any file ase.io.read reads (positions in Å)")
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--roots", type=int, default=0, help="singlet TDA roots")
    p.add_argument("--forces", type=int, nargs="*", default=[0], help="states whose forces to compute (0: ground)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    from ase.io import read
    atoms = read(a.geometry)
    out = MolecularModel(a.checkpoint, device=a.device).compute(atoms.numbers, atoms.positions, charge=a.charge,
                                                                roots=a.roots, force_states=tuple(a.forces))
    text = json.dumps(out, indent=1)
    if a.output:
        a.output.write_text(text)
    print(json.dumps({k: v for k, v in out.items() if k != "forces_ha_per_ang"}, indent=1))


if __name__ == "__main__":
    main()
