#!/usr/bin/env python3
"""Self-consistent PBEh(40)-rVV10 Gamma-point record plus exact fixed-density component targets.

One periodic water configuration in, one atomic ``.npz`` out.  The record keeps the
W64 revPBE record schema (overlap, hcore, density/Fock/MO arrays, occupied and
low-virtual blocks, total energy and analytic forces) and adds, at the
self-consistent density, each component as (energy, AO operator dE/dP, fixed-P
nuclear force) in the field names of the QM9/water component banks:

    semilocal xc (0.6 PBE-x + PBE-c)     energy_semilocal_xc_ha, v_semilocal_ao, force_semilocal_fixed_p_ha_per_bohr
    exact exchange (0.40, trunc. 6 A)    energy_exact_exchange_weighted_ha, v_exact_exchange_weighted_ao,
                                         force_exchange_weighted_fixed_p_ha_per_bohr, k_truncated_unit_ao
    rVV10                                energy_rvv10_ha, v_rvv10_ao, force_rvv10_fixed_p_ha_per_bohr
    Hartree                              energy_hartree_ha, coulomb (J AO), force_hartree_fixed_p_ha_per_bohr
    core (T + GTH local + nonlocal)      energy_one_electron_ha, hcore, force_core_fixed_p_ha_per_bohr
    ion-ion (Ewald)                      energy_nuclear_repulsion_ha, force_nuclear_ha_per_bohr
    Pulay (energy-weighted DM)           force_pulay_ha_per_bohr, energy_weighted_density_matrix

Each operator also has its occupied-virtual and low-virtual-virtual projections
(``*_ov``, ``*_vv_low``).  Closure (energy, Fock, force) is checked and stored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

BOHR_ANG = 0.529177210903
HA_BOHR_TO_MEV_ANG = 27211.386245988 / BOHR_ANG
N_LOW_VIRTUAL = 64


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _read_geometry(args):
    if args.geometry_npz:
        with np.load(args.geometry_npz, allow_pickle=False) as z:
            numbers = np.asarray(z["atomic_numbers"], dtype=np.int64)
            pos = np.asarray(z["positions_angstrom"], dtype=np.float64)
            lat = np.asarray(z["cell_angstrom"], dtype=np.float64)
            meta = json.loads(str(z["metadata_json"])) if "metadata_json" in z.files else {}
        return numbers, pos, lat, {"geometry_source": str(args.geometry_npz), "source_metadata_keys": sorted(meta)}
    from ase.io import read

    atoms = read(args.xyz, index=args.xyz_index)
    return (atoms.get_atomic_numbers().astype(np.int64), atoms.get_positions(), np.asarray(atoms.cell[:]),
            {"geometry_source": f"{args.xyz}@{args.xyz_index}", "info": {k: str(v) for k, v in atoms.info.items()}})


def _release_gpu():
    import gc

    import cupy as cp

    gc.collect()
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()


def _gpu_name():
    import cupy as cp

    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def _wrap(positions, lattice):
    frac = positions @ np.linalg.inv(lattice)
    return (frac % 1.0) @ lattice


def _project(op, c_occ, c_vir):
    return c_occ.T @ op @ c_vir, c_vir.T @ op @ c_vir


def run(args):
    import cupy as cp
    from pyscf.pbc import dft

    from scripts.pbeh40_rvv10_periodic import METHOD_ID, PBEh40RVV10, Contract, build_cell

    t_start = time.perf_counter()
    numbers, positions, lattice, geo_meta = _read_geometry(args)
    positions = _wrap(positions, lattice)
    contract = Contract(basis=args.basis, pseudo=str(args.pseudo), precision=args.precision,
                        exx_ke_cutoff_ha=args.exx_cutoff, rvv10_ke_cutoff_ha=args.vdw_cutoff,
                        rvv10_kernel=str(args.rvv10_kernel), mesh=args.mesh, pair_budget_gb=args.pair_budget_gb)
    cell = build_cell(numbers, positions, lattice, contract, charge=args.charge, spin=0,
                      verbose=args.verbose, max_memory_mb=args.max_memory_mb)
    nwat = int((numbers == 8).sum())
    ev = PBEh40RVV10(cell, contract, verbose=args.verbose)
    log = {"mesh": [int(v) for v in ev.ni.mesh], "exx_mesh": [int(v) for v in ev.exx_mesh],
           "vdw_mesh": [int(v) for v in ev.vdw_mesh], "nao": int(cell.nao_nr()), "nelectron": int(cell.nelectron)}
    # the truncated-Coulomb exchange is the CP2K one (no point sees two images of another) only while R_c is within
    # the cell's inscribed sphere (half its smallest perpendicular width, any lattice); smaller cells are recorded
    # with the lattice-summed kernel and flagged
    from model.periodic.periodic_lattice import inscribed_radius, perpendicular_widths
    log["perpendicular_widths_angstrom"] = [round(float(v), 6) for v in perpendicular_widths(lattice)]
    log["exx_rcut_within_inscribed_sphere"] = bool(contract.exx_rcut_angstrom <= inscribed_radius(lattice) + 1e-9)
    if not log["exx_rcut_within_inscribed_sphere"]:
        print(json.dumps({"event": "warning", "message": f"R_c = {contract.exx_rcut_angstrom} A exceeds the inscribed "
                                                         f"radius {inscribed_radius(lattice):.3f} A"}), flush=True)
    print(json.dumps({"event": "setup", **log}), flush=True)

    # Stage 1: semilocal PBE pre-SCF (multigrid only) for the initial density.
    t0 = time.perf_counter()
    dm0 = None
    if args.guess_npz:
        with np.load(args.guess_npz) as z:
            dm0 = np.asarray(z["density_matrix"])
    else:
        pre = dft.RKS(cell).to_gpu().multigrid_numint(mesh=cell.mesh)
        pre.xc = "PBE"
        pre.conv_tol = 1e-6
        pre.conv_tol_grad = 1e-3
        pre.max_cycle = 60
        pre.verbose = args.verbose
        pre.kernel()
        dm0 = pre.make_rdm1()
        log["pre_scf"] = {"converged": bool(pre.converged), "energy": float(pre.e_tot),
                          "seconds": time.perf_counter() - t0}
        del pre
    print(json.dumps({"event": "pre_scf", **log.get("pre_scf", {})}), flush=True)

    # Stage 2: PBEh(40)-rVV10 SCF with ACE exchange.
    mf = ev.install_veff()
    mf.conv_tol = args.conv_tol
    mf.conv_tol_grad = args.conv_tol_grad
    mf.max_cycle = args.max_cycle
    cycles = []

    def callback(env):
        cycles.append({"cycle": int(env.get("cycle", -1)), "e_tot": float(env.get("e_tot", np.nan)),
                       "norm_gorb": float(env.get("norm_gorb", np.nan)) if env.get("norm_gorb") is not None else None,
                       "t": time.perf_counter() - t0})
        print(json.dumps({"event": "scf_cycle", **cycles[-1]}), flush=True)

    mf.callback = callback
    t0 = time.perf_counter()
    if args.coarse_exx_cutoff > 0:
        # Pre-converge with exchange on a coarse mesh (cheap), then finish on the production mesh.
        coarse = ev.use_coarse_exchange(args.coarse_exx_cutoff)
        mf.conv_tol, mf.conv_tol_grad = 1e-7, args.coarse_conv_tol_grad
        mf.kernel(dm0=cp.asarray(dm0))
        log["coarse_scf"] = {"mesh": list(map(int, coarse)), "converged": bool(mf.converged),
                             "cycles": len(cycles), "seconds": time.perf_counter() - t0}
        print(json.dumps({"event": "coarse_scf", **log["coarse_scf"]}), flush=True)
        dm0 = mf.make_rdm1()
        ev.use_coarse_exchange(None)
        mf.conv_tol, mf.conv_tol_grad = args.conv_tol, args.conv_tol_grad
    e_scf = float(mf.kernel(dm0=cp.asarray(dm0)))
    t_scf = time.perf_counter() - t0
    if not mf.converged:
        raise RuntimeError("PBEh(40)-rVV10 SCF did not converge")
    mo_occ = cp.asnumpy(mf.mo_occ)
    occ = mo_occ > 0
    nocc = int(occ.sum())
    mo_scf = cp.asarray(mf.mo_coeff)
    c_occ = mo_scf[:, occ]
    c_vir = mo_scf[:, ~occ]
    dm = (c_occ * 2.0) @ c_occ.T
    s = ev.overlap()

    # Components at the converged density.
    t0 = time.perf_counter()
    state = ev.exchange_state(coeff=c_occ, weights=np.full(nocc, 2.0))
    comp_x = ev.exchange_full(state, mo_scf, with_gradient=True, reuse_columns=np.nonzero(occ)[0])
    comp_sl = ev.semilocal(dm, with_gradient=True)
    comp_nl = ev.rvv10(dm, with_gradient=True)
    comp_j = ev.hartree(dm, with_gradient=True)
    comp_core = ev.core(dm, with_gradient=True)
    e_nuc, g_nuc = ev.nuclear()
    t_components = time.perf_counter() - t0

    fock = comp_core.operator + comp_j.operator + comp_sl.operator + comp_x.operator + comp_nl.operator
    fock = 0.5 * (fock + fock.T)
    # Canonicalize inside the SCF occupied / virtual spaces with the exact (full-K) Fock.
    eo, uo = cp.linalg.eigh(c_occ.T @ fock @ c_occ)
    evv, uv = cp.linalg.eigh(c_vir.T @ fock @ c_vir)
    c_occ = c_occ @ uo
    c_vir = c_vir @ uv
    mo_coeff = cp.concatenate([c_occ, c_vir], axis=1)
    mo_energy = cp.concatenate([eo, evv])
    mo_occ_sorted = np.concatenate([np.full(nocc, 2.0), np.zeros(c_vir.shape[1])])
    g_pulay, dme0 = ev.pulay_gradient(mo_energy, mo_coeff, mo_occ_sorted)
    fock_ov_full = c_occ.T @ fock @ c_vir
    fock_scf = cp.asarray(mf.get_fock(dm=dm)) if args.check_scf_fock else None

    e_parts = {"one_electron": comp_core.energy, "hartree": comp_j.energy, "semilocal": comp_sl.energy,
               "exchange": comp_x.energy, "rvv10": comp_nl.energy, "nuclear": e_nuc}
    e_sum = float(sum(e_parts.values()))
    g_parts = {"core": comp_core.gradient, "hartree": comp_j.gradient, "semilocal": comp_sl.gradient,
               "exchange": comp_x.gradient, "rvv10": comp_nl.gradient, "nuclear": g_nuc, "pulay": g_pulay}
    g_total = sum(g_parts.values())
    forces_total = -g_total
    gap = float(evv[0] - eo[-1])
    nelec_ps = float(cp.vdot(dm, s).real)
    closure = {
        "energy_scf_ha": e_scf, "energy_component_sum_ha": e_sum, "energy_closure_ha": e_sum - e_scf,
        "electrons_tr_ps": nelec_ps, "electrons_multigrid": comp_sl.info["integrated_electrons"],
        "electrons_vdw_mesh": comp_nl.info["integrated_electrons"],
        "fock_ov_max_ha": float(cp.abs(fock_ov_full).max()),
        "homo_lumo_gap_ev": gap * 27.211386245988,
        "net_force_ha_per_bohr": np.abs(forces_total.sum(0)).max().item(),
        "rvv10_saturated_fraction": comp_nl.info["saturated_fraction"],
        "rvv10_min_density": comp_nl.info["min_density"],
    }
    if fock_scf is not None:
        closure["scf_fock_vs_component_fock_occ_max_ha"] = float(cp.abs((fock_scf - fock) @ c_occ).max())
    print(json.dumps({"event": "closure", **closure}), flush=True)
    if abs(closure["energy_closure_ha"]) > 1e-7:
        raise RuntimeError(f"energy closure failed: {closure['energy_closure_ha']}")
    if abs(nelec_ps - cell.nelectron) > 1e-6:
        raise RuntimeError("electron count failed")

    c_occ_h = cp.asnumpy(c_occ)
    c_low = cp.asnumpy(c_vir[:, :N_LOW_VIRTUAL])
    h = lambda a: cp.asnumpy(a)  # noqa: E731
    arrays = {
        "atomic_numbers": numbers.astype(np.int32),
        "positions_angstrom": positions,
        "fractional_positions": (positions @ np.linalg.inv(lattice)) % 1.0,
        "cell_angstrom": lattice,
        "cell_bohr": lattice / BOHR_ANG,
        "volume_angstrom3": np.asarray(abs(np.linalg.det(lattice))),
        "charge": np.asarray(args.charge, dtype=np.int32),
        "spin": np.asarray(0, dtype=np.int32),
        "basis_id": np.asarray(args.basis),
        "overlap": h(s),
        "hcore": h(comp_core.operator),
        "density_matrix": h(dm),
        "fock_matrix": h(fock),
        "mo_coeff": h(mo_coeff),
        "mo_energy": h(mo_energy),
        "mo_occ": mo_occ_sorted,
        "occupied_coeff": c_occ_h,
        "low_virtual_coeff": c_low,
        "fock_ov": c_occ_h.T @ h(fock) @ c_low,
        "fock_vv_low": c_low.T @ h(fock) @ c_low,
        "energy_total_ha": np.asarray(e_scf),
        "energy_pbeh40_rvv10_ha": np.asarray(e_scf),
        "forces_total_ha_per_bohr": forces_total,
        "forces_ha_per_ang": forces_total / BOHR_ANG,
        "energy_one_electron_ha": np.asarray(comp_core.energy),
        "force_core_fixed_p_ha_per_bohr": -comp_core.gradient,
        "energy_hartree_ha": np.asarray(comp_j.energy),
        "coulomb": h(comp_j.operator),
        "force_hartree_fixed_p_ha_per_bohr": -comp_j.gradient,
        "energy_semilocal_xc_ha": np.asarray(comp_sl.energy),
        "v_semilocal_ao": h(comp_sl.operator),
        "force_semilocal_fixed_p_ha_per_bohr": -comp_sl.gradient,
        "energy_exact_exchange_weighted_ha": np.asarray(comp_x.energy),
        "v_exact_exchange_weighted_ao": h(comp_x.operator),
        "k_truncated_unit_ao": h(comp_x.info["k_unit_ao"]),
        "force_exchange_weighted_fixed_p_ha_per_bohr": -comp_x.gradient,
        "energy_rvv10_ha": np.asarray(comp_nl.energy),
        "v_rvv10_ao": h(comp_nl.operator),
        "force_rvv10_fixed_p_ha_per_bohr": -comp_nl.gradient,
        "energy_nuclear_repulsion_ha": np.asarray(e_nuc),
        "force_nuclear_ha_per_bohr": -g_nuc,
        "force_pulay_ha_per_bohr": -g_pulay,
        "energy_weighted_density_matrix": h(dme0),
    }
    for name, op in (("semilocal", comp_sl.operator), ("exact_exchange_weighted", comp_x.operator),
                     ("rvv10", comp_nl.operator), ("hartree", comp_j.operator), ("core", comp_core.operator)):
        ov, vv = _project(h(op), c_occ_h, c_low)
        arrays[f"target_{name}_ov"] = ov
        arrays[f"target_{name}_vv_low"] = vv
    metadata = {
        "schema": 1, "method_id": METHOD_ID, "contract": contract.as_dict(), "water_count": nwat,
        "boundary": "periodic-3d-gamma", "restricted": True,
        "functional": "PBEh(40)-rVV10: 0.6 PBE-x + PBE-c + 0.40 HF(truncated Coulomb R_c=6 A) + rVV10(b=5.3,C=0.0093)",
        "exchange_convention": ("Gamma-point periodic exchange with v(G)=4pi(1-cos(G Rc))/G^2, v(0)=2pi Rc^2, "
                                "Rc=6.0 A (CP2K TRUNCATED); uniform-mesh FFT pair densities"),
        "rvv10_convention": "CP2K qs_dispersion_nonloc rVV10 (RPS interpolation) on the Fourier-truncated density",
        "operator_convention": "dE/dP for the total density matrix P (= restricted Fock contribution)",
        "force_convention": "-dE/dR at fixed AO density matrix; forces_total = sum(components)+nuclear+pulay",
        "energy_parts_ha": e_parts, "closure": closure, "scf_cycles": cycles, "scf_seconds": t_scf,
        "component_seconds": t_components, "timings": ev.timings, "setup": log, **geo_meta,
        "conv_tol": args.conv_tol, "conv_tol_grad": args.conv_tol_grad,
        "generator_sha256": _sha(Path(__file__)),
        "component_module_sha256": _sha(Path(__file__).with_name("pbeh40_rvv10_periodic.py")),
        "rvv10_module_sha256": _sha(Path(__file__).with_name("periodic_rvv10_cp2k.py")),
        "exx_module_sha256": _sha(Path(__file__).with_name("periodic_truncated_exx.py")),
        "pseudo_sha256": _sha(Path(args.pseudo)),
        "host": os.uname().nodename,
        "gpu": _gpu_name(),
    }
    import gpu4pyscf
    import pyscf

    metadata["gpu4pyscf"] = gpu4pyscf.__version__
    metadata["pyscf"] = pyscf.__version__

    if args.fd_atoms:
        metadata["force_fd"] = finite_difference_total(args, ev, cell, contract, dm, forces_total, numbers,
                                                        positions, lattice)
    if args.component_fd:
        metadata["component_fd"] = component_fd(
            ev, cell, contract, dm, c_occ, nocc, numbers, positions, lattice, {k: -v for k, v in g_parts.items()},
            {"semilocal": comp_sl.operator, "rvv10": comp_nl.operator, "hartree": comp_j.operator,
             "core": comp_core.operator, "exchange": comp_x.operator})
    metadata["wall_seconds"] = time.perf_counter() - t_start
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True, default=float))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, prefix=args.output.name + ".", suffix=".tmp",
                                     delete=False) as fh:
        tmp = Path(fh.name)
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
        tmp.replace(args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps({"event": "written", "output": str(args.output), "energy": e_scf, "gap_ev": closure[
        "homo_lumo_gap_ev"], "wall_seconds": metadata["wall_seconds"], "timings": ev.timings}, default=float), flush=True)


def _displaced_evaluator(contract, numbers, positions, lattice, atom, xyz, step_bohr, verbose=0):
    from scripts.pbeh40_rvv10_periodic import PBEh40RVV10, build_cell

    pos = positions.copy()
    pos[atom, xyz] += step_bohr * BOHR_ANG
    cell = build_cell(numbers, pos, lattice, contract, verbose=verbose)
    return PBEh40RVV10(cell, contract, verbose=verbose)


def finite_difference_total(args, ev, cell, contract, dm, forces, numbers, positions, lattice):
    """Central differences of the re-converged total energy for selected coordinates."""
    import cupy as cp

    rows = []
    for atom in args.fd_atoms:
        for xyz in args.fd_xyz:
            e = []
            for sg in (1, -1):
                ev2 = _displaced_evaluator(contract, numbers, positions, lattice, atom, xyz, sg * args.fd_step,
                                           args.verbose)
                mf2 = ev2.install_veff()
                mf2.conv_tol = min(args.conv_tol, 1e-11)
                mf2.conv_tol_grad = min(args.conv_tol_grad, 1e-7)
                mf2.max_cycle = args.max_cycle
                e.append(float(mf2.kernel(dm0=cp.asarray(dm))))
                mf2.get_veff = None
                del mf2, ev2
                _release_gpu()
            fd = -(e[0] - e[1]) / (2 * args.fd_step)
            rows.append({"atom": atom, "xyz": xyz, "fd_force": fd, "analytic_force": float(forces[atom, xyz]),
                         "error_mev_per_ang": (fd - float(forces[atom, xyz])) * HA_BOHR_TO_MEV_ANG})
            print(json.dumps({"event": "fd_total", **rows[-1]}), flush=True)
    return rows


def component_fd(ev, cell, contract, dm, c_occ, nocc, numbers, positions, lattice, forces, operators):
    """Fixed-P finite differences: operator FD along a low-rank symmetric direction, and force FD
    for one Cartesian coordinate, for every component."""
    import cupy as cp

    from scripts.periodic_truncated_exx import orbitals_from_density

    out = {}
    rng = np.random.default_rng(3)
    nao = dm.shape[0]
    u = rng.standard_normal((nao, 3))
    v = rng.standard_normal((nao, 3))
    d = cp.asarray(1e-3 * (u @ v.T + v @ u.T))
    eps = 1e-2

    def ex_energy(e, p):
        c, w = orbitals_from_density(cp.asnumpy(p), cp.asnumpy(e.overlap()), 1e-13, keep_negative=True)
        return contract.exx_fraction * e.exx.apply_occupied(c, w).energy_unit_fraction

    energy = {"semilocal": lambda e, p: e.semilocal(p).energy, "rvv10": lambda e, p: e.rvv10(p).energy,
              "hartree": lambda e, p: e.hartree(p).energy, "core": lambda e, p: e.core(p).energy,
              "exchange": ex_energy}
    for name, f in energy.items():
        ep, em = f(ev, dm + eps * d), f(ev, dm - eps * d)
        out[f"operator_{name}"] = {"fd": (ep - em) / (2 * eps), "analytic": float(cp.vdot(operators[name], d).real)}
    atom, xyz, h = 0, 0, 1e-3
    vals = {k: [] for k in energy}
    for sg in (1, -1):
        e2 = _displaced_evaluator(contract, numbers, positions, lattice, atom, xyz, sg * h)
        for k in ("semilocal", "rvv10", "hartree", "core"):
            vals[k].append(energy[k](e2, dm))
        vals["exchange"].append(contract.exx_fraction
                                * e2.exx.apply_occupied(c_occ, np.full(nocc, 2.0)).energy_unit_fraction)
        del e2
        _release_gpu()
    for k, val in vals.items():
        out[f"force_{k}"] = {"fd": -(val[0] - val[1]) / (2 * h), "analytic": float(forces[k][atom, xyz])}
    print(json.dumps({"event": "component_fd", **out}, default=float), flush=True)
    return out


def main():
    from scripts.periodic_rvv10_cp2k import CP2K_KERNEL
    from scripts.pbeh40_rvv10_periodic import DEFAULT_BASIS, DEFAULT_PSEUDO

    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--geometry-npz", type=Path)
    g.add_argument("--xyz", type=Path)
    p.add_argument("--xyz-index", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--basis", default=DEFAULT_BASIS)
    p.add_argument("--pseudo", type=Path, default=DEFAULT_PSEUDO)
    p.add_argument("--rvv10-kernel", type=Path, default=Path(CP2K_KERNEL))
    p.add_argument("--precision", type=float, default=1e-12)
    p.add_argument("--mesh", type=int, nargs=3)
    p.add_argument("--exx-cutoff", type=float, default=150.0, help="exchange FFT mesh cutoff (Ha)")
    p.add_argument("--vdw-cutoff", type=float, default=450.0, help="rVV10 mesh cutoff (Ha); CP2K uses 200 Ha (400 Ry)")
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--conv-tol", type=float, default=1e-10)
    p.add_argument("--conv-tol-grad", type=float, default=1e-6)
    p.add_argument("--max-cycle", type=int, default=60)
    p.add_argument("--coarse-exx-cutoff", type=float, default=50.0,
                   help="pre-converge the SCF with exchange on this coarse mesh (Ha); 0 disables")
    p.add_argument("--coarse-conv-tol-grad", type=float, default=1e-4)
    p.add_argument("--max-memory-mb", type=int, default=60000)
    p.add_argument("--pair-budget-gb", type=float, default=3.0, help="GPU memory for one batch of pair FFTs")
    p.add_argument("--guess-npz", type=Path)
    p.add_argument("--check-scf-fock", action="store_true")
    p.add_argument("--fd-atoms", type=int, nargs="*", default=[])
    p.add_argument("--fd-xyz", type=int, nargs="*", default=[0])
    p.add_argument("--fd-step", type=float, default=2e-3, help="bohr")
    p.add_argument("--component-fd", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--verbose", type=int, default=0)
    args = p.parse_args()
    if args.skip_existing and args.output.is_file():
        print(json.dumps({"event": "skip", "output": str(args.output)}))
        return
    run(args)


if __name__ == "__main__":
    import gpu4pyscf  # noqa: F401  (import before torch, per project convention)

    main()
