"""wB97X-D/def2-SVPD teacher of M1: tight GPU4PySCF / PySCF SCF of one molecule and its record (density, MOs,
component operators and fixed-density component forces), plus the atomic record writers shared by the QM9 label
generators (scripts/generate_qm9_wb97xd_bank.py and the K0 / SL0 / J0 reference banks).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from model.hybrid.chg_dispersion import chg_dispersion
from model.pbe_operator.targets import symmetric_power


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _molecule(
    numbers: np.ndarray,
    positions: np.ndarray,
    basis: str,
    *,
    charge: int = 0,
    spin: int = 0,
):
    from pyscf import gto

    return gto.M(
        atom=[
            (int(number), tuple(float(value) for value in position))
            for number, position in zip(numbers, positions, strict=True)
        ],
        unit="Angstrom",
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        cart=False,
        verbose=0,
    )



_XC_LIBXC = "wb97xd"


_METHOD_NAME = "omegaB97X-D"


_OMEGA_BOHR_INV = 0.2


_SHORT_RANGE_HF = 0.222036


_LONG_RANGE_HF = 1.0


def _as_numpy(value) -> np.ndarray:
    """Transfer a CPU/CuPy quantity to a NumPy float64 array."""

    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value, dtype=np.float64)


def _basis_hash(molecule) -> str:
    payload = json.dumps(molecule._basis, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False) + "\n")
    temporary.replace(path)


def _ao_order_hash(molecule) -> str:
    payload = json.dumps(list(molecule.ao_labels()), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _mean_field(molecule, args):
    if args.backend == "cpu":
        from pyscf import dft

        mean_field = dft.RKS(molecule)
    elif args.backend == "gpu":
        from gpu4pyscf.dft import rks

        mean_field = rks.RKS(molecule)
    else:  # pragma: no cover - argparse owns the public choices
        raise ValueError(f"unsupported backend {args.backend}")
    mean_field.xc = _XC_LIBXC
    mean_field.grids.level = args.grid_level
    try:
        from pyscf import dft

        mean_field.grids.prune = dft.gen_grid.nwchem_prune
    except AttributeError:
        pass
    mean_field.small_rho_cutoff = 0.0
    mean_field.conv_tol = args.conv_tol
    mean_field.conv_tol_grad = args.conv_tol_grad
    mean_field.max_cycle = args.max_cycle
    mean_field.max_memory = args.max_memory_mb
    mean_field.direct_scf_tol = args.direct_scf_tol
    mean_field.verbose = args.verbose
    return mean_field


def _converge(mean_field, args, initial_density=None):
    energy = float(mean_field.kernel(dm0=initial_density))
    fallback = "none"
    if not mean_field.converged:
        fallback = "damped"
        mean_field.level_shift = 0.2
        mean_field.damp = 0.2
        energy = float(mean_field.kernel(dm0=mean_field.make_rdm1()))
    if not mean_field.converged and args.backend == "cpu":
        fallback = "newton"
        second_order = mean_field.newton()
        second_order.conv_tol = args.conv_tol
        second_order.conv_tol_grad = args.conv_tol_grad
        second_order.max_cycle = args.max_cycle
        second_order.max_memory = args.max_memory_mb
        energy = float(second_order.kernel(dm0=mean_field.make_rdm1()))
        if second_order.converged:
            mean_field = second_order
    if not mean_field.converged:
        raise RuntimeError(
            "omegaB97X-D electronic SCF did not converge after fallbacks"
        )
    mean_field.level_shift = 0.0
    mean_field.damp = 0.0
    return mean_field, energy, fallback


def _hybrid_record(
    numbers: np.ndarray,
    positions_ang: np.ndarray,
    args,
    initial_density: np.ndarray | None = None,
):
    import pyscf
    from pyscf import dft
    from pyscf.data.nist import BOHR

    if args.spin != 0:
        raise NotImplementedError(
            "the initial aspirin bank is a closed-shell RKS authority; "
            "open-shell response labels belong in the later HVP bank"
        )
    molecule = _molecule(
        numbers,
        positions_ang,
        args.basis,
        charge=args.charge,
        spin=args.spin,
    )
    overlap = _as_numpy(molecule.intor_symmetric("int1e_ovlp"))
    overlap_eigenvalues = np.linalg.eigvalsh(overlap)
    if overlap_eigenvalues[0] <= args.minimum_overlap_eigenvalue:
        raise RuntimeError(
            "def2-SVPD overlap eigenvalue below fixed bank threshold: "
            f"{overlap_eigenvalues[0]:.6e}"
        )

    mean_field = _mean_field(molecule, args)
    if initial_density is not None and args.backend == "gpu":
        import cupy as cp

        initial_density = cp.asarray(initial_density)
    mean_field, energy_kernel, fallback = _converge(
        mean_field, args, initial_density=initial_density
    )
    density_total_device = mean_field.make_rdm1()
    density_total = _as_numpy(density_total_device)
    p_alpha = 0.5 * density_total
    p_beta = 0.5 * density_total

    hcore_device = mean_field.get_hcore()
    hcore = _as_numpy(hcore_device)
    # A fresh full-density Veff exposes the actual J and weighted K used by
    # the converged GKS operator without any damping/level-shift terms.
    veff_device = mean_field.get_veff(
        molecule,
        density_total_device,
        dm_last=0,
        vhf_last=0,
    )
    veff = _as_numpy(veff_device)
    # Re-evaluate the scalar authority from the exact same converged density
    # and freshly rebuilt Veff used for the serialized operator.  A damped
    # fallback can otherwise leave the last kernel return and fresh Veff at
    # the 1e-7 Ha level despite an internally consistent record.
    energy_electronic = float(
        mean_field.energy_tot(
            dm=density_total_device,
            h1e=hcore_device,
            vhf=veff_device,
        )
    )
    coulomb = _as_numpy(mean_field.get_j(molecule, density_total_device))
    if hasattr(veff_device, "vk"):
        # CPU PySCF tags separate J and the total-density weighted K.
        weighted_k_alpha_authority = 0.5 * _as_numpy(veff_device.vk)
    elif args.backend == "gpu" and hasattr(veff_device, "vj"):
        # GPU4PySCF tags its combined HF contribution J-K/2 as ``vj``.
        # With a closed-shell total density, K_weighted[P_alpha] is therefore
        # J - (J-K/2).
        weighted_k_alpha_authority = coulomb - _as_numpy(veff_device.vj)
    else:
        raise RuntimeError("SCF authority did not expose its weighted exchange")
    fock = hcore + veff
    v_xck = fock - hcore - coulomb

    k_sr_alpha = _as_numpy(
        mean_field.get_k(
            molecule,
            0.5 * density_total_device,
            omega=-_OMEGA_BOHR_INV,
        )
    )
    k_lr_alpha = _as_numpy(
        mean_field.get_k(
            molecule,
            0.5 * density_total_device,
            omega=_OMEGA_BOHR_INV,
        )
    )
    weighted_k_alpha = (
        _SHORT_RANGE_HF * k_sr_alpha + _LONG_RANGE_HF * k_lr_alpha
    )
    weighted_exchange_error = float(
        np.max(np.abs(weighted_k_alpha - weighted_k_alpha_authority))
    )
    if weighted_exchange_error > args.operator_tolerance:
        raise RuntimeError(
            "SR/LR exchange does not reconstruct PySCF weighted exchange: "
            f"{weighted_exchange_error:.3e} Ha"
        )

    range_closure_error = np.nan
    if args.audit_full_k:
        k_full_alpha = _as_numpy(
            mean_field.get_k(molecule, 0.5 * density_total_device)
        )
        range_closure_error = float(
            np.max(np.abs(k_full_alpha - k_sr_alpha - k_lr_alpha))
        )
        if range_closure_error > args.operator_tolerance:
            raise RuntimeError(
                "full/SR/LR exchange range closure failed: "
                f"{range_closure_error:.3e} Ha"
            )

    v_semilocal = v_xck + weighted_k_alpha
    semilocal_reconstruction = (
        hcore + coulomb + v_semilocal - weighted_k_alpha
    )
    fock_reconstruction_error = float(
        np.max(np.abs(semilocal_reconstruction - fock))
    )
    if fock_reconstruction_error > args.operator_tolerance:
        raise RuntimeError(
            "hybrid Fock reconstruction failed: "
            f"{fock_reconstruction_error:.3e} Ha"
        )

    gradient_driver = mean_field.nuc_grad_method()
    if hasattr(gradient_driver, "grid_response"):
        gradient_driver.grid_response = True
    gradient_electronic = _as_numpy(gradient_driver.kernel())
    dispersion = chg_dispersion(
        numbers,
        np.asarray(positions_ang, dtype=np.float64) / BOHR,
    )
    energy_dispersion = dispersion.energy_ha
    energy_total = energy_electronic + energy_dispersion
    forces_electronic = -gradient_electronic / BOHR
    forces_dispersion = -dispersion.gradient_ha_per_bohr / BOHR
    forces_total = forces_electronic + forces_dispersion

    nuclear = float(molecule.energy_nuc())
    energy_one_electron = float(
        np.einsum("ij,ji->", density_total, hcore)
    )
    energy_hartree = 0.5 * float(
        np.einsum("ij,ji->", density_total, coulomb)
    )
    energy_xck = float(mean_field.scf_summary["exc"])
    energy_known = (
        nuclear + energy_dispersion + energy_one_electron + energy_hartree
    )
    energy_reconstruction_error = energy_known + energy_xck - energy_total
    if abs(energy_reconstruction_error) > args.energy_tolerance:
        raise RuntimeError(
            "hybrid energy reconstruction failed: "
            f"{energy_reconstruction_error:.3e} Ha"
        )

    energy_exchange_sr = -float(
        np.einsum("ij,ji->", p_alpha, k_sr_alpha)
    )
    energy_exchange_lr = -float(
        np.einsum("ij,ji->", p_alpha, k_lr_alpha)
    )
    energy_exact_exchange = (
        _SHORT_RANGE_HF * energy_exchange_sr + energy_exchange_lr
    )
    energy_semilocal = energy_xck - energy_exact_exchange
    s_half = symmetric_power(overlap, 0.5)
    mo_coeff = _as_numpy(mean_field.mo_coeff)
    mo_energy = _as_numpy(mean_field.mo_energy)
    mo_occ = _as_numpy(mean_field.mo_occ)

    arrays = {
        "numbers": np.asarray(numbers, dtype=np.int32),
        "positions_ang": np.asarray(positions_ang, dtype=np.float64),
        "charge": np.asarray(args.charge, dtype=np.int32),
        "spin": np.asarray(args.spin, dtype=np.int32),
        "overlap": overlap,
        "hcore": hcore,
        "coulomb": coulomb,
        "p_alpha": p_alpha,
        "p_beta": p_beta,
        "d_alpha": s_half @ p_alpha @ s_half,
        "d_beta": s_half @ p_beta @ s_half,
        "energy_total_ha": np.asarray(energy_total),
        "energy_electronic_no_dispersion_ha": np.asarray(energy_electronic),
        "energy_known_ha": np.asarray(energy_known),
        "energy_xck_ha": np.asarray(energy_xck),
        "energy_one_electron_ha": np.asarray(energy_one_electron),
        "energy_hartree_ha": np.asarray(energy_hartree),
        "energy_nuclear_repulsion_ha": np.asarray(nuclear),
        "energy_dispersion_chg_ha": np.asarray(energy_dispersion),
        "energy_exact_exchange_sr_ha": np.asarray(energy_exchange_sr),
        "energy_exact_exchange_lr_ha": np.asarray(energy_exchange_lr),
        "energy_exact_exchange_weighted_ha": np.asarray(energy_exact_exchange),
        "energy_semilocal_xc_ha": np.asarray(energy_semilocal),
        "forces_ha_per_ang": forces_total,
        "forces_electronic_ha_per_ang": forces_electronic,
        "forces_dispersion_chg_ha_per_ang": forces_dispersion,
        "fock_alpha_ao": fock,
        "fock_beta_ao": fock,
        "v_xck_alpha_ao": v_xck,
        "v_xck_beta_ao": v_xck,
        "v_semilocal_alpha_ao": v_semilocal,
        "v_semilocal_beta_ao": v_semilocal,
        "k_sr_alpha_ao": k_sr_alpha,
        "k_sr_beta_ao": k_sr_alpha,
        "k_lr_alpha_ao": k_lr_alpha,
        "k_lr_beta_ao": k_lr_alpha,
        "mo_coeff": mo_coeff,
        "mo_energy": mo_energy,
        "mo_occ": mo_occ,
        "overlap_eigenvalues": overlap_eigenvalues,
    }
    omega, alpha, short_range = mean_field._numint.rsh_and_hybrid_coeff(
        mean_field.xc,
        spin=molecule.spin,
    )
    if not np.allclose(
        [omega, alpha, short_range],
        [_OMEGA_BOHR_INV, _LONG_RANGE_HF, _SHORT_RANGE_HF],
        atol=5.0e-12,
        rtol=0.0,
    ):
        raise RuntimeError(
            "LibXC omegaB97X-D range-separation parameters changed: "
            f"{(omega, alpha, short_range)}"
        )
    metadata = {
        "teacher": "wb97xd",
        "method": _METHOD_NAME,
        "electronic_authority": "PySCF/LibXC HYB_GGA_XC_WB97X_D",
        "dispersion_authority": "Psi4-libdisp-compatible original CHG",
        "dispersion_included": True,
        "dispersion_model": "CHG",
        "teacher_density": "self-consistent-wb97xd",
        "basis": args.basis,
        "basis_sha256": _basis_hash(molecule),
        "ao_order_sha256": _ao_order_hash(molecule),
        "nao": int(molecule.nao_nr()),
        "nelectron": int(molecule.nelectron),
        "grid_level": int(args.grid_level),
        "grid_pruning": "nwchem_prune",
        "small_rho_cutoff": 0.0,
        "grid_response": True,
        "backend": args.backend,
        "pyscf": pyscf.__version__,
        "libxc": dft.libxc.__version__,
        "scf_cycles": int(getattr(mean_field, "cycles", -1)),
        "scf_fallback": fallback,
        "scf_kernel_energy_delta_ha": float(
            energy_kernel - energy_electronic
        ),
        "scf_converged": bool(mean_field.converged),
        "charge": int(args.charge),
        "spin": int(args.spin),
        "spin_mode": "RKS",
        "omega_bohr_inv": _OMEGA_BOHR_INV,
        "short_range_hf_fraction": _SHORT_RANGE_HF,
        "long_range_hf_fraction": _LONG_RANGE_HF,
        "overlap_min_eigenvalue": float(overlap_eigenvalues[0]),
        "overlap_max_eigenvalue": float(overlap_eigenvalues[-1]),
        "overlap_condition_number": float(
            overlap_eigenvalues[-1] / overlap_eigenvalues[0]
        ),
        "linear_dependence_policy": "none-fixed-ao-rank",
        "energy_reconstruction_error_ha": float(
            energy_reconstruction_error
        ),
        "fock_reconstruction_max_abs_ha": fock_reconstruction_error,
        "weighted_exchange_reconstruction_max_abs_ha": (
            weighted_exchange_error
        ),
        "range_separation_full_k_audited": bool(args.audit_full_k),
        "range_separation_max_abs_ha": (
            float(range_closure_error) if args.audit_full_k else None
        ),
        "analytic_force_available": True,
        "gradient_driver": type(gradient_driver).__qualname__,
        "occupied_orbitals_alpha": int(np.count_nonzero(mo_occ > 0.0)),
        "occupied_orbitals_beta": int(np.count_nonzero(mo_occ > 0.0)),
    }
    return arrays, metadata
