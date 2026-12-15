#!/usr/bin/env python3
"""PBEh(40)-rVV10 Gamma-point periodic functional on GPU4PySCF multigrid (GTH, restricted).

Electronic contract (follows the deposited CP2K inputs of Diaz Miron et al.,
Zenodo 17714130 ``03_inputsFiles/template_gs.inp``):

* semilocal XC  ``0.6 * GGA_X_PBE + GGA_C_PBE`` on the GPU4PySCF multigrid mesh;
* exact exchange, fraction 0.40, truncated Coulomb operator ``R_c = 6.0 Angstrom``
  (CP2K ``POTENTIAL_TYPE TRUNCATED``), Gamma-point orbitals, uniform-mesh FFT
  (:mod:`scripts.periodic_truncated_exx`);
* rVV10 nonlocal correlation ``b = 5.3, C = 0.0093`` with the CP2K kernel table,
  evaluated on the Fourier-truncated multigrid density at the CP2K plane-wave
  cutoff (CP2K evaluates it on its 400 Ry grid; production uses a converged 450 Ha mesh)
  (:mod:`scripts.periodic_rvv10_cp2k`);
* Hartree, local and nonlocal GTH pseudopotential, kinetic energy and Ewald
  ion-ion energy exactly as in GPU4PySCF multigrid RKS.

All component operators are ``dE_c/dP`` (P the total density matrix; equal to the
restricted Fock contribution) and all component forces are ``-dE_c/dR`` at fixed P.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scripts.periodic_rvv10_cp2k import (
    CP2K_KERNEL,
    PAPER_B,
    PAPER_C,
    RVV10_KERNEL_SHA256,
    load_kernel,
    pad_to_mesh,
    rvv10_energy_potential,
    truncate_to_mesh,
    vdw_mesh_for_cutoff,
)
from scripts.periodic_truncated_exx import (
    ANGSTROM_TO_BOHR,
    CP2K_TRUNCATION_RADIUS_ANGSTROM,
    TruncatedExchange,
    mesh_for_cutoff,
    orbitals_from_density,
)

ROOT = Path(__file__).resolve().parents[1]
SEMILOCAL_XC = "0.6*GGA_X_PBE + GGA_C_PBE"
EXX_FRACTION = 0.40
DEFAULT_PSEUDO = ROOT / "data/pseudopotentials/GTH_PBE0_UZH_H_O"
DEFAULT_BASIS = "gth-dzvp"  # same span as CP2K HFX_BASIS "DZVP-GTH" used by the deposited inputs
METHOD_ID = "PBEh40-rVV10-truncC6A-GTHPBE0uzh-DZVPGTH-gamma-v1"


@dataclass
class Contract:
    basis: str = DEFAULT_BASIS
    pseudo: str = str(DEFAULT_PSEUDO)
    precision: float = 1.0e-12
    exx_fraction: float = EXX_FRACTION
    exx_rcut_angstrom: float = CP2K_TRUNCATION_RADIUS_ANGSTROM
    exx_ke_cutoff_ha: float = 150.0
    rvv10_b: float = PAPER_B
    rvv10_c: float = PAPER_C
    rvv10_ke_cutoff_ha: float = 450.0
    rvv10_kernel: str = CP2K_KERNEL
    semilocal_xc: str = SEMILOCAL_XC
    mesh: list | None = None
    pair_budget_gb: float = 3.0

    def as_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def build_cell(numbers, positions_angstrom, cell_angstrom, contract: Contract, charge=0, spin=0, verbose=0,
               max_memory_mb=60000):
    from pyscf.pbc import gto

    if Path(contract.pseudo).name == "GTH_PBE0_UZH_H_O" and not Path(contract.pseudo).is_file():
        raise FileNotFoundError(
            f"{contract.pseudo} is not in the repository: write it with scripts/write_gth_pbe0_potentials.py")
    pseudo = {s: gto.pseudo.load(contract.pseudo, s) for s in ("H", "O")}
    cell = gto.Cell()
    cell.unit = "Angstrom"
    cell.atom = [("O" if int(z) == 8 else "H", tuple(map(float, xyz))) for z, xyz in zip(numbers, positions_angstrom)]
    cell.a = np.asarray(cell_angstrom, dtype=np.float64)
    cell.basis = {"H": contract.basis, "O": contract.basis}
    cell.pseudo = pseudo
    cell.precision = contract.precision
    cell.charge = int(charge)
    cell.spin = int(spin)
    cell.verbose = verbose
    cell.max_memory = max_memory_mb
    cell.build()
    if contract.mesh is not None:
        cell.mesh = np.asarray(contract.mesh, dtype=np.int32)
    return cell


@dataclass
class Component:
    energy: float
    operator: object  # cupy (nao, nao) dE/dP
    gradient: np.ndarray | None = None  # dE/dR at fixed P (natm, 3)
    info: dict = field(default_factory=dict)


class PBEh40RVV10:
    """Mean field + exact component evaluators sharing one multigrid integrator."""

    def __init__(self, cell, contract: Contract, verbose=0):
        import cupy as cp
        from pyscf.pbc import dft

        self.cp = cp
        self.cell = cell
        self.contract = contract
        mf = dft.RKS(cell).to_gpu().multigrid_numint(mesh=cell.mesh)
        mf.xc = contract.semilocal_xc
        mf.verbose = verbose
        if mf._numint.libxc.is_hybrid_xc(mf.xc):
            raise ValueError("semilocal part must not carry exact exchange")
        self.mf = mf
        self.ni = mf._numint
        lattice = np.asarray(cell.lattice_vectors(), dtype=np.float64)
        self.lattice = lattice
        self.kernel = load_kernel(contract.rvv10_kernel)
        if self.kernel.sha256 != RVV10_KERNEL_SHA256:
            raise ValueError("unqualified rVV10 kernel table")
        self.vdw_mesh = vdw_mesh_for_cutoff(lattice, contract.rvv10_ke_cutoff_ha)
        self.exx_mesh = mesh_for_cutoff(lattice, contract.exx_ke_cutoff_ha)
        self.exx = TruncatedExchange(cell, self.exx_mesh, contract.exx_rcut_angstrom * ANGSTROM_TO_BOHR, cp,
                                     pair_budget_gb=contract.pair_budget_gb)
        self._exx_production = self.exx
        self._ovlp = None
        self._hcore = None
        self.timings: dict[str, float] = {}
        self.last_exchange_state = None

    def use_coarse_exchange(self, ke_cutoff_ha: float | None):
        """Switch the SCF exchange to a coarse mesh (``None`` restores the production mesh).

        Used only to pre-converge the SCF; every stored quantity is evaluated on the production mesh.
        """
        import cupy as cp

        if ke_cutoff_ha is None:
            self.exx = self._exx_production
        else:
            mesh = mesh_for_cutoff(self.lattice, ke_cutoff_ha)
            self.exx = TruncatedExchange(self.cell, mesh, self.contract.exx_rcut_angstrom * ANGSTROM_TO_BOHR, cp,
                                         pair_budget_gb=self.contract.pair_budget_gb)
        return self.exx.mesh

    # ---------------------------------------------------------------- helpers
    def _tick(self, name, t0):
        self.cp.cuda.get_current_stream().synchronize()
        self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - t0

    def overlap(self):
        if self._ovlp is None:
            self._ovlp = self.cp.asarray(self.mf.get_ovlp())
        return self._ovlp

    def hcore(self):
        if self._hcore is None:
            self._hcore = self.cp.asarray(self.mf.get_hcore())
        return self._hcore

    def _rho_g(self, dm):
        from gpu4pyscf.pbc.dft import multigrid_v2

        return multigrid_v2.evaluate_density_on_g_mesh(self.ni, self.cp.asarray(dm), xc_type="LDA")[0, 0]

    def _potential_to_matrix(self, vg):
        from gpu4pyscf.pbc.dft import multigrid_v2

        return multigrid_v2.convert_xc_on_g_mesh_to_fock(self.ni, vg.reshape(1, -1), hermi=1, kpts=None)[0, 0]

    def _potential_gradient(self, vg, dm):
        from gpu4pyscf.pbc.dft import multigrid_v2

        g = multigrid_v2.convert_xc_on_g_mesh_to_fock_gradient(
            self.ni, vg.reshape(1, 1, -1), self.cp.asarray(dm), hermi=1, kpts=np.zeros((1, 3)))
        return np.asarray(g.get() if hasattr(g, "get") else g)

    # ---------------------------------------------------------------- components
    def semilocal(self, dm, with_gradient=False) -> Component:
        from gpu4pyscf.pbc.dft import multigrid_v2

        t0 = time.perf_counter()
        n, exc, vxc = self.ni.nr_rks(self.cell, None, self.contract.semilocal_xc, self.cp.asarray(dm), 0, 1,
                                     None, None, with_j=False)
        grad = None
        if with_gradient:
            grad = multigrid_v2.get_veff_ip1(self.ni, self.contract.semilocal_xc, self.cp.asarray(dm),
                                             with_j=False, with_pseudo_vloc_orbital_derivative=False)
            grad = np.asarray(grad.get() if hasattr(grad, "get") else grad)
        self._tick("semilocal", t0)
        return Component(float(exc), self.cp.asarray(vxc).reshape(vxc.shape[-2:]), grad, {"integrated_electrons": float(n)})

    def hartree(self, dm, with_gradient=False) -> Component:
        from pyscf.pbc import tools as pbc_tools
        from gpu4pyscf.pbc.dft.multigrid_v2 import get_Gv

        t0 = time.perf_counter()
        cp = self.cp
        rho_g = self._rho_g(dm)
        gv = get_Gv(self.cell, self.ni.mesh)
        coulg = cp.asarray(pbc_tools.get_coulG(self.cell, Gv=gv.get() if hasattr(gv, "get") else gv))
        vg = rho_g * coulg
        energy = float((0.5 / self.cell.vol) * cp.vdot(rho_g, vg).real)
        jmat = self._potential_to_matrix(vg)
        grad = self._potential_gradient(vg, dm) if with_gradient else None
        self._tick("hartree", t0)
        return Component(energy, jmat, grad)

    def rvv10(self, dm, with_gradient=False) -> Component:
        t0 = time.perf_counter()
        cp = self.cp
        full_mesh = tuple(int(v) for v in self.ni.mesh)
        rho_g = self._rho_g(dm).reshape(full_mesh)
        small = truncate_to_mesh(rho_g, full_mesh, self.vdw_mesh, cp)
        w_small = self.cell.vol / float(np.prod(self.vdw_mesh))
        rho_r = cp.fft.ifftn(small).real / w_small
        res = rvv10_energy_potential(rho_r, self.lattice, self.kernel, self.contract.rvv10_b, self.contract.rvv10_c,
                                     xp=cp)
        vg_small = cp.fft.fftn(res.potential) * w_small
        vg = pad_to_mesh(vg_small, self.vdw_mesh, full_mesh, cp).reshape(-1)
        vmat = self._potential_to_matrix(vg)
        grad = self._potential_gradient(vg, dm) if with_gradient else None
        self._tick("rvv10", t0)
        info = {"vdw_mesh": [int(v) for v in self.vdw_mesh], "integrated_electrons": res.integrated_electrons,
                "saturated_fraction": res.saturated_fraction, "q0_max": res.q0_max,
                "min_density": float(rho_r.min())}
        return Component(res.energy, vmat, grad, info)

    def exchange_state(self, dm=None, coeff=None, weights=None):
        t0 = time.perf_counter()
        if coeff is None:
            coeff, weights = orbitals_from_density(self.cp.asnumpy(dm), self.cp.asnumpy(self.overlap()), 1e-6)
        state = self.exx.apply_occupied(coeff, weights)
        self._tick("exchange_occupied", t0)
        self.last_exchange_state = state
        return state

    def exchange_ace(self, state) -> Component:
        t0 = time.perf_counter()
        kace = self.exx.ace_matrix(state)
        self._tick("exchange_ace", t0)
        a = self.contract.exx_fraction
        return Component(a * state.energy_unit_fraction, -0.5 * a * kace)

    def exchange_full(self, state, mo_coeff_full, with_gradient=False, reuse_columns=None) -> Component:
        t0 = time.perf_counter()
        kfull, nfft, _ = self.exx.full_matrix(mo_coeff_full, state, self.overlap(), reuse_columns=reuse_columns)
        self._tick("exchange_full", t0)
        a = self.contract.exx_fraction
        grad = None
        if with_gradient:
            t0 = time.perf_counter()
            grad = -self.exx.fixed_p_force(state, alpha=a)
            self._tick("exchange_force", t0)
        return Component(a * state.energy_unit_fraction, -0.5 * a * kfull, grad,
                         {"k_unit_ao": kfull, "pair_ffts_full": nfft})

    def core(self, dm, with_gradient=False) -> Component:
        """Kinetic + local/nonlocal GTH pseudopotential: E = Tr(P h), fixed-P dE/dR."""
        from gpu4pyscf.pbc.dft import multigrid as multigrid_v1
        from gpu4pyscf.pbc.gto import int1e
        from gpu4pyscf.pbc.grad.pp import vppnl_nuc_grad
        from gpu4pyscf.pbc.grad.rhf import contract_h1e_dm

        t0 = time.perf_counter()
        cp = self.cp
        dm = cp.asarray(dm)
        h = self.hcore()
        energy = float(cp.vdot(dm, h).real)
        grad = None
        if with_gradient:
            vloc_g = cp.asarray(multigrid_v1.eval_vpplocG(self.cell, self.ni.mesh)).reshape(-1)
            grad = self._potential_gradient(vloc_g, dm)
            rho_g = self._rho_g(dm)
            si = multigrid_v1.eval_vpplocG_SI_gradient(self.cell, self.ni.mesh, rho_g)
            grad = grad + np.asarray(si.get() if hasattr(si, "get") else si)
            grad = grad - contract_h1e_dm(self.cell, int1e.int1e_ipkin(self.cell), dm, hermi=1)
            vnl = vppnl_nuc_grad(self.cell, dm)
            grad = grad + np.asarray(vnl.get() if hasattr(vnl, "get") else vnl)
        self._tick("core", t0)
        return Component(energy, h, grad)

    def pulay_gradient(self, mo_energy, mo_coeff, mo_occ):
        from gpu4pyscf.pbc.gto import int1e
        from gpu4pyscf.pbc.grad.rhf import contract_h1e_dm

        cp = self.cp
        occ = cp.asarray(mo_occ) > 0
        c = cp.asarray(mo_coeff)[:, occ]
        e = cp.asarray(mo_energy)[occ]
        w = cp.asarray(mo_occ)[occ]
        dme0 = (c * (w * e)) @ c.T
        return np.asarray(contract_h1e_dm(self.cell, int1e.int1e_ipovlp(self.cell), dme0, hermi=1)), dme0

    def nuclear(self):
        from pyscf.pbc.grad.rhf import grad_nuc

        return float(self.cell.energy_nuc()), np.asarray(grad_nuc(self.cell))

    # ---------------------------------------------------------------- SCF
    def install_veff(self):
        """Replace get_veff: multigrid J + semilocal XC + 0.4 K_ACE(truncated) + rVV10."""
        from gpu4pyscf.lib.cupy_helper import tag_array
        from gpu4pyscf.pbc.dft import rks as gpu_rks

        mf = self.mf
        evaluator = self

        def get_veff(cell=None, dm=None, dm_last=0, vhf_last=0, hermi=1, kpt=None, kpts_band=None):
            if dm is None:
                dm = mf.make_rdm1()
            v = gpu_rks.get_veff(mf, cell, dm, dm_last, vhf_last, hermi, kpt, kpts_band)
            occ_coeff = getattr(dm, "occ_coeff", None)
            mo_occ = getattr(dm, "mo_occ", None)
            if occ_coeff is not None and mo_occ is not None:
                occ = evaluator.cp.asnumpy(mo_occ)
                state = evaluator.exchange_state(coeff=occ_coeff, weights=occ[occ > 0])
            else:
                state = evaluator.exchange_state(dm=dm)
            kx = evaluator.exchange_ace(state)
            nl = evaluator.rvv10(dm)
            vtot = v + kx.operator + nl.operator
            evaluator.scf_terms = {"exx": kx.energy, "rvv10": nl.energy, "semilocal_plus": float(v.exc)}
            return tag_array(vtot, ecoul=v.ecoul, exc=float(v.exc) + kx.energy + nl.energy)

        mf.get_veff = get_veff
        return mf
