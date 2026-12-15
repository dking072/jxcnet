"""On-demand one-electron integral provider: overlap S and core H = T + V_nuc,
differentiable w.r.t. nuclear positions.

Only one-electron integrals are used (no 3-center ERI or DF code). Integral values and
exact derivative tensors are built per geometry with PySCF (one-electron intors
only); custom autograd Functions inject dS/dR and dh/dR in backward, so the
training loop backpropagates forces into positions without PySCF in the graph.

Positions are in BOHR here (PySCF-native); the decoder converts Angstrom->Bohr
upstream as a differentiable op, so forces chain-rule to Hartree/Angstrom.

Sign convention: PySCF "ip" integrals differentiate w.r.t. the electron
coordinate on one index; for a function centered on atom A, d(phi)/dR_A =
-grad_r(phi), hence the minus signs. h_core additionally carries the operator
term (the nuclear-attraction center moves), included exactly in the per-atom dh.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch

__all__ = [
    "build_mol",
    "OneElectronResult",
    "OneElectronProvider",
    "overlap_of_positions",
    "hcore_of_positions",
    "nuclear_repulsion",
]


def nuclear_repulsion(positions_bohr, charges):
    """Nuclear repulsion sum_{A<B} Z_A Z_B / |R_A - R_B|, plain differentiable
    torch (positions in Bohr). positions (..., natm, 3), charges (natm,)."""
    Z = charges.to(positions_bohr.dtype)
    diff = positions_bohr.unsqueeze(-2) - positions_bohr.unsqueeze(-3)
    dist = diff.norm(dim=-1)
    pair = Z.unsqueeze(-1) * Z.unsqueeze(-2)
    n = Z.shape[-1]
    iu = torch.triu_indices(n, n, offset=1, device=positions_bohr.device)
    return (pair[iu[0], iu[1]] / dist[..., iu[0], iu[1]]).sum(-1)


def build_mol(
    numbers,
    positions_bohr,
    basis: str,
    charge: int = 0,
    spin: int = 0,
    verbose: int = 0,
    ecp=None,
):
    """Construct a PySCF Mole in Bohr from atomic numbers + positions (numpy/torch)."""
    from pyscf import gto

    pos = np.asarray(
        positions_bohr.detach().cpu().numpy() if torch.is_tensor(positions_bohr) else positions_bohr,
        dtype=np.float64,
    )
    znum = [int(z) for z in (numbers.tolist() if torch.is_tensor(numbers) else numbers)]
    atom = [(z, tuple(float(c) for c in xyz)) for z, xyz in zip(znum, pos)]
    return gto.M(
        atom=atom,
        unit="Bohr",
        basis=basis,
        ecp=ecp,
        charge=charge,
        spin=spin,
        verbose=verbose,
    )


def _one_electron_numpy(mol) -> dict:
    """S, ip_s, hcore, and exact per-atom dh/dR (numpy). One-electron intors only."""
    nao, natm = mol.nao, mol.natm
    S = mol.intor("int1e_ovlp")
    ip_s = mol.intor("int1e_ipovlp")  # (3, nao, nao), bra electron-coord deriv
    hcore = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    h1 = mol.intor("int1e_ipkin") + mol.intor("int1e_ipnuc")  # (3, nao, nao) bra
    if mol.has_ecp():
        hcore += mol.intor("ECPscalar")
        h1 += mol.intor("ECPscalar_ipnuc", comp=3)
        from pyscf import gto

        ecp_atoms = set(mol._ecpbas[:, gto.ATOM_OF])
    else:
        ecp_atoms = set()
    aoslices = mol.aoslice_by_atom()
    dh = np.zeros((natm, 3, nao, nao))
    for ia in range(natm):
        _, _, p0, p1 = aoslices[ia]
        with mol.with_rinv_at_nucleus(ia):
            vrinv = -mol.atom_charge(ia) * mol.intor("int1e_iprinv")
            if ia in ecp_atoms:
                vrinv += mol.intor("ECPscalar_iprinv", comp=3)
        vrinv[:, p0:p1] -= h1[:, p0:p1]
        dh[ia] = vrinv + vrinv.transpose(0, 2, 1)
    ao_atom = np.array([lbl[0] for lbl in mol.ao_labels(fmt=False)], dtype=np.int64)
    dS = np.zeros((natm, 3, nao, nao))
    for ia in range(natm):
        _, _, p0, p1 = aoslices[ia]
        dS[ia, :, p0:p1, :] -= ip_s[:, p0:p1, :]
        dS[ia, :, :, p0:p1] -= ip_s[:, p0:p1, :].transpose(0, 2, 1)
    return {
        "S": S,
        "ip_s": ip_s,
        "dS": dS,
        "hcore": hcore,
        "dh": dh,
        "ao_atom": ao_atom,
    }


class _SFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, S0, ip_s, ao_atom, natm):
        ctx.save_for_backward(ip_s, ao_atom)
        ctx.natm = natm
        return S0

    @staticmethod
    def backward(ctx, grad_S):
        ip_s, ao_atom = ctx.saved_tensors
        natm = ctx.natm
        # dS_{mn}/dR_{A,x} = -[m in A] ip_s[x,m,n] - [n in A] ip_s[x,n,m]
        G = grad_S + grad_S.transpose(-1, -2)
        c = -(G.unsqueeze(-3) * ip_s).sum(-1)  # (..., 3, nao)
        if grad_S.dim() == 2:
            gpos = torch.zeros(natm, 3, dtype=grad_S.dtype, device=grad_S.device)
            gpos.index_add_(0, ao_atom, c.transpose(-1, -2))
        else:
            gpos = torch.zeros(grad_S.shape[0], natm, 3, dtype=grad_S.dtype, device=grad_S.device)
            gpos.index_add_(1, ao_atom, c.transpose(-1, -2))
        return gpos, None, None, None, None


def overlap_of_positions(positions_bohr, S0, ip_s, ao_atom, natm):
    """Differentiable overlap S(positions): value S0, gradient from ip_s."""
    return _SFn.apply(positions_bohr, S0, ip_s, ao_atom, natm)


class _HFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, h0, dh):
        ctx.save_for_backward(dh)
        return h0

    @staticmethod
    def backward(ctx, grad_h):
        (dh,) = ctx.saved_tensors  # (..., natm, 3, nao, nao)
        if grad_h.dim() == 2:
            gpos = torch.einsum("mn,axmn->ax", grad_h, dh)
        else:
            gpos = torch.einsum("bmn,baxmn->bax", grad_h, dh)
        return gpos, None, None


def hcore_of_positions(positions_bohr, h0, dh):
    """Differentiable h_core(positions): value h0, exact per-atom dh tensor."""
    return _HFn.apply(positions_bohr, h0, dh)


@dataclass
class OneElectronResult:
    S: torch.Tensor  # (nao, nao), differentiable in positions_bohr
    hcore: torch.Tensor  # (nao, nao), differentiable in positions_bohr
    dS: torch.Tensor  # (natm, 3, nao, nao), explicit derivative per Bohr
    dhcore: torch.Tensor  # (natm, 3, nao, nao), explicit derivative per Bohr
    ao_atom: torch.Tensor  # (nao,) atom index per AO
    mol: object  # the PySCF Mole (reused downstream for grid/AO/shell_id)


class OneElectronProvider:
    """Builds S and h_core on demand for a geometry.

    Nothing is cached to disk. A bounded host-RAM LRU avoids repeating identical
    libcint calls for fixed training geometries; fresh tensors and custom
    autograd nodes are still constructed on every call. The returned tensors
    are differentiable w.r.t. positions_bohr, and the PySCF Mole is returned for
    reuse by the grid/AO layer.
    """

    def __init__(
        self,
        basis: str = "sto-3g",
        ecp=None,
        cache_size: int = 128,
        cache_max_bytes: int = 8 * 1024**3,
    ):
        if cache_size < 0:
            raise ValueError("cache_size must be nonnegative")
        if cache_max_bytes < 0:
            raise ValueError("cache_max_bytes must be nonnegative")
        self.basis = basis
        self.ecp = ecp
        self.cache_size = cache_size
        self.cache_max_bytes = int(cache_max_bytes)
        self.cache_current_bytes = 0
        self._cache_entry_bytes: dict[tuple, int] = {}
        self._cache: OrderedDict[tuple, tuple[object, dict]] = (
            OrderedDict()
        )

    def _cache_key(
        self,
        numbers,
        positions_bohr,
        charge,
        spin,
    ):
        number_tuple = tuple(
            int(number)
            for number in (
                numbers.detach().cpu().tolist()
                if torch.is_tensor(numbers)
                else numbers
            )
        )
        positions = np.asarray(
            (
                positions_bohr.detach().cpu().numpy()
                if torch.is_tensor(positions_bohr)
                else positions_bohr
            ),
            dtype=np.float64,
        )
        return (
            number_tuple,
            int(charge),
            int(spin),
            positions.shape,
            positions.tobytes(),
        )

    def clear_cache(self):
        self._cache.clear()
        self._cache_entry_bytes.clear()
        self.cache_current_bytes = 0

    def build(self, numbers, positions_bohr, charge: int = 0, spin: int = 0) -> OneElectronResult:
        key = self._cache_key(
            numbers, positions_bohr, charge, spin
        )
        cached = self._cache.get(key)
        if cached is None:
            mol = build_mol(
                numbers,
                positions_bohr,
                self.basis,
                charge=charge,
                spin=spin,
                ecp=self.ecp,
            )
            data = _one_electron_numpy(mol)
            entry_bytes = sum(
                value.nbytes
                for value in data.values()
                if isinstance(value, np.ndarray)
            ) + sum(
                value.nbytes
                for value in (mol._atm, mol._bas, mol._env)
            )
            if (
                self.cache_size > 0
                and entry_bytes <= self.cache_max_bytes
            ):
                self._cache[key] = (mol, data)
                self._cache_entry_bytes[key] = entry_bytes
                self.cache_current_bytes += entry_bytes
                while (
                    len(self._cache) > self.cache_size
                    or self.cache_current_bytes
                    > self.cache_max_bytes
                ):
                    removed_key, _ = self._cache.popitem(
                        last=False
                    )
                    self.cache_current_bytes -= (
                        self._cache_entry_bytes.pop(removed_key)
                    )
        else:
            mol, data = cached
            self._cache.move_to_end(key)
        dtype = positions_bohr.dtype if torch.is_tensor(positions_bohr) else torch.float64
        dev = positions_bohr.device if torch.is_tensor(positions_bohr) else "cpu"

        def t(x):
            return torch.as_tensor(x, dtype=dtype, device=dev)

        S0 = t(data["S"])
        ip_s = t(data["ip_s"])
        dS = t(data["dS"])
        hcore0 = t(data["hcore"])
        dh = t(data["dh"])
        ao_atom = torch.as_tensor(data["ao_atom"], dtype=torch.long, device=dev)
        natm = mol.natm

        S = overlap_of_positions(positions_bohr, S0, ip_s, ao_atom, natm)
        hcore = hcore_of_positions(positions_bohr, hcore0, dh)
        return OneElectronResult(
            S=S,
            hcore=hcore,
            dS=dS,
            dhcore=dh,
            ao_atom=ao_atom,
            mol=mol,
        )
