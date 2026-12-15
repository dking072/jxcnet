"""Direct GPU exact-reference authority for qualification, not ML inference.

Retains the CPU authority's fixed-AO-coefficient scalar and force contracts.
Polarization identities avoid forming a Cartesian derivative Fock tensor.
This is still four-center exact exchange; no RI or speed promotion is implied.
"""
import numpy as np

from scripts import qm9_cold_scf_authority as cpu


def polarized_reference_force(force, density, reference):
    """F(P+P0)-F(P)-2F(P0) for E0=(P-P0/2):V(P0)."""
    return force(density+reference)-force(density)-2*force(reference)


class GPUReferenceAuthority:
    def __init__(self, authority):
        import cupy as cp
        from gpu4pyscf.scf import hf
        self.cp = cp
        cp.get_default_memory_pool().set_limit(size=8*2**30)
        self.mol = authority.mol
        self.model = hf.RHF(self.mol)
        self.model.direct_scf_tol = authority.direct_scf_tol
        self.model.max_memory = 4096
        if getattr(self.model, "with_df", None) is not None:
            raise ValueError("qualification authority must use direct J/K, not RI")
        self.grad = self.model.nuc_grad_method()

    def matrix(self, density):
        return cpu._matrix(density, self.mol.nao_nr(), "GPU authority density")

    def j(self, density):
        result = self.model.get_j(self.mol, self.cp.asarray(self.matrix(density)), hermi=1)
        return self.cp.asnumpy(result)

    def k0(self, reference):
        p0 = self.cp.asarray(self.matrix(reference))
        result = self.cp.zeros_like(p0)
        for omega, coefficient in cpu.RANGES:
            result -= .5*coefficient*self.model.get_k(self.mol,p0,hermi=1,omega=omega)
        return self.cp.asnumpy(result)

    def quadratic_force(self, density, *, exchange=False):
        dm = self.cp.asarray(self.matrix(density))
        if not exchange:
            result = -self.grad.jk_energy_per_atom(dm,j_factor=1.,k_factor=0.,omega=0.,hermi=1)
        else:
            result = np.zeros((self.mol.natm,3))
            for omega, coefficient in cpu.RANGES:
                result -= coefficient*self.grad.jk_energy_per_atom(
                    dm,j_factor=0.,k_factor=1.,omega=omega,hermi=1)
        result = np.asarray(result)
        if result.shape != (self.mol.natm,3) or not np.isfinite(result).all():
            raise FloatingPointError("invalid GPU exact force")
        return result

    def reference_force(self, density, reference, *, exchange):
        p, p0 = self.matrix(density), self.matrix(reference)
        return polarized_reference_force(lambda dm:self.quadratic_force(dm,exchange=exchange),p,p0)


def get_gpu(authority):
    if not hasattr(authority,"_qm9_gpu_reference"):
        authority._qm9_gpu_reference=GPUReferenceAuthority(authority)
    return authority._qm9_gpu_reference


def reference_exchange_operator(authority, reference):
    return get_gpu(authority).k0(reference)


def reference_exchange_force(authority, density, reference):
    return get_gpu(authority).reference_force(density,reference,exchange=True)


def reference_hartree_operator(authority, reference):
    return get_gpu(authority).j(reference)


def reference_hartree_force(authority, density, reference):
    return get_gpu(authority).reference_force(density,reference,exchange=False)


def stationary_known_forces(authority, density, fock, *, include_hartree=True):
    result=cpu.stationary_known_forces(authority,density,fock,include_hartree=False)
    if include_hartree:
        result["hartree"]=get_gpu(authority).quadratic_force(density)
    return result
