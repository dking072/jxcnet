"""Fused density-fitted exchange gradient for linear combinations of densities.

GPU4PySCF's ``jk_energy_per_atom`` evaluates the derivative three-centre
integrals once per density.  The derivative kernel only ever sees the
pseudo-density Gamma^P_{mu nu}, which is linear in each density's exchange
contribution, and the auxiliary-metric response is linear in the auxiliary
pseudo-density.  Summing both over densities before the kernel gives
``sum_d c_d dE_K[D_d]/dR`` for one derivative-integral pass per range.

This mirrors ``gpu4pyscf.df.grad.rhf._jk_energy_per_atom`` with
``j_factor=0, k_factor=1, hermi=1`` (GPU4PySCF 2025 layout) and is validated
against it by ``tests``/the runtime benchmark.
"""
from __future__ import annotations

import ctypes

import numpy as np

CX_SR, OMEGA = 0.222036, 0.2


def k_gradient_combination(opt, densities, coefficients):
    """sum_d c_d * jk_energy_per_atom(D_d, j_factor=0, k_factor=1, hermi=1) for a built Int3c2eOpt."""
    import cupy as cp
    from pyscf import lib
    from gpu4pyscf.lib.cupy_helper import contract, ndarray, get_avail_mem
    from gpu4pyscf.df.int3c2e_bdiv import _split_l_ctr_pattern, get_ao_pair_loc, libvhf_rys, int2c2e
    from gpu4pyscf.df.grad.rhf import _factorize_dm, _gen_metric_solver, int3c2e_scheme
    from gpu4pyscf.pbc.df.int2c2e import int2c2e_ip1_per_atom

    mol, auxmol = opt.mol, opt.auxmol
    factors = [_factorize_dm(mol, cp.asarray(d), 1) for d in densities]
    nao = factors[0][0].shape[0]
    pair_addresses = opt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
    i_addr, j_addr = divmod(pair_addresses, nao)
    nao_pair = len(pair_addresses)
    naux = auxmol.nao
    mem_free = get_avail_mem(exclude_memory_pool=True)
    mem_avail = mem_free - naux * sum(fl.shape[1] * fr.shape[1] for fl, fr in factors) * 8 - nao ** 2 * 8
    batch_size = max(1, min(naux, int(mem_avail * .5 / (nao_pair * 8))))
    eval_j3c, aux_sorting, _, aux_offsets = opt.int3c2e_evaluator(
        aux_batch_size=batch_size, reorder_aux=True, cart=True)
    blksize = max(1, min(naux, int(mem_avail * .4 / (nao * nao * 2 * 8)) // 8 * 8))

    # One pass over the 3c integrals contracts every density's factors.
    j3c_oo = [cp.empty((naux, fr.shape[1], fl.shape[1])) for fl, fr in factors]
    aux1 = 0
    j3c_full = cp.zeros((nao, nao, blksize))
    buf = cp.empty((batch_size, nao_pair))
    for kbatch in range(len(aux_offsets) - 1):
        compressed = eval_j3c(aux_batch_id=kbatch, out=buf)
        for k0, k1 in lib.prange(0, compressed.shape[1], blksize):
            dk = k1 - k0
            aux0, aux1 = aux1, aux1 + dk
            j3c = j3c_full[:, :, :dk]
            j3c[j_addr, i_addr] = j3c[i_addr, j_addr] = compressed[:, k0:k1]
            for (fl, fr), out in zip(factors, j3c_oo):
                tmp = contract('pqr,pi->iqr', j3c, fr)
                contract('iqr,qj->rij', tmp, fl, out=out[aux0:aux1])
    del j3c_full, buf, eval_j3c

    aux_coeff = cp.asarray(auxmol.ctr_coeff)
    aux_coeff, tmp = cp.empty_like(aux_coeff), aux_coeff
    aux_coeff[aux_sorting] = tmp
    j2c = int2c2e(auxmol)
    if mol.omega <= 0 and not auxmol.mol.cart:
        metric = aux_coeff.dot(cp.linalg.solve(j2c, aux_coeff.T))
    else:
        metric = aux_coeff.dot(_gen_metric_solver(j2c, 'ED')(aux_coeff.T))
    dm_oo = [cp.einsum('uv,vij->uij', metric, x) for x in j3c_oo]
    del j3c_oo, metric, j2c, aux_coeff

    nsp_per_block, gout_stride, shm_size = int3c2e_scheme(mol.omega, 54)
    gout_stride = cp.asarray(gout_stride, dtype=np.int32)
    lmax = mol.uniq_l_ctr[:, 0].max()
    laux = auxmol.uniq_l_ctr[:, 0].max()
    shm_size_max = shm_size[:laux + 1, :lmax + 1, :lmax + 1].max()
    bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(opt.bas_ij_cache, nsp_per_block[0] * 4)
    ao_pair_loc = get_ao_pair_loc(mol.uniq_l_ctr[:, 0], opt.bas_ij_cache)
    aux_loc = auxmol.ao_loc
    l_ctr_aux_offsets = np.append(0, np.cumsum(auxmol.l_ctr_counts))
    l_ctr_aux_offsets, uniq_l_ctr_aux = _split_l_ctr_pattern(l_ctr_aux_offsets, auxmol.uniq_l_ctr, batch_size)
    ksh_offsets_gpu = cp.asarray(l_ctr_aux_offsets + mol.nbas, dtype=np.int32)
    l_ctr_aux_counts = l_ctr_aux_offsets[1:] - l_ctr_aux_offsets[:-1]
    kern = libvhf_rys.sum_ejk_int3c2e_ip1
    nf = (np.arange(laux + 1) + 1) * (np.arange(laux + 1) + 2) // 2
    aux1 = 0
    buf = cp.empty((nao_pair * batch_size))
    buf1 = cp.empty((blksize, nao, nao))
    ejk = cp.zeros((mol.natm, 3))
    ejk_aux = cp.zeros((mol.natm, 3))
    for kbatch, lk in enumerate(uniq_l_ctr_aux[:, 0]):
        naux_in_batch = nf[lk] * l_ctr_aux_counts[kbatch]
        compressed = ndarray((nao_pair, naux_in_batch), buffer=buf)
        for k0, k1 in lib.prange(0, naux_in_batch, blksize):
            dk = k1 - k0
            aux0, aux1 = aux1, aux1 + dk
            dm_tensor = ndarray((nao, nao, dk), buffer=buf1)
            beta = 0
            for c, (fl, fr), d in zip(coefficients, factors, dm_oo):
                tmp = contract('rji,qj->iqr', d[aux0:aux1], fl)
                contract('iqr,pi->pqr', tmp, fr, -.5 * c, beta, out=dm_tensor)
                beta = 1
            cp.take(dm_tensor.reshape(-1, dk), pair_addresses, axis=0, out=compressed[:, k0:k1])
        err = kern(
            ctypes.cast(ejk.data.ptr, ctypes.c_void_p),
            ctypes.cast(ejk_aux.data.ptr, ctypes.c_void_p),
            ctypes.cast(compressed.data.ptr, ctypes.c_void_p),
            lib.c_null_ptr(), ctypes.c_int(1),
            ctypes.byref(opt.int3c2e_envs), ctypes.c_int(shm_size_max),
            ctypes.c_int(len(shl_pair_offsets) - 1), ctypes.c_int(1),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(ksh_offsets_gpu[kbatch:].data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(aux_loc[l_ctr_aux_offsets[kbatch]]),
            ctypes.c_int(nao), ctypes.c_int(nao_pair),
            ctypes.c_int(naux_in_batch), ctypes.c_int(mol.natm))
        if err != 0:
            raise RuntimeError('int3c2e_ejk_ip1 failed')
    del buf, buf1
    ejk *= 2      # hermi == 1
    ejk_aux *= 2
    dm_aux = None
    for c, (fl, fr), d in zip(coefficients, factors, dm_oo):
        part = contract('rij,sij->rs' if fl is fr else 'rij,sji->rs', d, d, alpha=-.5 * c)
        dm_aux = part if dm_aux is None else dm_aux + part
    dm_aux = dm_aux[aux_sorting[:, None], aux_sorting]
    ejk_aux -= cp.asarray(int2c2e_ip1_per_atom(auxmol, dm_aux))
    return (ejk + ejk_aux).get()


class RIK0Force:
    """Affine wB97X-D exchange-reference force at fixed AO P, P0, for one geometry.

    -d/dR[-1/2 (P - P0/2):K_w[P0]] = sum_range c * 1/2 [Q(P + P0/2) - Q(P - 3P0/2)]
    (polarization identity); the per-range Int3c2eOpt is built once per geometry.
    """

    def __init__(self, mol, auxmol, p0):
        from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
        self.p0 = np.asarray(p0)
        self.opts = []
        for omega, coefficient in ((0.0, CX_SR), (OMEGA, 1 - CX_SR)):
            with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
                self.opts.append((Int3c2eOpt(mol, auxmol).build(), coefficient))

    def __call__(self, p):
        p = np.asarray(p)
        densities = (p + 0.5 * self.p0, p - 1.5 * self.p0)
        total = 0.
        for opt, coefficient in self.opts:
            total = total + k_gradient_combination(opt, densities, (0.5 * coefficient, -0.5 * coefficient))
        return -total
