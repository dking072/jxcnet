"""Differentiable generalized eigensolver  F C = S C eps  and Loewdin machinery.

Degeneracy-safe symmetric eigh with Lorentzian-broadened backward, and
A^{-1/2} with the exact Daleckii-Krein backward (stable at any conditioning).

All float64, differentiable w.r.t. both F and S, batched over a leading dim.
Conventions & comparison target: scipy.linalg.eigh(F, S) and, for matrix
comparison across geometries, the orthonormal representation S^{-1/2} F S^{-1/2}.
"""

from __future__ import annotations

import torch

__all__ = [
    "eigh_safe",
    "inv_sqrt_spd",
    "solve_fock",
    "solve_density_matrix",
    "solve_spin_density_matrix",
    "orthonormal_representation",
    "gwh_guess",
    "pyscf_gwh_atomic_basis",
    "pyscf_gwh_operator",
    "sto3g_shell_id",
    "shell_id_from_mol",
]


class _EighSafe(torch.autograd.Function):
    """eigh with Lorentzian-broadened backward: safe at (near-)degeneracies."""

    @staticmethod
    def forward(ctx, A, eta):
        A = 0.5 * (A + A.transpose(-1, -2))
        try:
            w, V = torch.linalg.eigh(A)
        except torch.linalg.LinAlgError:
            # cuSOLVER syevd can fail on ill-conditioned inputs that CPU LAPACK
            # handles fine (random-init full-F backends early in training).
            w, V = torch.linalg.eigh(A.cpu())
            w, V = w.to(A.device), V.to(A.device)
        ctx.save_for_backward(w, V)
        ctx.eta = eta
        return w, V

    @staticmethod
    def backward(ctx, gw, gV):
        w, V = ctx.saved_tensors
        eta = ctx.eta
        dw = w.unsqueeze(-2) - w.unsqueeze(-1)  # dw[i,j] = w_j - w_i
        Finv = dw / (dw * dw + eta * eta)  # broadened 1/(w_j - w_i)
        M = torch.diag_embed(gw)
        if gV is not None:
            M = M + Finv * (V.transpose(-1, -2) @ gV)
        dA = V @ M @ V.transpose(-1, -2)
        return 0.5 * (dA + dA.transpose(-1, -2)), None


def eigh_safe(A, eta: float = 1e-7):
    """Ascending eigenpairs of a symmetric matrix; degeneracy-safe backward.

    Only gauge-invariant functions of (w, V) have well-defined gradients at exact
    degeneracy. `eta` guards EXACT degeneracies; keep it well below physical
    spectral gaps. Matrix functions (A^{-1/2}) must use inv_sqrt_spd instead.
    """
    return _EighSafe.apply(A, eta)


class _InvSqrtSPD(torch.autograd.Function):
    """A^{-1/2} with the exact Daleckii-Krein backward (stable at any gap)."""

    @staticmethod
    def forward(ctx, A, floor):
        A = 0.5 * (A + A.transpose(-1, -2))
        w, V = torch.linalg.eigh(A)
        s = w.clamp_min(floor).sqrt()
        B = (V / s.unsqueeze(-2)) @ V.transpose(-1, -2)
        ctx.save_for_backward(s, V)
        return B

    @staticmethod
    def backward(ctx, gB):
        s, V = ctx.saved_tensors
        K = -1.0 / (s.unsqueeze(-1) * s.unsqueeze(-2) * (s.unsqueeze(-1) + s.unsqueeze(-2)))
        M = V.transpose(-1, -2) @ gB @ V
        dA = V @ (K * M) @ V.transpose(-1, -2)
        return 0.5 * (dA + dA.transpose(-1, -2)), None


def inv_sqrt_spd(A, floor: float = 1e-12):
    """A^{-1/2} of an SPD matrix (Loewdin orthogonalizer). Exact backward."""
    return _InvSqrtSPD.apply(A, floor)


def solve_fock(F, S, eta: float = 1e-7):
    """Generalized eigenproblem F C = S C eps via Loewdin orthogonalization.

    Returns (eps ascending, C) with S-orthonormal columns (C^T S C = I).
    """
    X = inv_sqrt_spd(S)
    Fo = X.transpose(-1, -2) @ F @ X
    eps, Cp = eigh_safe(0.5 * (Fo + Fo.transpose(-1, -2)), eta)
    return eps, X @ Cp


def _fermi_occupations_detached(eps, n_electrons: int, t_e: float):
    """Fermi occupations with a fixed electron count (forward/root solve only)."""
    width = max(1.0, 50.0 * t_e)
    lo = eps.min(dim=-1, keepdim=True).values - width
    hi = eps.max(dim=-1, keepdim=True).values + width
    for _ in range(200):
        mu = 0.5 * (lo + hi)
        occ = 2.0 * torch.sigmoid((mu - eps) / t_e)
        too_many = occ.sum(dim=-1, keepdim=True) > n_electrons
        hi = torch.where(too_many, mu, hi)
        lo = torch.where(too_many, lo, mu)
    mu = 0.5 * (lo + hi)
    return 2.0 * torch.sigmoid((mu - eps) / t_e)


class _SpectralDensity(torch.autograd.Function):
    """Matrix-function density with a projector-aware first derivative.

    ``eps`` and ``U`` are detached eigensystem diagnostics computed once by the
    caller.  ``A`` is the sole differentiable input.  At zero temperature the
    Loewner derivative is identically zero inside the occupied and virtual
    subspaces, so their arbitrary eigenvector gauges never enter the backward.
    At finite temperature the diagonal response includes d(mu)/d(eps), keeping
    the electron count exactly fixed.
    """

    @staticmethod
    def forward(ctx, A, eps, U, nocc, t_e, gap_floor):
        if t_e > 0.0:
            occ = _fermi_occupations_detached(eps, 2 * nocc, t_e)
        else:
            occ = torch.zeros_like(eps)
            occ[..., :nocc] = 2.0
        D = (U * occ.unsqueeze(-2)) @ U.transpose(-1, -2)
        ctx.save_for_backward(A, eps, U, occ)
        ctx.t_e = t_e
        ctx.gap_floor = gap_floor
        return D

    @staticmethod
    def backward(ctx, gD):
        A, eps, U, occ = ctx.saved_tensors
        return (
            _SpectralDensityBackward.apply(
                gD,
                A,
                eps,
                U,
                occ,
                ctx.t_e,
                ctx.gap_floor,
            ),
            None,
            None,
            None,
            None,
            None,
        )


def _spectral_density_vjp(gD, eps, U, occ, t_e, gap_floor):
    """First VJP of the spectral density, in a form shared by double backward."""
    gD = 0.5 * (gD + gD.transpose(-1, -2))
    M = U.transpose(-1, -2) @ gD @ U

    de = eps.unsqueeze(-1) - eps.unsqueeze(-2)
    do = occ.unsqueeze(-1) - occ.unsqueeze(-2)
    n = eps.shape[-1]
    eye = torch.eye(n, dtype=torch.bool, device=eps.device)
    if eps.ndim > 1:
        eye = eye.expand(*eps.shape[:-1], n, n)

    if t_e > 0.0:
        q = occ * (1.0 - 0.5 * occ) / t_e
        close = de.abs() <= gap_floor
        K_limit = -0.5 * (q.unsqueeze(-1) + q.unsqueeze(-2))
        K = torch.where(close, K_limit, do / de)
        K = torch.where(eye, torch.zeros_like(K), K)

        md = torch.diagonal(M, dim1=-2, dim2=-1)
        qsum = q.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(q.dtype).tiny)
        mean = (q * md).sum(dim=-1, keepdim=True) / qsum
        diag_grad = q * (mean - md)
    else:
        same_subspace = do.abs() <= torch.finfo(do.dtype).eps
        sign = torch.where(de < 0.0, -torch.ones_like(de), torch.ones_like(de))
        safe_de = torch.where(de.abs() <= gap_floor, sign * gap_floor, de)
        K = torch.where(same_subspace | eye, torch.zeros_like(de), do / safe_de)
        diag_grad = torch.zeros_like(eps)

    G = K * M
    G = G.clone()
    G.diagonal(dim1=-2, dim2=-1).copy_(diag_grad)
    dA = U @ G @ U.transpose(-1, -2)
    return 0.5 * (dA + dA.transpose(-1, -2))


def _safe_cross_gap(eps_occ, eps_virt, gap_floor):
    gap = eps_occ.unsqueeze(-1) - eps_virt.unsqueeze(-2)
    sign = torch.where(gap < 0.0, -torch.ones_like(gap), torch.ones_like(gap))
    return torch.where(gap.abs() <= gap_floor, sign * gap_floor, gap)


def _projector_first_response(E, eps, nocc, gap_floor):
    """First response of the one-spin occupied projector in its eigenbasis."""
    E = 0.5 * (E + E.transpose(-1, -2))
    gap = _safe_cross_gap(eps[..., :nocc], eps[..., nocc:], gap_floor)
    ov = E[..., :nocc, nocc:] / gap
    z_oo = torch.zeros_like(E[..., :nocc, :nocc])
    z_vv = torch.zeros_like(E[..., nocc:, nocc:])
    top = torch.cat((z_oo, ov), dim=-1)
    bottom = torch.cat((ov.transpose(-1, -2), z_vv), dim=-1)
    return torch.cat((top, bottom), dim=-2)


def _projector_second_response(H, E, eps, nocc, gap_floor):
    """Mixed second response of the one-spin projector in its eigenbasis.

    This follows from differentiated commutation and idempotency equations.  It
    contains only occupied--virtual gaps, so occupied/occupied and
    virtual/virtual degeneracies remain harmless.
    """
    H = 0.5 * (H + H.transpose(-1, -2))
    E = 0.5 * (E + E.transpose(-1, -2))
    qh = _projector_first_response(H, eps, nocc, gap_floor)
    qe = _projector_first_response(E, eps, nocc, gap_floor)
    product = qh @ qe + qe @ qh

    # [A, q_he] = -[H, q_e] - [E, q_h]
    rhs = -(
        H @ qe
        - qe @ H
        + E @ qh
        - qh @ E
    )
    gap = _safe_cross_gap(eps[..., :nocc], eps[..., nocc:], gap_floor)
    ov = rhs[..., :nocc, nocc:] / gap
    oo = -product[..., :nocc, :nocc]
    vv = product[..., nocc:, nocc:]
    top = torch.cat((oo, ov), dim=-1)
    bottom = torch.cat((ov.transpose(-1, -2), vv), dim=-1)
    return torch.cat((top, bottom), dim=-2)


class _SpectralDensityBackward(torch.autograd.Function):
    """First density VJP with an explicit projector-aware double backward."""

    @staticmethod
    def forward(ctx, gD, A, eps, U, occ, t_e, gap_floor):
        ctx.save_for_backward(gD, eps, U, occ)
        ctx.t_e = t_e
        ctx.gap_floor = gap_floor
        return _spectral_density_vjp(gD, eps, U, occ, t_e, gap_floor)

    @staticmethod
    def backward(ctx, ggA):
        gD, eps, U, occ = ctx.saved_tensors
        if ctx.t_e > 0.0:
            raise RuntimeError(
                "finite-temperature projector double backward is not implemented; "
                "do not enable force loss until t_e=0"
            )
        ggA = 0.5 * (ggA + ggA.transpose(-1, -2))
        E = U.transpose(-1, -2) @ ggA @ U
        occ0 = occ.reshape(-1, occ.shape[-1])[0]
        nocc = int((occ0 > 1.0).sum().item())
        # d/d(gD): the spectral derivative is self-adjoint.
        qe = _projector_first_response(E, eps, nocc, ctx.gap_floor)
        grad_gD = U @ (2.0 * qe) @ U.transpose(-1, -2)

        # d/dA: contract gD with the mixed second projector response.  Autograd
        # here differentiates only finite block algebra, never eigenvectors.
        M = U.transpose(-1, -2) @ (0.5 * (gD + gD.transpose(-1, -2))) @ U
        with torch.enable_grad():
            H = torch.zeros_like(E, requires_grad=True)
            p2 = 2.0 * _projector_second_response(
                H, E, eps, nocc, ctx.gap_floor
            )
            (grad_H,) = torch.autograd.grad((M * p2).sum(), H)
        grad_A = U @ grad_H @ U.transpose(-1, -2)
        grad_A = 0.5 * (grad_A + grad_A.transpose(-1, -2))
        return grad_gD, grad_A, None, None, None, None, None


def solve_density_matrix(
    F,
    S,
    nocc: int,
    t_e: float = 0.0,
    gap_floor: float = 1e-12,
):
    """Generalized occupied density with a gauge-invariant custom backward.

    Uses Cholesky whitening,

        S = L L^T,  A = L^-1 F L^-T,
        D = f(A),   P = L^-T D L^-1,

    and differentiates the matrix function ``D=f(A)`` rather than individual
    eigenvectors.  ``P`` is spin-summed.  Returned eigenpairs are detached
    diagnostics; training objectives must depend on ``P``.
    """
    F = 0.5 * (F + F.transpose(-1, -2))
    S = 0.5 * (S + S.transpose(-1, -2))
    L = torch.linalg.cholesky(S)
    n = S.shape[-1]
    identity = torch.eye(n, dtype=S.dtype, device=S.device)
    if S.ndim > 2:
        identity = identity.expand(*S.shape[:-2], n, n)
    Linv = torch.linalg.solve_triangular(L, identity, upper=False)
    A = Linv @ F @ Linv.transpose(-1, -2)
    A = 0.5 * (A + A.transpose(-1, -2))

    # One forward diagonalization only.  Its eigenvectors are data for the
    # analytic matrix-function derivative, never autograd objects.
    with torch.no_grad():
        try:
            eps, U = torch.linalg.eigh(A)
        except torch.linalg.LinAlgError:
            eps, U = torch.linalg.eigh(A.cpu())
            eps, U = eps.to(A.device), U.to(A.device)
    D = _SpectralDensity.apply(A, eps, U, nocc, float(t_e), float(gap_floor))
    P = Linv.transpose(-1, -2) @ D @ Linv
    P = 0.5 * (P + P.transpose(-1, -2))
    C = (Linv.transpose(-1, -2) @ U).detach()
    return P, eps, C


def solve_spin_density_matrix(
    F,
    S,
    nocc: int,
    t_e: float = 0.0,
    gap_floor: float = 1e-12,
):
    """Unit-occupation density for one collinear spin channel.

    The restricted projector layer has occupation two and carries the
    projector-aware custom first/double backward.  Dividing that density by
    two gives the exact unit-occupation spin density while reusing the same
    stable derivatives.  Empty spin channels return an exactly zero
    differentiable density plus detached eigensystem diagnostics.
    """
    n_orbitals = F.shape[-1]
    if not 0 <= nocc <= n_orbitals:
        raise ValueError(
            f"spin occupation {nocc} is outside [0, {n_orbitals}]"
        )
    if nocc == 0:
        symmetric = 0.5 * (F + F.transpose(-1, -2))
        density = symmetric * 0.0
        with torch.no_grad():
            eps, C = solve_fock(F.detach(), S.detach())
        return density, eps.detach(), C.detach()
    density, eps, coefficients = solve_density_matrix(
        F,
        S,
        nocc,
        t_e=t_e,
        gap_floor=gap_floor,
    )
    return 0.5 * density, eps, coefficients


def orthonormal_representation(F, S):
    """S^{-1/2} F S^{-1/2}: the basis-independent representation used to compare
    Fock matrices across geometries / to a reference."""
    X = inv_sqrt_spd(S)
    return X.transpose(-1, -2) @ F @ X


def gwh_guess(
    S,
    hcore,
    shell_id=None,
    k: float = 1.75,
    *,
    updated_rule: bool = False,
    denominator_floor: float = 1.0e-8,
):
    """Return a differentiable AO Generalized Wolfsberg--Helmholtz operator.

    ``updated_rule=False`` preserves the original constant-``K`` contract used
    by the older density models.  ``updated_rule=True`` follows PySCF's
    modified-Hückel ``Kgwh`` rule,

    ``K_ij = k + Δ² + (1-k) Δ⁴`` with
    ``Δ = (E_i-E_j)/(E_i+E_j)``.

    PySCF applies that rule in an occupation-averaged atomic-orbital space.
    The SCF solver needs a full, differentiable AO operator, including virtual
    directions.  Its closest covariant analogue is therefore to use the
    shell-averaged AO diagonal as ``E_i``.  Averaging all magnetic components
    in one shell is essential: a raw AO diagonal would make the initializer
    depend on the arbitrary orientation of p/d shells.
    """
    hd = torch.diagonal(hcore, dim1=-2, dim2=-1)
    if shell_id is not None:
        ns = int(shell_id.max()) + 1
        ssum = hd.new_zeros(*hd.shape[:-1], ns).index_add_(-1, shell_id, hd)
        cnt = hd.new_zeros(ns).index_add_(
            0, shell_id, torch.ones(hd.shape[-1], dtype=hd.dtype, device=hd.device)
        )
        hd = ssum.index_select(-1, shell_id) / cnt[shell_id]
    hi = hd.unsqueeze(-1)
    hj = hd.unsqueeze(-2)
    if updated_rule:
        denominator = hi + hj
        sign = torch.where(
            denominator < 0.0,
            -torch.ones_like(denominator),
            torch.ones_like(denominator),
        )
        denominator = torch.where(
            denominator.abs() < denominator_floor,
            sign * denominator_floor,
            denominator,
        )
        delta = (hi - hj) / denominator
        k_ij = k + delta.square() + (1.0 - k) * delta.square().square()
    else:
        k_ij = torch.as_tensor(k, dtype=hd.dtype, device=hd.device)
    F = 0.5 * k_ij * S * (hi + hj)
    n = S.shape[-1]
    idx = torch.arange(n, device=S.device)
    F[..., idx, idx] = hd
    return F


def pyscf_gwh_atomic_basis(mol, *, device=None, dtype=torch.float64):
    """Return PySCF's occupation-averaged atomic RHF orbital basis.

    These are the geometry-independent atomic coefficient blocks and orbital
    energies used internally by ``pyscf.scf.hf._init_guess_huckel_orbitals``.
    Molecular overlap and GWH coupling remain Torch operations in
    :func:`pyscf_gwh_operator`.
    """

    import numpy as np
    from pyscf.scf import atom_hf

    atomic = atom_hf.get_atm_nrhf(mol)
    slices = mol.aoslice_by_atom()
    columns = []
    energies = []
    cartesian_maps = None
    if mol.cart:
        cartesian_maps = []
        molecular = mol.cart2sph_coeff(normalized="sp")
        for atom in range(mol.natm):
            begin, end = slices[atom, 2:4]
            block = molecular[begin:end]
            keep = np.linalg.norm(block, axis=0) != 0.0
            cartesian_maps.append(block[:, keep])
    for atom in range(mol.natm):
        symbol = mol.atom_symbol(atom)
        if symbol not in atomic:
            symbol = mol.atom_pure_symbol(atom)
        _total, orbital_energy, coefficients, occupations = atomic[symbol]
        begin, end = slices[atom, 2:4]
        for orbital, occupation in enumerate(occupations):
            if occupation <= 0.0:
                continue
            column = np.zeros(mol.nao_nr())
            value = coefficients[:, orbital]
            if mol.cart:
                value = value @ cartesian_maps[atom].T
            column[begin:end] = value
            columns.append(column)
            energies.append(orbital_energy[orbital])
    if not columns:
        raise RuntimeError("PySCF GWH atomic basis contains no occupied orbitals")
    return (
        torch.as_tensor(
            np.stack(columns, axis=1),
            dtype=dtype,
            device=device,
        ),
        torch.as_tensor(energies, dtype=dtype, device=device),
    )


def pyscf_gwh_operator(
    overlap: torch.Tensor,
    atomic_coefficients: torch.Tensor,
    atomic_energies: torch.Tensor,
    *,
    updated_rule: bool = True,
    k: float = 1.75,
    virtual_gap_ha: float = 1.0,
    gap_floor: float = 1.0e-8,
) -> torch.Tensor:
    """Differentiable full-AO completion of PySCF's (modified) Hückel guess.

    PySCF returns only orbitals from the occupation-averaged atomic subspace.
    SPHNet needs a complete AO operator.  We retain every PySCF Hückel
    eigenpair in that subspace and assign one harmless energy above the
    highest Hückel root to its S-orthogonal complement.  Consequently the
    occupied projector obtained from the lowest molecular roots is identical
    to PySCF's guess, while the virtual completion is deterministic.
    """

    coefficients = atomic_coefficients.to(
        device=overlap.device, dtype=overlap.dtype
    )
    energies = atomic_energies.to(device=overlap.device, dtype=overlap.dtype)
    local_overlap = (
        coefficients.transpose(-1, -2) @ overlap @ coefficients
    )
    ei = energies.unsqueeze(-1)
    ej = energies.unsqueeze(-2)
    if updated_rule:
        denominator = ei + ej
        sign = torch.where(
            denominator < 0.0,
            -torch.ones_like(denominator),
            torch.ones_like(denominator),
        )
        denominator = torch.where(
            denominator.abs() < gap_floor,
            sign * gap_floor,
            denominator,
        )
        delta2 = ((ei - ej) / denominator).square()
        kgwh = k + delta2 + (1.0 - k) * delta2.square()
    else:
        kgwh = energies.new_tensor(k)
    huckel = 0.5 * kgwh * local_overlap * (ei + ej)
    diagonal = torch.arange(len(energies), device=overlap.device)
    huckel[..., diagonal, diagonal] = energies
    roots, local_orbitals = solve_fock(huckel, local_overlap)
    molecular = coefficients @ local_orbitals
    weighted = molecular * roots.unsqueeze(-2)
    represented = overlap @ weighted @ molecular.transpose(-1, -2) @ overlap
    projector_metric = (
        overlap @ molecular @ molecular.transpose(-1, -2) @ overlap
    )
    complement_energy = roots.max(dim=-1).values + float(virtual_gap_ha)
    while complement_energy.ndim < overlap.ndim:
        complement_energy = complement_energy.unsqueeze(-1)
    result = represented + complement_energy * (overlap - projector_metric)
    return 0.5 * (result + result.transpose(-1, -2))


def sto3g_shell_id(Z):
    """(nao,) shell ids for the STO-3G AO layout (H: [1s]; heavy: [1s,2s,p,p,p])."""
    ids: list[int] = []
    s = 0
    for z in Z.tolist():
        if z == 1:
            ids += [s]
            s += 1
        else:
            ids += [s, s + 1, s + 2, s + 2, s + 2]
            s += 3
    return torch.as_tensor(ids, dtype=torch.long, device=Z.device)


def shell_id_from_mol(mol, device=None):
    """(nao,) shell ids from any PySCF Mole: AOs of the same (atom, l, shell)
    share an id, so p/d components of one shell average together. General for
    STO-3G and def2-SVP alike."""
    ids: list[int] = []
    cur = -1
    key_prev = None
    # ao_labels like "0 O 2p+1"; group by (atom index, n-l label sans m)
    for lbl in mol.ao_labels(fmt=False):
        atom_id, _sym, nl_m = lbl[0], lbl[1], lbl[2]
        nl = nl_m[:2]  # e.g. "2p" from "2p+1"
        key = (atom_id, nl)
        if key != key_prev:
            cur += 1
            key_prev = key
        ids.append(cur)
    return torch.as_tensor(ids, dtype=torch.long, device=device)
