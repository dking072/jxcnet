"""Singlet TDA of the cached QM9 ML-B97K+J runtime (integral-free, exact model response).

The response kernel is the exact second derivative of the model scalar at the
converged density, applied in the occupied-virtual block without any AO-space
Fock rebuild:

  B97  cached per-point descriptor Hessian (rho_a, rho_b, grad_a, grad_b) on the
       learned B97 grid, contracted with the transition density and its gradient;
  K    the one-sided THC exchange map ``C_o^T K''[C_o X C_v^T] C_v`` (TDA's A,
       not the symmetric A+B static Hessian);
  J    the cached quadratic point tape (exact for the quadratic ML-J), factor 2
       for the singlet total-density perturbation.
The affine references (J0, K0) and one-electron terms have no response.
"""
from __future__ import annotations

import os
import time

import torch

from scripts.cuda_graph_replay import timing_sync

from model.spectroscopy.tddft import block_davidson, orbital_gaps, tda_action

HARTREE_EV = 27.211386245988


class B97PointResponse:
    """Exact singlet B97 TDA action from a per-point 8x8 descriptor Hessian."""

    def __init__(self, inner, density, occupied, virtual):
        self.ao, self.grad_ao, self.weights = inner.ao, inner.gradient, inner.weights
        dtype = self.ao.dtype
        density = (0.5 * (density + density.mT)).to(dtype)
        with torch.no_grad():
            product = self.ao @ density
            rho = 0.5 * (product * self.ao).sum(-1)
            grad = torch.einsum("gk,xgk->xg", product, self.grad_ao)
        functional, floor, weights = inner.functional, inner.floor, self.weights

        with torch.enable_grad():
            r = torch.stack((rho, rho)).detach().requires_grad_(True)          # [2, g]
            g = torch.stack((grad, grad)).detach().requires_grad_(True)        # [2, 3, g]
            value = functional.get_exc_density(dict(density=r.clamp_min(floor), grad=g))
            energy = (value.to(weights) * weights).sum()
            dr, dg = torch.autograd.grad(energy, (r, g), create_graph=True)
            points = rho.shape[0]
            basis_r = torch.zeros(8, 2, points, dtype=r.dtype, device=r.device)
            basis_g = torch.zeros(8, 2, 3, points, dtype=g.dtype, device=g.device)
            basis_r[0, 0] = 1
            basis_r[1, 1] = 1
            for s in range(2):
                for x in range(3):
                    basis_g[2 + 3 * s + x, s, x] = 1
            hr, hg = torch.autograd.grad((dr, dg), (r, g), grad_outputs=(basis_r, basis_g),
                                         is_grads_batched=True)
        # hessian[g, out, in] for descriptor order (rho_a, rho_b, grad_a xyz, grad_b xyz).
        # The Hessian is formed in the grid precision; the action runs in FP32 (5090 FP64 is 1/64 rate).
        out = torch.cat((hr, hg.reshape(8, 6, -1)), dim=1)                    # [in, out, g]
        h = out.permute(2, 1, 0).contiguous().detach().float()
        dtype = torch.float32
        # Singlet: delta(rho_a)=delta(rho_b)=rho_X; only the alpha potential is needed.
        self.h_rho = (h[:, 0, 0] + h[:, 0, 1])                                  # d v_rho_a / d rho_X
        self.h_rho_grad = (h[:, 0, 2:5] + h[:, 0, 5:8])                         # [g, 3]
        self.h_grad_rho = (h[:, 2:5, 0] + h[:, 2:5, 1])                         # [g, 3]
        self.h_grad_grad = (h[:, 2:5, 2:5] + h[:, 2:5, 5:8])                    # [g, 3, 3]
        self.phi_o = (self.ao @ occupied.to(self.ao)).to(dtype).detach()
        self.phi_v = (self.ao @ virtual.to(self.ao)).to(dtype).detach()
        self.dphi_o = torch.einsum("xgk,ki->xgi", self.grad_ao, occupied.to(self.ao)).to(dtype).detach()
        self.dphi_v = torch.einsum("xgk,ka->xga", self.grad_ao, virtual.to(self.ao)).to(dtype).detach()

    def __call__(self, amplitude):
        """amplitude [..., nocc, nvir] -> C_o^T dF_alpha C_v (same shape)."""
        x = amplitude.to(self.phi_o)
        ox = self.phi_o @ x                                                      # [..., g, nvir]
        rho = (ox * self.phi_v).sum(-1)                                          # [..., g]
        dox = torch.einsum("xgi,...ia->...xga", self.dphi_o, x)
        grad = (dox * self.phi_v[None]).sum(-1) + (ox[..., None, :, :] * self.dphi_v).sum(-1)  # [..., 3, g]
        v_rho = self.h_rho * rho + torch.einsum("gx,...xg->...g", self.h_rho_grad, grad)
        v_grad = (self.h_grad_rho.mT * rho[..., None, :]
                  + torch.einsum("gxy,...yg->...xg", self.h_grad_grad, grad))   # [..., 3, g]
        # int v_rho phi_i phi_a + v_grad . grad(phi_i phi_a)
        result = self.phi_o.mT @ (v_rho[..., :, None] * self.phi_v)
        weighted = v_grad[..., :, :, None] * self.phi_v                          # [..., 3, g, nvir]
        result = result + torch.einsum("xgi,...xga->...ia", self.dphi_o, weighted)
        weighted_o = v_grad[..., :, :, None] * self.phi_o                        # [..., 3, g, nocc]
        result = result + torch.einsum("...xgi,xga->...ia", weighted_o, self.dphi_v)
        return result


class JPointResponse:
    def __init__(self, cached_j, occupied, virtual):
        if cached_j.cached is None:
            raise ValueError("TDA needs the exactly quadratic ML-J tape (local_high_degree_soft_bound=0)")
        self.hessian = cached_j.cached.hessian
        ao = cached_j.ao
        self.phi_o = (ao @ occupied.to(ao)).detach()
        self.phi_v = (ao @ virtual.to(ao)).detach()

    def __call__(self, amplitude):
        rows = 2.0 * ((self.phi_o @ amplitude.to(self.phi_o)) * self.phi_v).sum(-1)
        potential = self.hessian.action(rows)
        return self.phi_o.mT @ (potential[..., :, None] * self.phi_v)


class ExactJResponse:
    """Singlet Coulomb TDA action with exact two-electron J (comparison mode only: a context without a learned J,
    e.g. a TM model evaluated with j_mode="exact").  For amplitudes X [..., nocc, nvir] the action is
    2 (ia|jb) X_jb = C_o^T J[T + T^T] C_v with T = C_o X C_v^T (J of a non-symmetric density is J of its symmetric
    part), the same factor 2 as JPointResponse.  GPU4PySCF direct J on batches of AO densities."""

    def __init__(self, ctx, occupied, virtual, chunk=8):
        self.mf, self.mol = ctx.references._mf, ctx.mol
        self.occupied, self.virtual = occupied.double(), virtual.double()
        self.chunk = chunk

    def __call__(self, amplitude):
        import cupy as cp
        shape = amplitude.shape
        x = amplitude.reshape(-1, *shape[-2:]).to(self.occupied)
        out = []
        for xs in x.split(self.chunk):
            t = self.occupied @ xs @ self.virtual.mT
            t = (t + t.mT).contiguous()
            torch.cuda.synchronize()
            vj = cp.asarray(self.mf.get_j(self.mol, cp.from_dlpack(t), hermi=1))
            cp.cuda.Device().synchronize()
            v = torch.from_dlpack(cp.ascontiguousarray(vj.reshape(t.shape))).to(t)
            out.append(self.occupied.mT @ v @ self.virtual)
        return torch.cat(out).reshape(shape)


def restricted_virtuals(overlap, fock, occupied, threshold):
    """Virtual orbitals and energies of ``fock`` in the canonical frame without overlap eigenvalues below
    ``threshold``, orthogonal to the given (SCF) occupied orbitals.  FP64, O(nao^3) once per TDA."""
    s, f, co = overlap.double(), fock.double(), occupied.double()
    w, u = torch.linalg.eigh(s)
    keep = w > threshold
    x = u[:, keep] / w[keep].sqrt()
    q = x - co @ (co.mT @ (s @ x))                       # occupied directions removed
    gw, gu = torch.linalg.eigh(q.mT @ (s @ q))
    basis = q @ (gu[:, gw > 0.5] / gw[gw > 0.5].sqrt())  # S-orthonormal virtual basis inside the frame
    energies, rotation = torch.linalg.eigh(basis.mT @ (f @ basis))
    return basis @ rotation, energies


def mo_point_budget():
    """Table budget (bytes) of the MO-point B97 TDA kernel; 0 = the tiled AO kernel.  MLES_TDA_B97_MO: "auto" (default)
    = min(MLES_TDA_B97_MO_GB (default 16), MLES_TDA_B97_MO_FREE (default 0.25) x the GPU memory still available), so the
    tables never crowd out the force pass (RTX 5090: on up to ~120 atoms; 0.3 also covers valinomycin, 162 atoms, at a
    26 GiB peak); "1" = MLES_TDA_B97_MO_GB alone; "0" = off."""
    import os
    mode = os.environ.get("MLES_TDA_B97_MO", "auto")
    if mode == "0" or not torch.cuda.is_available():
        return 0
    cap = int(float(os.environ.get("MLES_TDA_B97_MO_GB", "16")) * 2**30)
    if mode == "1":
        return cap
    free, _ = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return int(min(cap, float(os.environ.get("MLES_TDA_B97_MO_FREE", "0.25")) * available))


class FusedAOKernel:
    """The tiled B97 + J kernel and the AO-form THC exchange action on one AO transition density per vector: T =
    C_o X C_v^T is formed once (the tiled kernel's work precision, FP64 by default), the B97 + J operator
    (TiledTDAKernel.ao_operators of sym T) and the THC operator (K1(T) one-sided, or the symmetric operator of
    T + T^T for the CPHF form) are summed in the AO basis and projected once.  The same action as the two kernels
    applied separately (b97_scale x B97 + K) at half their dense O(N^3) transforms (MLES_TDA_FUSED_AO=0: separate)."""

    def __init__(self, b97, k_action, *, symmetric=False, b97_scale=1.0):
        self.b97, self.k_action = b97, k_action
        self.symmetric, self.b97_scale = bool(symmetric), float(b97_scale)
        self.context = k_action.context

    @torch.no_grad()
    def __call__(self, amplitude):
        b = self.b97
        shape = amplitude.shape
        x = amplitude.reshape(-1, *shape[-2:]).to(b.work)
        kdt = self.context.chart.dtype
        results = []
        for start in range(0, x.shape[0], b.chunk):
            xs = x[start:start + b.chunk]
            t = b.occupied[None] @ (xs @ b.virtual.mT[None])                         # [m, n, n]
            if self.symmetric:
                from scripts.qm9_k_thc_linear import operator_only
                k = operator_only(self.context, (t + t.mT).to(kdt))
            else:
                k = self.context.oriented_operator(t.to(kdt))
            operators, cell_mo = b.ao_operators(xs, t)
            del t
            for index, v in enumerate(operators):
                total = k[index].to(b.work) + self.b97_scale * v.to(b.work)
                ov = (b.occupied.mT @ total) @ b.virtual
                if cell_mo is not None:
                    ov = ov + self.b97_scale * cell_mo[index].to(ov)
                results.append(ov)
            del k, operators
        return torch.stack(results).reshape(shape).to(amplitude.dtype)


def fused_ao_kernel(b97, k_action, **kwargs):
    """FusedAOKernel when the B97 kernel is the tiled AO one and the exchange action the AO form, else None."""
    from scripts.qm9_k_thc_mo_tda import AOTDAExchange
    from scripts.qm9_tiled_fock import TiledTDAKernel
    if (os.environ.get("MLES_TDA_FUSED_AO", "1") == "0" or not isinstance(b97, TiledTDAKernel)
            or not isinstance(k_action, AOTDAExchange)):
        return None
    return FusedAOKernel(b97, k_action, **kwargs)


def davidson_subspace_cap(dimension, roots, itemsize=8):
    """Largest Davidson subspace (vectors) whose basis and action blocks (2 x dimension x itemsize bytes per vector)
    fit MLES_TDA_SUBSPACE_GB, or "auto" (default) = 30 % of the GPU memory still available, never below 4 roots + 8;
    None without CUDA.  The 200-vector subspace of the F4 frames needs 2 x 200 x nocc x nvir FP64 (140 GB at 1536 water
    atoms): beyond the cap the Davidson restarts earlier (the same converged roots)."""
    if not torch.cuda.is_available():
        return None
    value = os.environ.get("MLES_TDA_SUBSPACE_GB", "auto")
    if value == "auto":
        free, _ = torch.cuda.mem_get_info()
        available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        budget = 0.30 * available
    else:
        budget = float(value) * 2**30
    per_vector = 2.0 * dimension * itemsize
    return max(4 * roots + 8, int(budget // per_vector))


def start_dimension(roots, natm=0):
    """Cold Davidson start-space size: MLES_TDA_START = "auto" (default: roots + 6 up to MLES_TDA_START_ATOMS (default
    200) atoms, from the lowest diagonal entries; 9 for the F4 frames' 3 roots instead of block_davidson's max(2 roots,
    roots + 4) = 7: the c24 alkane's third root is in the start space, 14 instead of 19 iterations and 45 instead of 50
    vectors on the H200; w16 52 -> 60 vectors; larger frames keep block_davidson's rule, their vectors cost seconds),
    a number, or "0" (block_davidson's rule).  Warm starts (initial vectors) keep their own size."""
    value = os.environ.get("MLES_TDA_START", "auto").strip().lower()
    if value == "auto":
        return int(roots) + 6 if natm <= int(os.environ.get("MLES_TDA_START_ATOMS", "200")) else 0
    return int(value)


def slow_guard_roots():
    """MLES_DAVIDSON_SLOW_GUARD (default 4): guard roots of the presolve and of the restarted low-memory solve (a
    near-degenerate band); the first pass uses MLES_DAVIDSON_LOWMEM_GUARD (default auto: 2 or 0)."""
    return int(os.environ.get("MLES_DAVIDSON_SLOW_GUARD", "4"))


def presolve_mode():
    """MLES_TDA_PRESOLVE (with the low-memory Davidson): "0" (default) = never; "auto" = only when the solve is still
    far from convergence after MLES_TDA_PRESOLVE_AFTER iterations (QM9TDA.solve); "1" = always first.  Off by default
    since the positive-definite preconditioner of the low-memory Davidson (MLES_DAVIDSON_PRECOND_SHIFT): the presolve's
    subspace action costs 1.26 s per vector at aspirin k4 against 1.36 s for the full one (H200), 1407 s before the
    full solve starts."""
    mode = os.environ.get("MLES_TDA_PRESOLVE", "0").strip().lower()
    return mode if mode in ("0", "1") else "auto"


def presolve_virtuals(nvir):
    """MLES_TDA_PRESOLVE_VIRTUALS: virtual orbitals of the presolve, "auto" (default) = max(1024, nvir / 8)."""
    value = os.environ.get("MLES_TDA_PRESOLVE_VIRTUALS", "auto").strip().lower()
    if value == "auto":
        return min(int(nvir), max(1024, int(nvir) // 8))
    return min(int(nvir), int(value))


def lowmem_davidson_settings(dimension, roots, itemsize=8):
    """Keyword arguments of model.spectroscopy.tddft.davidson_lowmem when the FP64 Davidson subspace would be
    memory-capped (davidson_subspace_cap below MLES_DAVIDSON_LOWMEM_BELOW, default 120 vectors: frames above ~1000
    atoms on the H200), else None.  MLES_DAVIDSON_LOWMEM = "auto" (default), "1" (always), "0" (never: the capped
    FP64 Davidson, which stalls at 1344-atom aspirin k4: 33 vectors, residuals 0.03 after 300 iterations).  The FP32
    store gets MLES_DAVIDSON_LOWMEM_FRACTION (default 0.45) of the free memory minus the FP64 work rows of the
    MLES_DAVIDSON_LOWMEM_GUARD guard roots ("auto", default: 2 when the store holds at least
    MLES_DAVIDSON_LOWMEM_GUARD_CAP (default 150) vectors without them, else 0: c480 (cap 201) converges in 307 instead of
    366 vectors, 314 instead of 389 s, with 2; at aspirin k3 / k4 (caps 37-59) guards shrink the store and the band
    solve gets worse); MLES_DAVIDSON_LOWMEM_ITERATIONS (default 200)."""
    mode = os.environ.get("MLES_DAVIDSON_LOWMEM", "auto").strip().lower()
    if mode == "0" or not torch.cuda.is_available():
        return None
    cap64 = davidson_subspace_cap(dimension, roots, itemsize)
    if mode == "auto" and (cap64 is None or cap64 >= int(os.environ.get("MLES_DAVIDSON_LOWMEM_BELOW", "120"))):
        return None
    free, _ = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    fraction = float(os.environ.get("MLES_DAVIDSON_LOWMEM_FRACTION", "0.45"))

    def store_cap(tracked):
        work = (4 * 8 + 4 * 4) * tracked * dimension        # FP64 Ritz / residual / correction / image rows, FP32 copies
        return int((fraction * available - work) // (8 * dimension))

    text = os.environ.get("MLES_DAVIDSON_LOWMEM_GUARD", "auto").strip().lower()
    if text in ("", "auto"):
        guard = 2 if store_cap(roots) >= int(os.environ.get("MLES_DAVIDSON_LOWMEM_GUARD_CAP", "150")) else 0
    else:
        guard = int(text)
    tracked = roots + guard
    cap = store_cap(tracked)
    cap = max(cap, 3 * tracked + 4)
    cap = min(cap, int(os.environ.get("MLES_DAVIDSON_LOWMEM_MAX", "400")))
    return dict(maximum_subspace=cap, guard_roots=guard,
                maximum_iterations=int(os.environ.get("MLES_DAVIDSON_LOWMEM_ITERATIONS", "200")),
                olsen=os.environ.get("MLES_DAVIDSON_OLSEN", "0") == "1",
                restart_keep=int(os.environ.get("MLES_DAVIDSON_RESTART_KEEP", "0") or 0),
                previous=os.environ.get("MLES_DAVIDSON_LOWMEM_PREVIOUS", "1") != "0")


def tda_lindep_threshold(ctx):
    """Overlap-eigenvalue threshold of the TDA virtual space, or None (the SCF orbitals).  The THC exchange kernel
    cannot represent transitions into near-null diffuse combinations (overlap eigenvalues 1e-4 .. 1e-3 in water
    clusters: spurious roots ~0.5 eV low), so from AUTO_LINDEP_MIN_ATOMS atoms on the TDA uses
    model.tda_lindep_threshold (MLES_TDA_LINDEP, default 1e-3) when it is stricter than the SCF frame."""
    from scripts.qm9_cs_runtime import AUTO_LINDEP_MIN_ATOMS
    value = getattr(ctx.model, "tda_lindep_threshold", None)
    if value is None or ctx.mol.natm < AUTO_LINDEP_MIN_ATOMS:
        return None
    scf = ctx.timings.get("lindep_threshold")
    return float(value) if scf is None or float(value) > float(scf) else None


class QM9TDA:
    """Singlet TDA for one converged geometry context."""

    def __init__(self, ctx, state, *, restrict=True, triplet=False):
        """``restrict``: the TDA virtual space of tda_lindep_threshold (the Davidson solve and omega); ``full`` is the
        SCF-orbital view (the ground-state orbital Hessian of the excited-state z-vector)."""
        timing_sync(); tick = time.perf_counter()
        self._ctx, self._state, self._full = ctx, state, None
        self.triplet = triplet
        nocc = ctx.mol.nelectron // 2
        c, e = state.coefficients.to(ctx.h), state.energies.to(ctx.h)
        self.occupied, self.virtual = c[:, :nocc], c[:, nocc:]
        e_occupied, e_virtual = e[:nocc], e[nocc:]
        threshold = tda_lindep_threshold(ctx) if restrict else None
        if threshold is not None:
            virtual, e_virtual = restricted_virtuals(ctx.overlap, state.fock, self.occupied, threshold)
            self.virtual, e_virtual = virtual.to(c), e_virtual.to(e)
        self.lindep_threshold = threshold
        self.gaps = orbital_gaps(e_occupied, e_virtual)
        timing_sync(); self.prepare_ms = 1000 * (time.perf_counter() - tick)

    # The response kernels (THC exchange action, tiled / MO-point B97 + J kernel and their tables) are built on first
    # use: an S0 force Lagrangian (no roots) never applies them, and its z-vector needs no orbital Hessian then.
    _KERNELS = ("k", "k_action", "b97", "b97_tiled", "j")

    def __getattr__(self, name):
        if name in QM9TDA._KERNELS and "_kernels_built" not in self.__dict__:
            self._build_kernels()
            return getattr(self, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _build_kernels(self):
        timing_sync(); tick = time.perf_counter()
        self._kernels_built = True
        ctx, state, triplet = self._ctx, self._state, self.triplet
        from scripts.qm9_k_thc_linear import k_tda_action
        self.k = ctx.k
        # Dense: chart-projected orbital tables; linear: AO transition density through the streamed map.
        self.k_action = k_tda_action(getattr(ctx, "k_tda", ctx.k), self.occupied, self.virtual)
        if getattr(ctx, "b97_tiled", None) is not None:
            # Tiled runtime: B97 + J correction + cell J in one fused tiled pass pair on AO transition densities.
            from scripts.qm9_tiled_fock import TiledTDAKernel
            self.b97 = TiledTDAKernel(ctx, state, self.occupied, self.virtual, triplet=triplet)
            budget = mo_point_budget()
            from scripts.qm9_tiled_mo_tda import prefer_mo_point
            # MLES_TDA_B97_MO=auto: the MO-point tables only where they fit AND the MO-point kernel is the cheaper
            # form per vector (prefer_mo_point: O(N^3) against the tiled kernel's linear grid work)
            # (MLES_TDA_B97_MO_COST=0: the memory gate alone; the TM family pins it)
            if budget > 0 and (os.environ.get("MLES_TDA_B97_MO", "auto") != "auto"
                               or os.environ.get("MLES_TDA_B97_MO_COST", "1") == "0"
                               or prefer_mo_point(self.b97, self.occupied.shape[1], self.virtual.shape[1])):
                # the same kernel in the MO point basis (scripts/qm9_tiled_mo_tda), when it covers the configuration
                # and its tables fit: 1.7x faster per vector at 162 atoms (no AO gather / scatter), roots to 1e-8 Ha
                from scripts.qm9_tiled_mo_tda import MOPointTDAKernel
                mo = MOPointTDAKernel(self.b97, budget_bytes=budget)
                if mo.supported:
                    self.b97_tiled, self.b97 = self.b97, mo
            self.j = None
            if (not triplet and getattr(ctx, "j", None) is None and getattr(ctx, "j_cell", None) is None
                    and getattr(ctx, "references", None) is not None):
                # no learned J (exact-J comparison mode): the singlet Coulomb response from exact J; without it the
                # tiled kernel would carry no Coulomb term at all (triplets have none)
                self.j = ExactJResponse(ctx, self.occupied, self.virtual)
        elif triplet:
            raise NotImplementedError("triplet TDA: tiled (linear) runtime only")
        else:
            inner = ctx.b97.inner if hasattr(ctx.b97, "inner") else ctx.b97
            self.b97 = B97PointResponse(inner, state.density, self.occupied, self.virtual)
            self.j = JPointResponse(ctx.j, self.occupied, self.virtual) if ctx.j is not None else None
            if getattr(ctx, "j_cell", None) is not None:
                from scripts.qm9_gaussian_cell_j import GaussianCellResponse, SumResponse
                self.j = SumResponse(self.j, GaussianCellResponse(ctx.j_cell, self.occupied, self.virtual))
        timing_sync(); self.prepare_ms += 1000 * (time.perf_counter() - tick)

    def release_kernels(self):
        """Drop the response kernels and their tables (MO-point B97 + J tables, THC exchange tables, the SCF THC
        context reference) once nothing applies them again, e.g. the excited-state force after its z-vectors (GiBs at
        def2-TZVP); a later kernel use fails instead of rebuilding."""
        self.__dict__["_kernels_built"] = True
        self.__dict__.pop("_fused", None)
        for name in QM9TDA._KERNELS:
            self.__dict__[name] = None
        full = self.__dict__.get("_full")
        if full is not None and full is not self:
            full.release_kernels()

    @property
    def full(self):
        """This TDA in the full SCF orbital space (itself unless the virtual space is restricted)."""
        if self.lindep_threshold is None:
            return self
        if self._full is None:
            self._full = QM9TDA(self._ctx, self._state, restrict=False, triplet=self.triplet)
        return self._full

    def kernel(self, amplitude):
        fused = self.__dict__.get("_fused")
        if fused is None:
            fused = fused_ao_kernel(self.b97, self.k_action) or False
            self.__dict__["_fused"] = fused
        if fused:
            out = fused(amplitude).to(self.gaps)
        else:
            out = self.b97(amplitude).to(self.gaps)
            out = out + self.k_action(amplitude).to(out)
        if self.j is not None:
            out = out + self.j(amplitude).to(out)
        return out

    def preconditioner_diagonal(self):
        """Davidson diagonal: the orbital gaps plus the exact diagonal of the exchange action when it has one (MO-chart
        THC exchange; MLES_TDA_K_DIAGONAL=0 keeps the gaps).  The exchange kernel lowers localized transitions by
        0.5-3 eV relative to their gaps (n->pi* manifolds of large molecules); the B97 and J diagonals are ~1e-4 Ha.
        It changes the start space and the preconditioner, not the converged roots: 17% fewer vectors at 162 atoms."""
        import os
        diagonal = getattr(self.k_action, "diagonal", None)
        if diagonal is None or os.environ.get("MLES_TDA_K_DIAGONAL", "1") == "0":
            return self.gaps
        if getattr(self, "_preconditioner", None) is None:
            self._preconditioner = self.gaps + diagonal().to(self.gaps)
        return self._preconditioner

    def capture_safe(self, symmetric=False):
        """The kernel is free of host synchronization (CUDA-graph replay): the fused MO-chart exchange (not its torch
        pair loop, which tests its pair chunks on the host) and the MO-point B97 + J kernel, no exact-J response."""
        from scripts.qm9_tiled_mo_tda import MOPointTDAKernel
        k = self.k_action
        fused = getattr(k, "_pairs", None) is not None and not (symmetric and getattr(k, "_torch_symmetric", False))
        return fused and isinstance(self.b97, MOPointTDAKernel) and self.j is None

    def _presolve(self, roots, keep, start=None):
        """Start vectors of a memory-capped full solve: the Davidson in the subspace of the lowest
        MLES_TDA_PRESOLVE_VIRTUALS virtual orbitals (its vectors are nvir / m times smaller, so its subspace holds
        MLES_TDA_PRESOLVE_SUBSPACE (default 320) vectors where the full one holds a few dozen), to
        MLES_TDA_PRESOLVE_TOLERANCE (default 1e-4), its lowest ``keep`` Ritz vectors padded with zeros.  The full
        solve then converges the same roots to its own tolerance (start space only).  None if not applicable."""
        nocc, nvir = self.gaps.shape
        m = presolve_virtuals(nvir)
        if not m or m >= nvir:
            return None
        tick = time.perf_counter()
        order = torch.argsort(self.gaps[0])[:m]                     # the lowest virtual orbitals
        sub = object.__new__(QM9TDA)
        sub.__dict__.update(_ctx=self._ctx, _state=self._state, _full=None, triplet=self.triplet,
                            occupied=self.occupied, virtual=self.virtual[:, order].contiguous(),
                            lindep_threshold=self.lindep_threshold, gaps=self.gaps[:, order].contiguous(),
                            prepare_ms=0.0)
        from scripts.cuda_graph_replay import ReplayCache
        diagonal = sub.preconditioner_diagonal()
        kernel = ReplayCache(sub.kernel, "tda-presolve", safe=sub.capture_safe())
        cap = davidson_subspace_cap(diagonal.numel(), roots, diagonal.element_size()) or 320
        try:
            result = block_davidson(
                tda_action(sub.gaps, kernel), diagonal, roots=roots,
                residual_tolerance=float(os.environ.get("MLES_TDA_PRESOLVE_TOLERANCE", "1e-4")),
                maximum_subspace=min(cap, int(os.environ.get("MLES_TDA_PRESOLVE_SUBSPACE", "320"))),
                maximum_iterations=int(os.environ.get("MLES_TDA_PRESOLVE_ITERATIONS", "150")),
                guard_roots=slow_guard_roots(),
                initial_dimension=start, return_ritz_block=keep)
        finally:
            kernel.release()
            sub.release_kernels()
        vectors = result.diagnostics.get("ritz_block", result.eigenvectors)
        out = torch.zeros(vectors.shape[0], nocc, nvir, dtype=self.gaps.dtype, device=self.gaps.device)
        out[:, :, order] = vectors.to(out)
        self.presolve_info = dict(virtuals=int(m), iterations=int(result.iterations),
                                  vectors=int(sum(result.diagnostics.get("action_block_sizes", []))),
                                  roots_ev=[round(float(w) * HARTREE_EV, 6) for w in result.eigenvalues],
                                  residuals=[float(f"{float(r):.3e}") for r in result.residual_norms],
                                  seconds=round(time.perf_counter() - tick, 3))
        del sub, result, vectors
        return out

    def solve(self, roots=5, tolerance=1e-5, **kwargs):
        timing_sync(); tick = time.perf_counter()
        # the kernel through per-block-size CUDA graphs (scripts/cuda_graph_replay; MLES_GRAPH_REPLAY=0: eager)
        from scripts.cuda_graph_replay import ReplayCache
        kernel = ReplayCache(self.kernel, "tda", safe=self.capture_safe())
        diagonal = self.preconditioner_diagonal()
        kwargs = dict(kwargs)
        start = start_dimension(roots, self._ctx.mol.natm)
        if start and "initial_dimension" not in kwargs and kwargs.get("initial_vectors") is None:
            kwargs["initial_dimension"] = start
        lowmem = lowmem_davidson_settings(diagonal.numel(), roots, diagonal.element_size())
        cap = davidson_subspace_cap(diagonal.numel(), roots, diagonal.element_size())
        if lowmem is not None:
            from model.spectroscopy.tddft import davidson_lowmem
            for key in ("maximum_iterations",):
                if key in kwargs:
                    lowmem[key] = max(lowmem[key], kwargs[key])
            self.subspace_cap = lowmem["maximum_subspace"]
            self.lowmem = dict(lowmem)
            mode = presolve_mode()
            keep = roots + max(lowmem["guard_roots"], slow_guard_roots()) + 2
            if kwargs.get("initial_vectors") is None and mode == "1":
                start_vectors = self._presolve(roots, keep, kwargs.get("initial_dimension"))
                if start_vectors is not None:
                    kwargs["initial_vectors"] = start_vectors
                    kwargs["initial_dimension"] = int(start_vectors.shape[0])
            extra = {k: kwargs[k] for k in ("initial_vectors", "initial_dimension", "return_ritz_block") if k in kwargs}
            action = tda_action(self.gaps, kernel)
            try:
                if mode == "auto" and kwargs.get("initial_vectors") is None:
                    # the low-memory Davidson; if a requested root's residual is still above MLES_TDA_PRESOLVE_RESIDUAL
                    # (default 1e-3) after MLES_TDA_PRESOLVE_AFTER (default 25) iterations, the presolve's vectors
                    # restart it (a near-degenerate band the capped subspace cannot resolve: aspirin k4)
                    after = int(os.environ.get("MLES_TDA_PRESOLVE_AFTER", "25"))
                    level = float(os.environ.get("MLES_TDA_PRESOLVE_RESIDUAL", "1e-3"))
                    result = davidson_lowmem(action, diagonal, roots=roots, residual_tolerance=tolerance, **lowmem,
                                             **extra, checkpoint=(after, level))
                    if result.diagnostics.get("stopped_at_checkpoint"):
                        start_vectors = self._presolve(roots, keep, kwargs.get("initial_dimension"))
                        if start_vectors is not None:
                            first = result
                            rest = dict(lowmem)
                            rest["maximum_iterations"] = max(1, lowmem["maximum_iterations"] - int(first.iterations))
                            rest["guard_roots"] = slow_guard_roots()
                            extra2 = dict(extra, initial_vectors=start_vectors,
                                          initial_dimension=int(start_vectors.shape[0]))
                            result = davidson_lowmem(action, diagonal, roots=roots, residual_tolerance=tolerance,
                                                     **rest, **extra2)
                            from dataclasses import replace
                            d = dict(result.diagnostics)
                            d["action_block_sizes"] = (first.diagnostics["action_block_sizes"]
                                                       + d["action_block_sizes"])
                            d["iteration_history"] = first.diagnostics["iteration_history"] + d["iteration_history"]
                            d["first_pass_iterations"] = int(first.iterations)
                            result = replace(result, iterations=int(first.iterations + result.iterations),
                                             action_calls=int(first.action_calls + result.action_calls),
                                             diagnostics=d)
                else:
                    result = davidson_lowmem(action, diagonal, roots=roots, residual_tolerance=tolerance, **lowmem,
                                             **extra)
            finally:
                self.graph_replays = kernel.replays
                self.graph_error = kernel.error
                kernel.release()
            timing_sync()
            self.solve_ms = 1000 * (time.perf_counter() - tick)
            return result
        if cap is not None and cap < kwargs.get("maximum_subspace", cap + 1):
            kwargs["maximum_subspace"] = cap
            self.subspace_cap = cap
        try:
            result = block_davidson(tda_action(self.gaps, kernel), diagonal, roots=roots,
                                    residual_tolerance=tolerance, **kwargs)
        finally:
            self.graph_replays = kernel.replays
            self.graph_error = kernel.error
            kernel.release()
        timing_sync()
        self.solve_ms = 1000 * (time.perf_counter() - tick)
        return result
