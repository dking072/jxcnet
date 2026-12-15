"""Dense restricted SCF for large systems: the reference SCFSolver state machine with cheaper linear algebra.

Same iteration contract as model.pbe_operator.SCFSolver.run_to_threshold, as wrapped by
model.hybrid.restricted_force_state.converge_restricted_force_state:
  * density damping 0.5 on iterations 0 and 1, then CDIIS (history 8, regularization 1e-12, PySCF
    AO error S P F - F P S, newest-Fock fallback), no post-DIIS damping;
  * residual = Cholesky-orthonormal commutator RMS normalized to the OV RMS;
  * a non-projector accepted density is rebuilt from its occupied orbitals and reconverged.

Differences in linear algebra only (same fixed point, same trajectory to rounding):
  * the Cholesky frame S = L L^T and L^-1 are formed once per geometry, not on every iteration;
  * the iteration lives in the orthonormal frame: A = L^-1 F L^-T and D = L^T P L.  The DIIS history
    stores A (extrapolation is linear), so the extrapolated Fock is never transformed again; the AO
    error is L (D A - A D) L^T;
  * above `refine_above` orbitals the eigensolver is FP32 eigh followed by FP64 Newton refinement of
    the occupied subspace (GEMM only).  The final eigensystem is refined in full (Ogita-Aishima);
  * above `refine_above` the DIIS history is stored as FP32 differences from a fixed FP64 reference
    (the extrapolation weights sum to one) and FP32 errors with an FP64 Gram.

FP64 GEMMs are fastest with cuBLAS fixed-point emulation on consumer Blackwell GPUs.  It must be
enabled before the first cuBLAS handle (see `enable_fp64_emulation`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

PROJECTOR_TOLERANCE = 1e-9


def enable_fp64_emulation(strategy="eager"):
    """Set the cuBLAS FP64 fixed-point emulation variables; effective only before the first GEMM."""
    os.environ.setdefault("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
    os.environ.setdefault("CUBLAS_EMULATION_STRATEGY", strategy)


def _sym(a):
    return 0.5 * (a + a.mT)


def _fp64_eigh(device):
    mode = os.environ.get("MLES_SCF_FP64_EIGH", "auto")
    if mode != "auto":
        return mode == "1"
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device) in ((8, 0), (9, 0), (10, 0))


def _purify(device, n=0):
    """MLES_SCF_PURIFY: the small-mode iteration density by trace-correcting purification instead of eigh (auto
    (default): where the FP64 iteration eigh applies, i.e. full-rate FP64 GPUs unless MLES_SCF_FP64_EIGH=0; 1; 0), up
    to MLES_SCF_PURIFY_MAX_N orthonormal orbitals (default 2048: ~50 FP64 GEMMs of n^3 against one eigh, the eigh is
    faster above ~2000 on the B200)."""
    mode = os.environ.get("MLES_SCF_PURIFY", "auto")
    if int(n) > int(os.environ.get("MLES_SCF_PURIFY_MAX_N", "2048")):
        return False
    if mode != "auto":
        return mode == "1" and torch.device(device).type == "cuda"
    return _fp64_eigh(device)


def _capture_call():
    """MLES_TC2_CAPTURE_CALL (default 1): the purifier call of an SCF from which its step block is a CUDA graph (1: the
    first call, whose blocks then replay too; 2: the second, as before -- the first call's blocks ran eagerly).  The
    same kernels either way."""
    return max(1, int(os.environ.get("MLES_TC2_CAPTURE_CALL", "1")))


class TC2Purifier:
    """D = 2 P with P the spectral projector of a symmetric FP64 A onto its ``nocc`` lowest eigenvectors, by the
    trace-correcting purification of Niklasson (Phys. Rev. B 66, 155115 (2002)): X0 = (e_max I - A) / (e_max - e_min)
    with Gershgorin bounds, then X <- X^2 while tr X > nocc, else 2X - X^2, until tr(X - X^2) = tr X - |X|_F^2 is at
    rounding.  Every iterate is a polynomial in A, so the limit is the eigh projector to rounding (1e-14 on test
    spectra) without its tridiagonalization: the iteration eigh of the dense SCF is a latency-bound cuSOLVER call
    (~130 kernels, 4.5 ms at 440 orbitals on a B200), the purification ~50 FP64 GEMMs that replay as CUDA graphs of
    ``block`` steps (captured on the first call of an SCF, MLES_TC2_CAPTURE_CALL; no host synchronization inside a
    block, one per block for the convergence test).  None when it does not converge in ``maximum`` steps or the trace
    misses nocc (a vanishing gap): the caller falls back to eigh, which applies its gap check."""

    def __init__(self, nocc, *, block=8, maximum=256, tolerance=1e-11):
        self.nocc, self.block, self.maximum, self.tolerance = int(nocc), int(block), int(maximum), float(tolerance)
        self.x = self.graph = None
        self.calls = self.steps = self.failures = 0

    def _steps(self, x):
        for _ in range(self.block):
            x2 = torch.mm(x, x)
            w = (x.diagonal().sum() < self.nocc).to(x.dtype).mul_(2.0)
            x.copy_(torch.lerp(x2, x, w))

    def __call__(self, a):
        n = a.shape[0]
        if self.x is None or self.x.shape != a.shape:
            self.x, self.graph = torch.empty_like(a), None
        diagonal = a.diagonal()
        radius = a.abs().sum(1) - diagonal.abs()
        lo, hi = (diagonal - radius).min(), (diagonal + radius).max()
        x = self.x
        torch.neg(a, out=x)
        x.diagonal().add_(hi)
        x.div_(hi - lo)
        self.calls += 1
        steps = 0
        # the previous call's step count less one block run without convergence tests (one host synchronization
        # each): consecutive SCF iterations need about the same count, and a converged projector is a fixed point
        blind = max(0, getattr(self, "_last_steps", 0) - self.block) if self.graph is not None else 0
        while steps < blind:
            self.graph.replay()
            steps += self.block
        while steps < self.maximum:
            if self.graph is not None:
                self.graph.replay()
            elif self.calls >= _capture_call() and torch.cuda.is_available() and x.is_cuda:
                graph = torch.cuda.CUDAGraph()
                start = x.clone()
                from scripts.cuda_graph_replay import graph_capture
                try:
                    with graph_capture(graph):          # (synchronizes first; no allocator cache flush)
                        self._steps(x)
                    self.graph = graph
                    x.copy_(start)
                    graph.replay()
                except Exception:          # noqa: BLE001  (not capturable here: eager blocks)
                    self.graph = None
                    torch.cuda.synchronize()
                    x.copy_(start)
                    self._steps(x)
                    self.calls = -(1 << 30)          # no further capture attempts
            else:
                self._steps(x)
            steps += self.block
            trace = x.diagonal().sum()
            defect, count = torch.stack(((trace - x.square().sum()).abs(), trace)).tolist()
            if defect <= self.tolerance * n:
                if abs(count - self.nocc) > 0.5:
                    break                       # another occupation (a vanishing gap): eigh decides
                if abs(count - self.nocc) <= 1e-8:
                    self.steps += steps
                    self._last_steps = steps
                    return _sym(2.0 * x)
                # the idempotency test passes before the trace has settled at large n (tolerance * n ~ 1e-8):
                # one more block (quadratic convergence) instead of the eigh fallback
        self.failures += 1
        return None


class SCFStall(ValueError):
    """Raised by DenseRestrictedSCF(stall="raise") at an operator-noise plateau; carries the last AO density (a
    guess for a restart in a better-conditioned frame)."""

    def __init__(self, message, density):
        super().__init__(message)
        self.density = density


class SCFNotConverged(ValueError):
    """An unconverged DenseRestrictedSCF run (maximum iterations, or no residual improvement over
    `fallback_window` iterations above the FP32-floor switch level); carries the lowest-residual AO density seen."""

    def __init__(self, message, density, trigger, iterations, best_rms):
        super().__init__(message)
        self.density, self.trigger, self.iterations, self.best_rms = density, trigger, int(iterations), best_rms


def _fallback_settings():
    """Non-convergence fallback of the dense SCFs (MLES_SCF_FALLBACK=0 disables it): (window, shift Ha, damping,
    damped iterations, shifted iterations, hand-off residual)."""
    return (int(os.environ.get("MLES_SCF_FALLBACK_WINDOW", "60")), float(os.environ.get("MLES_SCF_FALLBACK_SHIFT", "0.4")),
            float(os.environ.get("MLES_SCF_FALLBACK_DAMPING", "0.4")), 10, 150, 1e-5)


@dataclass
class DenseSCFStep:
    iteration: int
    residual_rms: float
    damping: float
    diis_size: int


class DenseSCFState:
    """Field-compatible with RestrictedForceState for the runtime's consumers.

    energies / coefficients (AO, C^T S C = I) of the final F: computed on first access when a solver
    callback is given (large mode; ground-state forces need only the retained occupied orbitals)."""

    def __init__(self, density, fock, energies, coefficients, projector_metrics, projector_rebuilds,
                 total_fock_builds, steps, retained_occupied=None, eigensystem=None):
        self.density, self.fock = density, fock
        self._energies, self._coefficients, self._eigensystem = energies, coefficients, eigensystem
        self.projector_metrics, self.projector_rebuilds = projector_metrics, projector_rebuilds
        self.total_fock_builds, self.steps = total_fock_builds, steps
        self.retained_occupied = retained_occupied     # AO C with density = 2 C C^T (large mode)

    def release_eigensystem(self):
        """Drop the deferred final eigensystem (it keeps the orthonormal Fock and the frame alive, ~2 n^2 FP64)."""
        if self._energies is None:
            self._eigensystem = None

    def _resolve(self):
        if self._energies is None:
            if self._eigensystem is None:
                raise ValueError("the final eigensystem was released")
            self._energies, self._coefficients = self._eigensystem()
            self._eigensystem = None

    @property
    def energies(self):
        self._resolve()
        return self._energies

    @property
    def coefficients(self):
        self._resolve()
        return self._coefficients

    @property
    def trajectory(self):
        return self


class CholeskyFrame:
    """S = L L^T; L^-1 is formed on first use (the large-n solver works with triangular solves only)."""

    def __init__(self, overlap):
        self.l = torch.linalg.cholesky(_sym(overlap.double()))
        self._linv = None

    @property
    def linv(self):
        if self._linv is None:
            eye = torch.eye(self.l.shape[0], dtype=self.l.dtype, device=self.l.device)
            self._linv = torch.linalg.solve_triangular(self.l, eye, upper=False)
        return self._linv

    def orthonormal_fock(self, f):
        return _sym(self.linv @ f @ self.linv.mT)

    def orthonormal_density(self, p):
        return _sym(self.l.mT @ p @ self.l)

    def ao_density(self, d):
        return _sym(self.linv.mT @ d @ self.linv)

    def ao_error(self, commutator):
        """S P F - F P S for the orthonormal commutator R = A D - D A (= -L R L^T)."""
        return -(self.l @ commutator @ self.l.mT)

    def ao_coefficients(self, u):
        return self.linv.mT @ u

    # triangular-solve forms (no L^-1): large-n solver
    @property
    def dimension(self):
        return self.l.shape[0]

    def orthonormal_fock_solve(self, f):
        left = torch.linalg.solve_triangular(self.l, f, upper=False)                 # L^-1 F
        return _sym(torch.linalg.solve_triangular(self.l, left.mT, upper=False))     # L^-1 F L^-T

    def orbitals_to_ao(self, u):
        """AO coefficients L^-T U of orthonormal-frame vectors U."""
        return torch.linalg.solve_triangular(self.l.mT, u, upper=True)


class CanonicalFrame:
    """Canonical orthogonalization X = U s^-1/2 over the overlap eigenvectors with s > threshold.

    Directions of the nearly linearly dependent diffuse subspace (s below the threshold) are removed from
    the variational space.  Any AO-space operator error is amplified there by 1/s; the atom-pair-fitted
    K0 reference produced spurious occupied states this way (atorvastatin: -6 eV in an s ~ 1e-6 direction).
    Same interface as CholeskyFrame; the orthonormal dimension m = number of retained directions."""

    def __init__(self, overlap, threshold=1e-5, eigensystem=None):
        s = _sym(overlap.double())
        n = s.shape[0]
        eps, u = overlap_eigh(s) if eigensystem is None else eigensystem
        keep = eps > float(threshold)
        self.removed = int((~keep).sum())
        self.smin = float(eps[0])
        self.x = u[:, keep] * eps[keep].rsqrt()[None, :]                            # n x m
        self.sx = s @ self.x                                                         # X^+T = S X (m columns)
        if n > 3000 and overlap_eigh_mode() == "fp32" and os.environ.get("MLES_FRAME_REORTHO", "1") != "0":
            # The FP32 eigenvectors (even refined) leave X^T S X - I ~ 1e-6 in the directions of small s (their
            # residual is amplified by 1/s): the retained-subspace coefficients C = X U are then not S-orthonormal
            # and the force Lagrangian's projector check (1e-9) fails from ~3000 AOs on (290-atom alkane:
            # defect 2.5e-6, electron count +3.6e-4).  Two FP64 Cholesky-QR passes in the S metric make the frame
            # S-orthonormal to FP64 precision without changing the retained subspace (MLES_FRAME_REORTHO=0: off).
            for _ in range(2):
                g = _sym(self.x.mT @ self.sx)
                lower = torch.linalg.cholesky(g)
                self.x = torch.linalg.solve_triangular(lower, self.x.mT, upper=False).mT
                self.sx = torch.linalg.solve_triangular(lower, self.sx.mT, upper=False).mT
        del s, u

    @property
    def dimension(self):
        return self.x.shape[1]

    def orthonormal_fock(self, f):
        return _sym(self.x.mT @ (f @ self.x))

    orthonormal_fock_solve = orthonormal_fock

    def orthonormal_density(self, p):
        return _sym(self.sx.mT @ (p @ self.sx))

    def ao_density(self, d):
        return _sym(self.x @ (d @ self.x.mT))

    def ao_error(self, commutator):
        return -(self.sx @ commutator @ self.sx.mT)

    def ao_coefficients(self, u):
        return self.x @ u

    def orbitals_to_ao(self, u):
        return self.x @ u


def _occupied_newton(a, eps, u, nocc, steps):
    """FP64 Newton refinement of the occupied subspace of A from approximate eigenvectors (columns of u).

    Each step solves the OV Sylvester equation in the approximate virtual eigenbasis; the error
    contracts by about eps32 |A| / gap per step.
    """
    uo, uv = u[:, :nocc], u[:, nocc:]
    eo, ev = eps[:nocc], eps[nocc:]
    for _ in range(steps):
        g = uo.mT @ uo
        uo = uo @ torch.linalg.inv(torch.linalg.cholesky(g)).mT      # Cholesky-QR orthonormalization
        auo = a @ uo
        q = auo - uo @ (uo.mT @ auo)
        y = (uv.mT @ q) / (eo[None, :] - ev[:, None])
        uo = uo + uv @ y
        uv = uv - uo @ (uo.mT @ uv)      # keep the approximate virtual basis orthogonal to the update
    g = uo.mT @ uo
    return uo @ torch.linalg.inv(torch.linalg.cholesky(g)).mT


def overlap_eigh_mode():
    """MLES_OVERLAP_EIGH: eigendecomposition of the AO overlap S for the near-null treatments (CanonicalFrame, the smooth
    metric of scripts/smooth_metric.py).  "fp64" (default): FP64 eigh at every size.  "fp32": above 3000 AOs FP32 eigh
    + two Ogita-Aishima FP64 steps (the former path; TM family pin, scripts/runtime_model.py).

    The refinement only orthonormalizes eigenvalue clusters, and the near-null region of a large def2-SVPD overlap is
    one cluster (290-atom alkane: 530 directions below 3 tau at tau 1e-3): there the FP32 eigenvectors keep a
    geometry-random rotation inside the cluster, and the smooth metric f(S) and penalty lambda(S), which vary by
    ~shift / tau across it, inherit it as 1e-3 Ha energy jumps between geometries 1.25e-3 bohr apart (FD "errors" of
    2-3 eV/A).  With FP64 eigenvectors the jumps vanish (residual 3.2e-5 Ha = the grid-readout floor, as the hard cut).
    Cost of the FP64 eigh: 0.42 / 2.9 / 10.8 s at 3472 / 6928 / 11536 AOs on an RTX 5090 (FP32 + refinement 0.16 / 0.57
    / 2.2 s); full-rate FP64 GPUs (H100 / H200 / B200) much less."""
    mode = os.environ.get("MLES_OVERLAP_EIGH", "fp64").strip().lower()
    if mode not in ("fp64", "fp32"):
        raise ValueError(f"MLES_OVERLAP_EIGH={mode!r}: fp64 or fp32")
    return mode


def overlap_eigh(s, *, refine_above=3000):
    """(eigenvalues, eigenvectors) FP64 of the symmetric FP64 overlap ``s`` (overlap_eigh_mode)."""
    if s.shape[0] > int(refine_above) and overlap_eigh_mode() == "fp32":
        eps, u = torch.linalg.eigh(s.float())
        return refine_eigh(s, eps.double(), u.double(), iterations=2)
    return torch.linalg.eigh(s)


def refine_eigh(a, eps, u, iterations=2):
    """Ogita-Aishima refinement of all eigenpairs (GEMM only); clusters are only orthonormalized.

    Buffers are reused in place: peak extra memory is about four n x n matrices.
    """
    n = a.shape[0]
    norm_a = float(eps.abs().max())
    for _ in range(iterations):
        r = torch.eye(n, dtype=a.dtype, device=a.device)
        r.addmm_(u.mT, u, alpha=-1.0)
        s = a @ u
        s = u.mT @ s
        sd = s.diagonal().clone()
        lam = sd / (1.0 - r.diagonal())
        off = (float(s.square().sum()) - float(sd.square().sum()) + float((sd - lam).square().sum())) ** 0.5
        delta = 2.0 * (off + norm_a * float(r.norm()))
        s.addcmul_(r, lam[None, :])                       # S + lam_j R
        diff = lam[None, :] - lam[:, None]
        cluster = diff.abs() <= delta
        s.div_(diff)
        del diff
        s[cluster] = 0.5 * r[cluster]
        del cluster, r
        u = u + u @ s
        del s
    order = torch.argsort(lam)
    return lam[order], u[:, order]


class _LowRankCommutator:
    """R = 2 (G U^T - U G^T) kept as its n x nocc factors (FP32): the orthonormal-frame commutator of an
    idempotent D = 2 U U^T with G = (I - U U^T) A U.  Memory 2 n nocc instead of n^2."""

    def __init__(self, g, u):
        self.g, self.u = g, u

    def dense_dot(self, dense):
        """<dense, R> for a dense (antisymmetric) matrix."""
        return 2.0 * ((dense @ self.u * self.g).sum(dtype=torch.float64)
                      - (dense @ self.g * self.u).sum(dtype=torch.float64))

    def dot(self, other):
        """<R1, R2> = 8 [ sum((G1^T G2) o (U1^T U2)) - sum((G1^T U2) o (U1^T G2)) ] (nocc x nocc products)."""
        gg, uu = self.g.mT @ other.g, self.u.mT @ other.u
        gu, ug = self.g.mT @ other.u, self.u.mT @ other.g
        return 8.0 * ((gg * uu).sum(dtype=torch.float64) - (gu * ug).sum(dtype=torch.float64))


def _error_dot(x, y):
    if isinstance(x, _LowRankCommutator) and isinstance(y, _LowRankCommutator):
        return x.dot(y)
    if isinstance(x, _LowRankCommutator):
        return x.dense_dot(y)
    if isinstance(y, _LowRankCommutator):
        return y.dense_dot(x)
    return _dot64(x, y)


def _dot64(x, y, rows=1024):
    """FP64-accumulated Frobenius product of two (possibly FP32) matrices without full upcasts."""
    total = torch.zeros((), dtype=torch.float64, device=x.device)
    for i in range(0, x.shape[0], rows):
        total += (x[i:i + rows].double() * y[i:i + rows].double()).sum()
    return total


class DenseRestrictedSCF:
    """Reference SCFSolver state machine (see module docstring) with large-n linear algebra.

    Small mode (n <= refine_above): FP64 eigh and the PySCF AO DIIS error, as the accepted solver.
    Large mode: the orthonormal Fock by two triangular solves; FP32 eigh plus FP64 Newton refinement of
    the occupied subspace; after the damped iterations the density is kept as its occupied orbitals Uo
    (D = 2 Uo Uo^T, P = 2 C C^T with C = L^-T Uo), the residual is the occupied-virtual block
    G = (I - Uo Uo^T) A Uo (||[A, D]||^2 = 8 ||G||^2, no n^3 commutator) and CDIIS uses the orthonormal
    commutator 2 (G Uo^T - Uo G^T) stored in FP32 (FP64 Gram).  Same fixed point; the DIIS metric is the
    orthonormal one instead of the AO one, so trajectories differ from the accepted solver at rounding.
    """

    def __init__(self, overlap, nocc, *, damping=0.5, diis_start=2, history=8, regularization=1e-12,
                 tolerance=5e-7, maximum_iterations=100, gap_floor=1e-7, refine_above=3000, fp32_occupied_above=256,
                 newton_steps=1, final_refine_iterations=None, maximum_rebuilds=3, lindep_threshold=None,
                 precise_builder=None, precise_switch_below=5e-5, precise_stall_window=3, precise_stall_ratio=0.5,
                 stall="precise", fallback=None, adiis=None):
        # lindep_threshold: canonical orthogonalization dropping overlap directions below it (None: Cholesky)
        self.frame = CholeskyFrame(overlap) if lindep_threshold is None else CanonicalFrame(overlap, lindep_threshold)
        self.nocc, self.n = int(nocc), self.frame.dimension
        self.damping, self.diis_start, self.history = float(damping), int(diis_start), int(history)
        self.regularization, self.tolerance = float(regularization), float(tolerance)
        self.maximum_iterations, self.gap_floor = int(maximum_iterations), float(gap_floor)
        self.large = self.n > int(refine_above)
        # Iteration eigensolver: FP32 eigh + FP64 Newton refinement of the occupied subspace above this size in
        # either mode (projector error ~1e-12 after one step; FP64 eigh is 2-3x slower on FP64-light GPUs).  On GPUs
        # with full-rate FP64 (compute capability 8.0 / 9.0 / 10.0) the FP64 eigh costs the same as the FP32 one
        # (H200: 6.3 ms at 650 orbitals both): small mode then takes it directly, without the Newton step
        # (MLES_SCF_FP64_EIGH = auto (default) / 1 / 0).
        self.fp32_occupied = self.n > int(fp32_occupied_above) and not _fp64_eigh(overlap.device)
        self.newton_steps, self.maximum_rebuilds = int(newton_steps), int(maximum_rebuilds)
        # Final eigensystem above refine_above: Ogita-Aishima iterations from the FP32 eigh
        # (MLES_FINAL_REFINE_ITERATIONS, default 1), then a Cholesky-QR (eigensystem()).
        self.final_refine_iterations = int(os.environ.get("MLES_FINAL_REFINE_ITERATIONS", "1")
                                           if final_refine_iterations is None else final_refine_iterations)
        # Precision ladder: when the residual stalls below precise_switch_below (the FP32 operator noise floor of
        # large systems), the remaining Fock builds use precise_builder (FP64 K / FP64 tiled B97).
        self.precise_builder = precise_builder
        # Stalled = below the switch level and no halving over the last `window` residuals: rms > ratio x their
        # maximum (a plateau at the FP32 floor, 1e-6 at 70 atoms to 2e-5 for 192-atom water; DIIS descents such
        # as 3.9e-4 -> 1.6e-4 -> 1.3e-5 -> 9.8e-6 do not trigger it).
        self.precise_switch_below, self.precise_stall_window = float(precise_switch_below), int(precise_stall_window)
        self.precise_stall_ratio = float(precise_stall_ratio)
        # stall="raise": at the plateau raise SCFStall (with the AO density) instead of switching to precise_builder
        self.stall = stall
        self.precise_from = None
        self._timing_enabled, self.phase_s, self._last = False, {}, None
        # Non-convergence fallback (default on; MLES_SCF_FALLBACK=0 off): an SCF that ends unconverged (maximum
        # iterations, or no 10% residual improvement for `fallback_window` iterations while above the FP32-floor
        # switch level, i.e. not the precise-ladder plateau) restarts from its lowest-residual density with a
        # virtual level shift, F' = F + mu (S - S P S / 2) (orthonormal frame: A + mu (I - D / 2)), damped for the
        # first iterations, then CDIIS on the shifted Fock, until the unshifted residual is below the hand-off
        # level; the shift is then dropped and the ordinary iteration finishes, so the fixed point and the energy
        # are the original functional's.  A converged run never reaches it: its trajectory is bit-for-bit unchanged.
        if fallback is None:
            fallback = os.environ.get("MLES_SCF_FALLBACK", "1") == "1"
        self.fallback = bool(fallback)
        (self.fallback_window, self.fallback_shift, self.fallback_damping, self.fallback_damped,
         self.fallback_iterations, self.fallback_handoff) = _fallback_settings()
        self.fallback_info = None
        # ADIIS + CDIIS (small mode; MLES_SCF_ADIIS=1, the TM family default via scripts/runtime_model.py): far from
        # convergence the extrapolated Fock blends in the ADIIS interpolation (Hu and Yang, J. Chem. Phys. 132, 054109
        # (2010): the convex combination of the history minimizing the ARH energy model, no energies needed) with the
        # weight log(rms / lo) / log(hi / lo) clipped to [0, 1] (MLES_SCF_ADIIS_RANGE = "hi,lo", default 1e-2,1e-3);
        # below lo it is plain CDIIS, bit-for-bit, so the fixed point and the end game are unchanged.  The free-atom
        # start of compact Fe(II) / Sc complexes otherwise enters a DIIS limit cycle at rms ~1e-2 (near-degenerate
        # frontier orbitals during the iterations; MATHAT: 70 iterations, then the level-shift fallback).
        if adiis is None:
            adiis = os.environ.get("MLES_SCF_ADIIS", "0") == "1"
        self.adiis = bool(adiis) and not self.large
        hi, lo = (float(v) for v in os.environ.get("MLES_SCF_ADIIS_RANGE", "1e-2,1e-3").split(","))
        self.adiis_hi, self.adiis_lo = max(hi, lo), min(hi, lo)
        self.adiis_iterations = 0
        # small-mode iteration densities by purification on full-rate FP64 GPUs (MLES_SCF_PURIFY, TC2Purifier)
        self.purifier = (TC2Purifier(self.nocc) if not self.large and not self.fp32_occupied
                         and _purify(overlap.device, self.n) else None)

    # ---- frame transforms --------------------------------------------------------------------------
    def orthonormal_fock(self, f):
        if not self.large:
            return self.frame.orthonormal_fock(f)
        return self.frame.orthonormal_fock_solve(f)

    def ao_density(self, d, uo):
        if uo is None:
            return self.frame.ao_density(d)
        c = self.frame.orbitals_to_ao(uo)                                          # AO occupied coefficients
        return _sym(2.0 * c @ c.mT)

    # ---- eigensolver -------------------------------------------------------------------------------
    def _eigh(self, a):
        if not self.large:
            return torch.linalg.eigh(a)
        eps, u = torch.linalg.eigh(a.float())
        return eps.double(), u.double()

    def occupied(self, a):
        """Orthonormal occupied orbitals Uo (lowest nocc eigenvectors of A)."""
        if self.fp32_occupied and not self.large:
            eps, u = torch.linalg.eigh(a.float())
            eps, u = eps.double(), u.double()
        else:
            eps, u = self._eigh(a)
        gap = float(eps[self.nocc] - eps[self.nocc - 1])
        if gap < self.gap_floor:
            raise ValueError(f"HOMO-LUMO gap {gap:.3e} Ha below the eigensolver floor")
        if self.large or self.fp32_occupied:
            return _occupied_newton(a, eps, u, self.nocc, self.newton_steps)
        return u[:, :self.nocc]

    def occupied_density(self, a):
        """Orthonormal-frame density D = 2 Uo Uo^T (kept for callers of the dense form)."""
        uo = self.occupied(a)
        return _sym(2.0 * uo @ uo.mT)

    def eigensystem(self, a):
        eps, u = self._eigh(a)
        if self.large:
            eps, u = refine_eigh(a, eps, u, iterations=self.final_refine_iterations)
            if os.environ.get("MLES_FINAL_CHOLQR", "1") != "0":
                # One Ogita-Aishima step from the FP32 eigh leaves u^T u - I ~ 5e-7 at 3.5k orbitals (clustered
                # eigenvalues are only orthonormalized), so C_o C_o^T was no S-projector and the force Lagrangian's
                # check (1e-9) failed from ~3000 AOs on (a second step made it worse: 1.3e-5).  An FP64 Cholesky-QR
                # (lower-triangular mixing: the span of every leading block, the occupied space included, is kept)
                # makes u orthonormal to FP64 precision (MLES_FINAL_CHOLQR=0: off).
                g = u.mT @ u
                lower = torch.linalg.cholesky(_sym(g))
                u = torch.linalg.solve_triangular(lower, u.mT, upper=False).mT
        return eps, u

    # ---- residual / DIIS ---------------------------------------------------------------------------
    def _norm(self):
        return (8.0 * self.nocc * (self.n - self.nocc)) ** 0.5

    def residual(self, a, d, uo=None, *, need_error=True):
        """(rms, DIIS error source).  Dense D: the commutator A D - D A; idempotent D = 2 Uo Uo^T:
        the occupied-virtual block G, whose commutator is formed only when DIIS needs it."""
        if uo is None:
            commutator = a @ d
            commutator = commutator - commutator.mT
            return float(commutator.square().sum().sqrt()) / self._norm(), commutator
        au = a @ uo
        g = au - uo @ (uo.mT @ au)
        rms = float(g.square().sum().sqrt()) * 8.0 ** 0.5 / self._norm()
        if not need_error:
            return rms, None
        return rms, _LowRankCommutator(g.float(), uo.float())                     # 2 (G Uo^T - Uo G^T)

    def _host(self):
        """DIIS history in pinned host memory (env MLES_DIIS_HOST: 1 / 0 / auto = above 6000 orbitals): eight
        FP32 n x n deltas are ~4 GiB at 11k AOs; each entry is streamed back once per iteration."""
        import os
        mode = os.environ.get("MLES_DIIS_HOST", "auto")
        return mode == "1" or (mode == "auto" and self.large and self.n > 6000)

    @staticmethod
    def _to_host(x):
        return x.to("cpu", non_blocking=True).pin_memory() if x.is_cuda else x

    def _adiis_weight(self, rms):
        if not self.adiis or not (rms == rms) or rms <= self.adiis_lo:
            return 0.0
        import math
        return min(1.0, math.log(rms / self.adiis_lo) / math.log(self.adiis_hi / self.adiis_lo))

    def _adiis_update(self, density):
        """Extend the ADIIS trace matrix T_ij = tr(D_i A_j) (input densities D_i, output orthonormal Focks A_j of the
        DIIS history; A_j = reference + delta_j) by the newest entry."""
        values = self._values
        k = len(values)
        old = self._adiis_traces[1:, 1:] if self._adiis_traces.shape[0] >= k else self._adiis_traces
        self._densities.append(density.detach().double().clone())
        if len(self._densities) > k:
            del self._densities[0]
        reference = self._reference

        def trace(d, v):
            return _dot64(d, reference) + _dot64(d, v)
        traces = torch.zeros(k, k, dtype=torch.float64, device=reference.device)
        traces[:k - 1, :k - 1] = old
        newest_d, newest_v = self._densities[-1], values[-1]
        for i in range(k):
            traces[i, k - 1] = trace(self._densities[i], newest_v)
            traces[k - 1, i] = trace(newest_d, values[i])
        self._adiis_traces = traces

    def _adiis_coefficients(self):
        """argmin over the simplex of the ARH model 2 c.(T_in - T_nn) + c^T (T - T_.n - T_n. + T_nn) c (c = x^2 / |x|^2,
        BFGS from x = 1, as PySCF's ADIIS)."""
        import numpy as np
        from scipy.optimize import minimize
        t = self._adiis_traces.cpu().numpy()
        n = t.shape[0] - 1
        linear = t[:, n] - t[n, n]
        quadratic = t - t[:, n][:, None] - t[n][None, :] + t[n, n]

        def cost(x):
            c = x * x / (x @ x)
            return 2.0 * c @ linear + c @ quadratic @ c

        def grad(x):
            s = x @ x
            c = x * x / s
            g = 2.0 * linear + (quadratic + quadratic.T) @ c
            return 2.0 * x / s * (g - g @ c)
        result = minimize(cost, np.ones(n + 1), jac=grad, method="BFGS", tol=1e-9)
        c = result.x ** 2 / float(result.x @ result.x)
        return torch.as_tensor(c, dtype=torch.float64, device=self._adiis_traces.device)

    def _diis(self, a, commutator, density=None, rms=float("nan")):
        store = torch.float32 if self.large else torch.float64
        host = self._host()
        if self._reference is None:
            self._reference = a.clone()
            self._densities, self._adiis_traces = [], torch.zeros(0, 0, dtype=torch.float64, device=a.device)
        delta = (a - self._reference).to(store)
        self._values.append(self._to_host(delta) if host else delta)
        del delta
        # Small: the PySCF AO error S P F - F P S (accepted solver); large: the orthonormal commutator,
        # dense FP32 while D is damped, as its occupied-virtual factors once D is idempotent.
        if not self.large:
            error = self.frame.ao_error(commutator).to(store)
        elif isinstance(commutator, _LowRankCommutator):
            error = commutator
        else:
            error = commutator.to(store)
        if len(self._values) > self.history:
            del self._values[0], self._errors[0]
            self._gram = self._gram[1:, 1:]
        device = a.device
        adiis_weight = 0.0
        if self.adiis and density is not None:
            self._adiis_update(density)
            adiis_weight = self._adiis_weight(rms)

        def on_device(e):
            if isinstance(e, _LowRankCommutator):
                return _LowRankCommutator(e.g.to(device, non_blocking=True), e.u.to(device, non_blocking=True))
            return e.to(device, non_blocking=True)
        row = torch.stack([_error_dot(on_device(e), error) for e in self._errors] + [_error_dot(error, error)])
        if host:
            error = (_LowRankCommutator(self._to_host(error.g), self._to_host(error.u))
                     if isinstance(error, _LowRankCommutator) else self._to_host(error))
        self._errors.append(error)
        k = len(self._errors)
        gram = torch.zeros(k, k, dtype=torch.float64, device=a.device)
        gram[:k - 1, :k - 1] = self._gram
        gram[k - 1, :] = row
        gram[:, k - 1] = row
        self._gram = gram
        augmented = gram.new_zeros(k + 1, k + 1)
        augmented[0, 1:] = 1.0
        augmented[1:, 0] = 1.0
        augmented[1:, 1:] = gram + self.regularization * torch.eye(k, dtype=gram.dtype, device=gram.device)
        one_sync = os.environ.get("MLES_DIIS_ONE_SYNC", "1") != "0" and gram.is_cuda
        if one_sync:
            # (unit vectors from an index comparison: the element assignment right[0] = 1.0 is a host-to-device copy,
            # i.e. a synchronization)
            right = (torch.arange(k + 1, device=gram.device) == 0).to(gram.dtype)
        else:
            right = gram.new_zeros(k + 1)
            right[0] = 1.0
        solution, info = torch.linalg.solve_ex(augmented, right[:, None], check_errors=False)
        c = solution[1:, 0]
        if one_sync:
            # the failure test on the device and the weights read back once (c.tolist() below): one host
            # synchronization instead of three, the same weights
            fallback = (torch.arange(k, device=a.device) == k - 1).to(torch.float64)
            c = torch.where((info == 0) & torch.isfinite(c).all(), c, fallback)
        elif int(info) != 0 or not bool(torch.isfinite(c).all()):
            c = torch.zeros(k, dtype=torch.float64, device=a.device)
            c[-1] = 1.0
        if adiis_weight > 0.0 and k > 1:
            c = adiis_weight * self._adiis_coefficients() + (1.0 - adiis_weight) * c
            self.adiis_iterations += 1
        out = self._reference.clone()
        for weight, value in zip(c.tolist(), self._values):
            value = value.to(device, non_blocking=True)
            out.add_(value.double() if store != torch.float64 else value, alpha=weight)
            del value
        return _sym(out), k

    # ---- driver ------------------------------------------------------------------------------------
    def _tick(self, name):
        """Optional per-phase wall times (env MLES_DENSE_SCF_TIMING=1; synchronizes the device)."""
        if not self._timing_enabled:
            return
        import time
        torch.cuda.synchronize()
        now = time.perf_counter()
        if self._last is not None:
            self.phase_s[self._last[0]] = self.phase_s.get(self._last[0], 0.0) + now - self._last[1]
        self._last = (name, now)
        held = torch.cuda.memory_allocated() / 2**30
        self.phase_gib[name] = max(self.phase_gib.get(name, 0.0), held)

    def _run(self, guess, fock_builder):
        import os
        self._timing_enabled = os.environ.get("MLES_DENSE_SCF_TIMING") == "1"
        self.phase_s, self._last, self.phase_gib = {}, None, {}
        frame = self.frame
        self._tick("guess")
        # Large mode keeps the damped densities in the AO basis (P mixing is the same linear map as D
        # mixing): no orthonormal guess transform, no L^-1 and no dense n^3 density builds; the residual of
        # the damped iterations (0 .. diis_start-1) is not formed (no convergence is possible from the
        # superposition guess), and the dense orthonormal D appears once, for the first DIIS error.
        p_damped = guess.double() if self.large else None
        d = None if self.large else frame.orthonormal_density(guess.double())
        uo = None
        self._values, self._errors, self._reference = [], [], None
        self._gram = torch.zeros(0, 0, dtype=torch.float64, device=guess.device)
        steps, builds = [], 0
        self.iteration_gib = []
        best_rms, best_p, last_improvement = float("inf"), None, 0
        for iteration in range(self.maximum_iterations):
            if self._timing_enabled:
                self.iteration_gib.append(round(torch.cuda.memory_allocated() / 2**30, 2))
            # Large-n memory: every n x n temporary is released as soon as it is consumed (each is ~1 GiB at
            # 11k AOs); P and F are kept only for the converged return.
            self._tick("ao_density")
            p = p_damped if p_damped is not None else self.ao_density(d, uo)
            self._tick("fock")
            f = (self.precise_builder if self.precise_from is not None else fock_builder)(p)
            builds += 1
            self._tick("orthonormal_fock")
            a = self.orthonormal_fock(f.double())
            self._tick("residual")
            diis = iteration >= self.diis_start
            if p_damped is not None:
                if not diis:
                    rms, commutator = float("nan"), None
                else:
                    d = frame.orthonormal_density(p_damped)          # first DIIS error: dense, once
                    p_damped = None
                    rms, commutator = self.residual(a, d, None, need_error=True)
            else:
                rms, commutator = self.residual(a, d, uo, need_error=diis)
            if rms < self.tolerance:
                steps.append(DenseSCFStep(iteration, rms, 0.0, 0))
                self._tick("done")
                return d, uo, p, f, a, steps, builds
            if self.fallback and rms == rms:                     # (nan: the residual-free damped iterations)
                if rms < best_rms:
                    if rms < 0.9 * best_rms:
                        last_improvement = iteration
                    best_rms = rms
                    best_p = p.detach().clone()
                if (self.fallback_window and self.precise_from is None and rms >= self.precise_switch_below
                        and iteration - last_improvement >= self.fallback_window):
                    raise SCFNotConverged(f"SCF residual not improving ({rms:.2e} after {iteration + 1} iterations)",
                                          best_p, "no_improvement", iteration + 1, best_rms)
            if ((self.precise_builder is not None or self.stall == "raise") and self.precise_from is None
                    and rms < self.precise_switch_below):
                window = [step.residual_rms for step in steps[-self.precise_stall_window:]]
                if len(window) == self.precise_stall_window and rms > self.precise_stall_ratio * max(window):
                    if self.stall == "raise":
                        raise SCFStall(f"SCF plateau at residual {rms:.2e}", p.detach())
                    self.precise_from = iteration + 1          # stalled at the FP32 floor: precise from here on
            del p, f
            self._tick("diis")
            if diis:
                effective, k = self._diis(a, commutator, d if uo is None else None, rms)
                damping = 0.0
                del a
            else:
                effective, k, damping = a, 0, self.damping
                del a
            del commutator
            self._tick("eigensolver")
            if self.purifier is not None and p_damped is None and not self.large:
                projector = self.purifier(effective)            # D = 2 P directly (None: eigh below)
                if projector is not None:
                    del effective
                    if damping:
                        if d is None:
                            d = _sym(2.0 * uo @ uo.mT)
                        d.mul_(damping).add_(projector, alpha=1.0 - damping)
                    else:
                        d = projector
                    uo = None
                    del projector
                    steps.append(DenseSCFStep(iteration, rms, damping, k))
                    continue
            occupied = self.occupied(effective)
            del effective
            if damping and p_damped is not None:
                c = frame.orbitals_to_ao(occupied)                                      # AO coefficients
                p_damped = p_damped.mul(damping).add_(_sym(2.0 * c @ c.mT), alpha=1.0 - damping)
                del c
            elif damping:
                if d is None:
                    d = _sym(2.0 * uo @ uo.mT)
                d.mul_(damping).add_(_sym(2.0 * occupied @ occupied.mT), alpha=1.0 - damping)
                uo = None
            elif self.large:
                d, uo = None, occupied          # idempotent: keep the orbitals only
            else:
                d, uo = _sym(2.0 * occupied @ occupied.mT), None
            del occupied
            steps.append(DenseSCFStep(iteration, rms, damping, k))
        raise SCFNotConverged("SCF did not converge for the restricted force state; residuals "
                              + " ".join(f"{step.residual_rms:.2e}" for step in steps[-12:]),
                              best_p, "max_iterations", self.maximum_iterations, best_rms)

    def _shifted(self, density, fock_builder, handoff):
        """The level-shifted restart of the non-convergence fallback, from the AO density ``density``, until the
        unshifted residual is below ``handoff``; returns (AO density, unshifted AO Fock, orthonormal Fock and density
        of the last iteration, iterations, its unshifted residual)."""
        frame = self.frame
        d = frame.orthonormal_density(density.double())
        eye = torch.eye(d.shape[0], dtype=d.dtype, device=d.device)
        self._values, self._errors, self._reference = [], [], None
        self._gram = torch.zeros(0, 0, dtype=torch.float64, device=d.device)
        rms = float("inf")
        iteration = 0
        for iteration in range(1, self.fallback_iterations + 1):
            p = frame.ao_density(d)
            f = (self.precise_builder if self.precise_from is not None else fock_builder)(p)
            a = self.orthonormal_fock(f.double())
            rms, _ = self.residual(a, d, None, need_error=False)            # the unshifted residual decides
            if rms < handoff:
                return p, f, a, d, iteration, rms
            shifted = a + self.fallback_shift * (eye - 0.5 * d)
            if iteration <= self.fallback_damped:
                occupied = self.occupied(shifted)
                d = d.mul(self.fallback_damping).add_(_sym(2.0 * occupied @ occupied.mT),
                                                       alpha=1.0 - self.fallback_damping)
            else:
                _, commutator = self.residual(shifted, d, None, need_error=True)
                effective, _ = self._diis(shifted, commutator)
                occupied = self.occupied(effective)
                d = _sym(2.0 * occupied @ occupied.mT)
            del p, f, a, shifted
        return frame.ao_density(d), None, None, d, iteration, rms

    def projector_metrics(self, d, uo=None):
        if uo is not None:
            # D = 2 Uo Uo^T: idempotency and electron count follow from the orthonormality of Uo.
            g = uo.mT @ uo
            defect = (g - torch.eye(self.nocc, dtype=g.dtype, device=g.device)).norm()
            count = 2.0 * float(g.trace())
            count_error = abs(count - 2 * self.nocc)
            valid = bool(torch.isfinite(g).all()) and float(defect) <= PROJECTOR_TOLERANCE and count_error <= 1e-8
            return dict(valid_restricted_projector=valid, relative_projector_defect=float(defect),
                        electron_count=count, electron_count_error=count_error)
        scale = d.norm().clamp_min(1.0)
        defect = (0.5 * d @ d - d).norm() / scale
        count_error = (d.trace() - 2 * self.nocc).abs()
        valid = (bool(torch.isfinite(d).all()) and float(defect) <= PROJECTOR_TOLERANCE
                 and float(count_error) <= 1e-8)
        return dict(valid_restricted_projector=valid, relative_projector_defect=float(defect),
                    electron_count=float(d.trace()), electron_count_error=float(count_error))

    @torch.no_grad()
    def converge(self, guess, fock_builder):
        total, all_steps = 0, []
        self.fallback_info = None
        for rebuild in range(self.maximum_rebuilds + 1):
            try:
                d, uo, p, f, a, steps, builds = self._run(guess, fock_builder)
            except SCFNotConverged as failure:
                if (not self.fallback or failure.density is None or self.fallback_info is not None
                        or (failure.best_rms < self.precise_switch_below and failure.trigger != "max_iterations")):
                    # a no-improvement stop at the FP32 floor: a restart does not help (a run that reaches the
                    # iteration limit while still descending below that level does restart from its best density)
                    raise
                start, _, _, _, shifted, rms = self._shifted(failure.density, fock_builder, self.fallback_handoff)
                self.fallback_info = dict(scf_fallback=1, scf_fallback_trigger=failure.trigger,
                                          scf_fallback_first_iterations=failure.iterations,
                                          scf_fallback_best_rms=failure.best_rms,
                                          scf_fallback_shifted_iterations=shifted, scf_fallback_handoff_rms=rms)
                total += failure.iterations + shifted
                self._values, self._errors, self._reference = [], [], None
                try:
                    d, uo, p, f, a, steps, builds = self._run(start, fock_builder)    # unshifted, as any run
                    self.fallback_info["scf_fallback_final_iterations"] = builds
                except SCFNotConverged as second:
                    # the unshifted iteration lost it again: converge the shifted iteration itself to the tolerance
                    # (judged on the unshifted residual: the same fixed point) from its lowest-residual density
                    restart = second.density if second.density is not None else start
                    p, f, a, d, builds, rms = self._shifted(restart, fock_builder, self.tolerance)
                    self.fallback_info.update(scf_fallback_final_iterations=second.iterations,
                                              scf_fallback_shifted_to_tolerance=builds, scf_fallback_final_rms=rms)
                    if f is None:
                        raise
                    uo, steps = None, [DenseSCFStep(builds, rms, 0.0, 0)]
                    total += second.iterations
            total += builds
            all_steps += steps
            metrics = self.projector_metrics(d, uo)
            del d
            # The DIIS history is several GiB at 10k AOs; the returned state (and its lazy eigensystem) must
            # not keep it alive.
            self._values, self._errors, self._reference = [], [], None

            def final(a=a):
                eps, u = self.eigensystem(a)
                return eps, (self.frame.orbitals_to_ao(u) if self.large else self.frame.ao_coefficients(u))
            if metrics["valid_restricted_projector"]:
                retained = self.frame.orbitals_to_ao(uo) if uo is not None else None
                # lazy: the final eigensystem serves TDA / orbital reports only
                return DenseSCFState(p, f, None, None, metrics, rebuild, total, all_steps, retained, final)
            eps, coefficients = final()
            c = coefficients[:, :self.nocc]
            guess = _sym(2.0 * c @ c.mT)
        raise ValueError(f"SCF repeatedly stopped at a non-projector density: {metrics}")
