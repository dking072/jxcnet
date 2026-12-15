"""TDA exchange action of the linear THC context in the MO chart (exact reformulation, no approximation).

The production action (scripts/qm9_k_thc_linear.LinearTHCContext.tda_action) forms the AO transition density
D = C_o X C_v^T, applies the one-sided THC map

    K1(D) = - sum_{ordered (A, B)} C_A^T (H_AB o C_A D[loc_A, loc_B] C_B^T) C_B

(both orders for A != B, once for A = B; H_BA = H_AB^T) and projects C_o^T K1 C_v.  Every pair then costs
~2 x 300^2 x L6 per direction, with L6 the chart's AO support (~800 AOs at 76 atoms with the 12-A support).

Here the chart is evaluated once per geometry on the MOs, Phi_o^A = C_A C_o[loc_A] [300, nocc] and
Phi_v^A = C_A C_v[loc_A] [300, nvir], so that

    C_A D[loc_A, loc_B] C_B^T = Phi_o^A X Phi_v^B^T = Phi_o^A Z_B,       Z_B = X Phi_v^B^T  [nocc, 300]
    C_o^T K1 C_v = - sum_{(A,B)} Phi_o^A^T (H_AB o Phi_o^A Z_B) Phi_v^B = - sum_B R_B Phi_v^B,
    R_B = sum_A Phi_o^A^T (H_AB o Phi_o^A Z_B)                                                [nocc, 300]

and a pair costs ~2 x 300^2 x nocc per direction instead (nocc ~ L6 / 5 for these molecules), plus two
per-atom GEMMs per vector (natm x nocc x nvir x 300).  FP32 tables and pair GEMMs as in production; the per-atom
accumulators R are FP64 (production accumulates its AO operator in FP64 too).
"""
from __future__ import annotations

import os

import torch


def mo_chart_dtype(chart):
    """Pair-GEMM precision of the MO-chart action: MLES_K_TDA_MO_DTYPE = "float32" (default: the chart's), "float64",
    or "auto" (FP64 on GPUs with full-rate FP64, compute capability 8.0 / 9.0 / 10.0, where the FP64 batched GEMMs run
    on the tensor cores)."""
    mode = os.environ.get("MLES_K_TDA_MO_DTYPE", "float32")
    if mode == "auto":
        device = chart.device
        capability = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
        return torch.float64 if capability in ((8, 0), (9, 0), (10, 0)) else chart.dtype
    if mode == "float32":
        return chart.dtype
    if mode == "float64":
        return torch.float64
    raise ValueError(f"MLES_K_TDA_MO_DTYPE={mode!r}")


class MOChartTDAExchange:
    """X [..., nocc, nvir] -> C_o^T K1(C_o X C_v^T) C_v for a (detached) LinearTHCContext."""

    def __init__(self, context, occupied, virtual, *, budget_bytes=None, dtype=None):
        topology = context.topology
        self.context, self.topology = context, topology
        chart = context.chart.detach()
        # pair-GEMM precision (MLES_K_TDA_MO_DTYPE, see mo_chart_dtype): the chart's (FP32) or FP64 tables, pair
        # couplings and GEMMs; the per-atom accumulators R are FP64 either way
        self.dtype, self.device = (mo_chart_dtype(chart) if dtype is None else dtype), chart.device
        if self.dtype != chart.dtype:
            chart = chart.to(self.dtype)
        self.itemsize = torch.empty((), dtype=self.dtype).element_size()
        self.points, self.natm = topology.points, topology.natm
        if budget_bytes is None:
            budget_bytes = int(float(os.environ.get("MLES_K_TDA_MO_BUDGET_GB", "1.5")) * 2**30)
        self.budget = budget_bytes
        with torch.no_grad():
            self.phi_o = self._table(chart, occupied.detach())
            self.phi_v = self._table(chart, virtual.detach())
        self.nocc, self.nvir = self.phi_o.shape[-1], self.phi_v.shape[-1]
        self.left, self.right = topology.left, topology.right
        self.off = (topology.left != topology.right)
        # every pair off-diagonal (the far-field pairs): the reverse direction needs no per-chunk host test
        self._all_off = bool(self.off.all()) if topology.npairs else False
        self._couplings = getattr(context, "_cache", None)
        # fused Triton pair kernel (scripts/qm9_k_thc_mo_triton.py): MLES_K_TDA_MO_FUSED=1 (default) on CUDA with FP32
        # tables and the context's cached pair couplings; 0 (or no Triton / no coupling cache) keeps the torch path
        self._pairs = None
        if (os.environ.get("MLES_K_TDA_MO_FUSED", "1") == "1" and self.device.type == "cuda"
                and self.dtype == torch.float32 and self._couplings is not None
                and self._couplings.dtype == torch.float32):
            from scripts import qm9_k_thc_mo_triton as fused
            na, nb = fused.occupied_split(self.phi_o.shape[-1])
            # the kernel keeps [occupied, 32-64] accumulators on chip: up to 192 occupied (76-atom atorvastatin 148);
            # wider ones (valinomycin, 162 atoms) exceed the shared memory: torch path
            if fused.triton is not None and na + nb <= int(os.environ.get("MLES_K_TDA_MO_FUSED_MAX_OCC", "192")):
                self._pairs = fused.DirectedPairs(topology.left, topology.right)
                self._precision = fused.fused_precision(self.device)
                # the symmetric (CPHF) form on the torch path where the fused kernel is not faster (see there)
                self._torch_symmetric = fused.symmetric_on_torch(self.device, na, nb, self._precision)

    def _table(self, chart, coefficients):
        """[natm, 300, m] = chart[A] @ C[loc6[A]] (pad rows of loc6 = nao -> zero row)."""
        c = coefficients.to(self.dtype)
        padded = torch.cat((c, c.new_zeros(1, c.shape[1])))
        out = torch.empty(self.natm, self.points, c.shape[1], dtype=self.dtype, device=self.device)
        per_atom = self.itemsize * self.topology.L6 * c.shape[1]
        step = max(1, min(self.natm, self.budget // max(1, per_atom)))
        for a0 in range(0, self.natm, step):
            a1 = min(a0 + step, self.natm)
            out[a0:a1] = chart[a0:a1] @ padded[self.topology.loc6[a0:a1]]
        return out

    def _coupling(self, p0, p1):
        if self._couplings is not None:
            return self._couplings[p0:p1].to(self.dtype)
        ctx = self.context
        return ctx.coupling(p0, p1, ctx.coords, ctx.raw, ctx.dual, ctx.taper).to(self.dtype)

    @torch.no_grad()
    def diagonal(self):
        """Exact diagonal of this action, D_ia = -sum_{ordered (A,B)} sum_pq Phi_o^A[p,i]^2 H_AB[p,q] Phi_v^B[q,a]^2
        [nocc, nvir] (FP64), via W_A = sum_B H_AB (Phi_v^B)^2: about two applications of the action.  FP32 pair
        GEMMs (a Davidson preconditioner); agrees with unit-vector actions to 1e-5 relative (valinomycin)."""
        po2, pv2 = self.phi_o.float().square(), self.phi_v.float().square()   # [natm, 300, nocc], [natm, 300, nvir]
        w = torch.zeros_like(pv2)
        per_pair = 4 * 2 * self.points * (self.points + 2 * self.nvir)
        size = max(1, min(int(self.budget // per_pair), 1024))
        # MLES_TDA_K_DIAGONAL_RANGE_ANG_MO (a range in A; 0 = every pair, the exact diagonal; default "auto": 6 A under
        # the data-centre small-system rule (qm9_b97_tiled.small_system: H200 c12 / w16 / c24 S1 frames 0.3-1.7 % faster,
        # roots and forces within the run-to-run scatter), 0 otherwise; TM pins 0): the
        # preconditioner from the THC pairs within this range only, as the AO form's (MLES_TDA_K_DIAGONAL_RANGE_ANG);
        # the converged roots do not depend on it (the Davidson start space and preconditioner do)
        value = (os.environ.get("MLES_TDA_K_DIAGONAL_RANGE_ANG_MO", "auto") or "0").strip().lower()
        if value == "auto":
            from scripts.qm9_b97_tiled import small_system
            limit = 6.0 if small_system() else 0.0
        else:
            limit = float(value)
        top = self.topology
        if limit > 0 and self._couplings is not None and getattr(top, "_positions", None) is not None:
            pos = top._positions
            r = (pos.index_select(0, self.left) - pos.index_select(0, self.right)).norm(dim=-1)
            keep = torch.nonzero(r < limit / 0.529177210903).flatten()
            for s0 in range(0, int(keep.numel()), size):
                idx = keep[s0:s0 + size]
                left, right = self.left.index_select(0, idx), self.right.index_select(0, idx)
                h = self._couplings.index_select(0, idx).float()
                w.index_add_(0, left, h @ pv2.index_select(0, right))
                off = self.off.index_select(0, idx)
                w.index_add_(0, right, (h.mT @ pv2.index_select(0, left)) * off[:, None, None].to(h.dtype))
            return -torch.einsum("npi,npa->ia", po2.double(), w.double())
        for p0 in range(0, self.topology.npairs, size):
            p1 = min(p0 + size, self.topology.npairs)
            left, right = self.left[p0:p1], self.right[p0:p1]
            h = self._coupling(p0, p1).float()                                # [np, 300_A, 300_B]
            w.index_add_(0, left, h @ pv2.index_select(0, right))
            off = self.off[p0:p1]
            if bool(off.any()):
                idx = torch.nonzero(off).flatten()
                w.index_add_(0, right.index_select(0, idx),
                             h.index_select(0, idx).mT @ pv2.index_select(0, left.index_select(0, idx)))
        return -torch.einsum("npi,npa->ia", po2.double(), w.double())

    @torch.no_grad()
    def __call__(self, amplitude, symmetric=False):
        """``symmetric``: C_o^T K1(T + T^T) C_v, T = C_o X C_v^T (the exchange part of the singlet orbital Hessian
        A + B: C_o^T dE/dD[T + T^T] C_v of the symmetric operator); the B part shares the A part's tables, Z blocks,
        accumulators and last pair GEMM (~1.5x the TDA action instead of an AO operator build)."""
        shape = amplitude.shape
        x = amplitude.reshape(-1, *shape[-2:]).to(self.dtype)
        # vector blocks: Z (table precision) and R (FP64) take 12 (16) bytes per (atom, occupied, point) and vector
        # (the fused symmetric form also a transposed Z)
        per_vector = (8 + (2 if self._pairs is not None else 1) * self.itemsize) * self.natm * self.nocc * self.points
        step = max(1, int(2 * self.budget // per_vector))
        out = torch.cat([self._block(x[s:s + step], symmetric) for s in range(0, x.shape[0], step)])
        return out.reshape(*shape[:-2], self.nocc, self.nvir)

    def symmetric(self, amplitude):
        return self(amplitude, symmetric=True)

    def _block(self, x, symmetric=False):
        nb, p = x.shape[0], self.points
        # Z_B = X Phi_v^B^T for every atom: [nb, natm, nocc, 300]
        z = torch.einsum("bia,npa->bnip", x, self.phi_v)
        if self._pairs is not None and not (symmetric and self._torch_symmetric):
            from scripts.qm9_k_thc_mo_triton import fused_pair_accumulate
            try:
                r = fused_pair_accumulate(self.phi_o, z, self._couplings, self._pairs, symmetric=symmetric,
                                          precision=self._precision)
                return -torch.einsum("bnip,npa->bia", r.to(self.dtype), self.phi_v)
            except Exception as error:          # noqa: BLE001  (e.g. Triton OutOfResources on another GPU)
                if "OutOfResources" not in type(error).__name__ and "out of resource" not in str(error):
                    raise
                self._pairs = None              # torch path from now on
        r = torch.zeros(nb, self.natm, self.nocc, p, dtype=torch.float64, device=self.device)
        per_pair = self.itemsize * (nb * (2 * self.nocc * p + 3 * p * p) * 2 + 2 * p * p)
        size = max(1, min(int(self.budget // per_pair), 4096))
        for p0 in range(0, self.topology.npairs, size):
            p1 = min(p0 + size, self.topology.npairs)
            left, right = self.left[p0:p1], self.right[p0:p1]
            h = self._coupling(p0, p1)                                       # [np, 300_A, 300_B]
            phi_l = self.phi_o.index_select(0, left)                         # [np, 300, nocc]
            # (A, B) = (left, right): R_B += Phi_o^A^T (H_AB o Phi_o^A Z_B)
            g = phi_l[None] @ z.index_select(1, right)                       # [nb, np, 300_A, 300_B]
            if symmetric:   # B part: C_A T^T C_B^T = Phi_v^A X^T Phi_o^B^T = Z_A^T Phi_o^B^T
                g += z.index_select(1, left).mT @ self.phi_o.index_select(0, right).mT[None]
            q = phi_l.mT[None] @ g.mul_(h[None])                             # [nb, np, nocc, 300_B]
            r.index_add_(1, right, q.to(torch.float64))
            off = self.off[p0:p1]
            if self._all_off or bool(off.any()):
                if self._all_off:
                    l2, r2, h2 = left, right, h
                else:
                    idx = torch.nonzero(off).flatten()
                    l2, r2, h2 = left.index_select(0, idx), right.index_select(0, idx), h.index_select(0, idx)
                phi_r = self.phi_o.index_select(0, r2)                       # [m, 300, nocc]
                # (A, B) = (right, left): R_left += Phi_o^r^T (H_AB^T o Phi_o^r Z_left)
                g = phi_r[None] @ z.index_select(1, l2)                      # [nb, m, 300_r, 300_l]
                if symmetric:
                    g += z.index_select(1, r2).mT @ self.phi_o.index_select(0, l2).mT[None]
                q = phi_r.mT[None] @ g.mul_(h2.mT[None])                     # [nb, m, nocc, 300_l]
                r.index_add_(1, l2, q.to(torch.float64))
        return -torch.einsum("bnip,npa->bia", r.to(self.dtype), self.phi_v)


class SummedExchange:
    """The near-pair exchange action plus the THC far field's (scripts/qm9_k_thc_farfield.py) in the MO chart: the
    actions add; the Davidson preconditioner diagonal is the near one (far pairs are > 7 A apart: their diagonal
    terms are ~1e-5 of it).  CUDA-graph safe when the near action is (the far pairs run the host-sync-free torch path
    of MOChartTDAExchange: every far pair is off-diagonal)."""

    def __init__(self, near, far):
        self.near, self.far = near, far
        self.context = getattr(near, "context", None)
        self._pairs = getattr(near, "_pairs", None)
        self._torch_symmetric = getattr(near, "_torch_symmetric", False)
        self.nocc, self.nvir = near.nocc, near.nvir

    def __call__(self, amplitude, symmetric=False):
        near = self.near(amplitude, symmetric)
        return near + self.far(amplitude, symmetric).to(near.dtype)

    def symmetric(self, amplitude):
        return self(amplitude, symmetric=True)

    def diagonal(self):
        return self.near.diagonal()


def with_far_field(exchange, context, occupied, virtual):
    """``exchange`` (the MO-chart action of the near pairs) plus the far field's MO-chart action when ``context`` carries
    one; the AO form needs nothing (it applies the context's operators, which include the far pairs)."""
    far = getattr(context, "far", None)
    if far is None or not isinstance(exchange, MOChartTDAExchange):
        return exchange
    far_mo = MOChartTDAExchange(far.view(), occupied, virtual, dtype=exchange.dtype)
    return SummedExchange(exchange, far_mo)


# ------------------------------------------------------------------------------------------------------------------
# Size-aware choice between the MO-chart form and the AO (half-transformed) form of the action
# ------------------------------------------------------------------------------------------------------------------
def _fused_width_ok(nocc):
    from scripts import qm9_k_thc_mo_triton as fused
    if fused.triton is None:
        return False
    na, nb = fused.occupied_split(int(nocc))
    return na + nb <= int(os.environ.get("MLES_K_TDA_MO_FUSED_MAX_OCC", "192"))


def action_flops(context, nocc, nvir, *, symmetric=False):
    """(MO-chart flops, AO-form flops) per vector of the TDA (one-sided) or CPHF (symmetric) THC exchange action.

    MO chart: per THC pair and direction 2 (TDA) or 3 (CPHF) [300, nocc, 300] GEMMs, plus the per-atom tables
    Z_B = X Phi_v^B^T and R_B Phi_v^B (4 natm 300 nocc nvir): O(N^2) pair work (nocc grows with N) and O(N^3) tables.
    AO form: per pair and direction 4 x 300^2 x L6 (the THC chart support, constant in N), one direction for the
    symmetric operator, two for the one-sided map, plus the dense transforms T = C_o X C_v^T and C_o^T K C_v (the
    O(N^3) GEMMs of the MO-basis TDA, ~2 nao^2 (nocc + nvir) + 4 nao nocc nvir)."""
    top = context.topology
    p, pairs, natm, l6, nao = top.points, top.npairs, top.natm, top.L6, top.nao
    mo = (12 if symmetric else 8) * p * p * nocc * pairs + 4 * natm * p * nocc * nvir
    # MLES_K_FORM_RAGGED (default 0): price the AO form at the pairs' mean right-atom width,
    # the work of the ragged fused kernels (MLES_K_AO_RAGGED), instead of the padded L6
    if os.environ.get("MLES_K_FORM_RAGGED", "0") == "1" and os.environ.get("MLES_K_AO_RAGGED", "1") != "0":
        try:
            import numpy as np
            width = getattr(top, "thc_width", None)
            if width is None:
                width = (top.loc6 < top.nao).sum(1).cpu().numpy()
            l6 = float(np.mean(np.asarray(width)[np.asarray(top._right_np)]))
        except Exception:                   # (no topology arrays: the padded width)
            pass
    ao_pairs = (4 if symmetric else 8) * p * p * l6 * pairs
    ao_dense = 2 * nao * nao * (nocc + nvir) + 4 * nao * nocc * nvir
    return float(mo), float(ao_pairs), float(ao_dense)


def action_form(context, nocc, nvir, *, symmetric=False):
    """'mo' or 'ao' for the THC exchange action of a linear context on nocc x nvir amplitudes.

    MLES_K_TDA_FORM (TDA) / MLES_CPHF_K_FORM (CPHF) = "auto" (default), "mo", "ao"; the older switches MLES_K_TDA_MO=0
    / MLES_CPHF_K_MO=0 select the AO form.  "auto" compares the flop counts of action_flops weighted by measured
    throughputs (RTX 5090, FP32: AO form and the torch MO-chart path ~15 TFLOPS, the fused Triton MO-chart kernel
    (<= 192 occupied, TDA form) ~2x that; dense transforms ~1.5x; MLES_K_FORM_RATES = "mo_torch,mo_fused,ao,dense"
    relative rates override): the MO chart up to ~150-200 atoms in 1D and in compact 3D, the AO form beyond (its
    pair work is linear in N, the MO chart's grows as N^2 with the tables as N^3)."""
    legacy = os.environ.get("MLES_CPHF_K_MO" if symmetric else "MLES_K_TDA_MO", "1")
    if legacy == "0":
        return "ao"
    mode = os.environ.get("MLES_CPHF_K_FORM" if symmetric else "MLES_K_TDA_FORM", "auto")
    if mode in ("mo", "ao"):
        return mode
    if mode != "auto":
        raise ValueError(f"THC action form {mode!r}")
    limit = os.environ.get("MLES_CPHF_K_MO_NOCC", "auto").strip().lower()
    if limit == "auto":
        from scripts.qm9_k_thc_mo_triton import _datacentre
        limit = None if _datacentre(context.chart.device) else 256
    elif limit in ("", "0", "none"):
        limit = None
    if symmetric and limit is not None and int(nocc) > int(limit):
        # MLES_CPHF_K_MO_NOCC ("auto", default: 256 on consumer GPUs, no limit on data-centre ones):
        # the AO form for the symmetric (CPHF) action above that many occupied orbitals, where the flop model prices
        # the MO chart lower.  K part of one CPHF action at W64 (nocc 320): RTX 5090 MO 402.8 ms vs AO 334.5 ms, H200
        # MO 276.1 vs AO 295.1; RTX 5090 paclitaxel (nocc 226) MO 101.7 vs AO 141.0, W32 (160) MO 60.1 vs AO 76.1
        return "ao"
    rates = [float(v) for v in os.environ.get("MLES_K_FORM_RATES", "0.85,2.0,1.0,1.5").split(",")]
    mo, ao_pairs, ao_dense = action_flops(context, nocc, nvir, symmetric=symmetric)
    fused = (context.chart.device.type == "cuda" and context.chart.dtype == torch.float32
             and getattr(context, "_cache", None) is not None and _fused_width_ok(nocc))
    if symmetric and fused:
        # MLES_CPHF_K_FUSED_FORM (default 1): the symmetric (CPHF) action at the fused kernel's rate
        # where the fused kernel serves it (not the torch path of symmetric_on_torch); 0 = the torch MO-chart rate, as
        # before (the AO form from ~70 atoms, e.g. the c24 z-vector)
        from scripts import qm9_k_thc_mo_triton as kernel
        na, nb = kernel.occupied_split(int(nocc))
        fused = (os.environ.get("MLES_CPHF_K_FUSED_FORM", "1") == "1"
                 and not kernel.symmetric_on_torch(context.chart.device, na, nb,
                                                   kernel.fused_precision(context.chart.device)))
    t_mo = mo / (rates[1] if fused else rates[0])
    t_ao = ao_pairs / rates[2] + ao_dense / rates[3]
    # the MO-chart tables and per-vector accumulators must fit as well (FP32 tables, FP64 R per vector)
    top = context.topology
    table_bytes = 4 * top.natm * top.points * (nocc + nvir) + 12 * top.natm * top.points * nocc
    free = torch.cuda.mem_get_info(context.chart.device)[0] if context.chart.is_cuda else float("inf")
    if table_bytes > 0.5 * free:
        return "ao"
    return "mo" if t_mo <= t_ao else "ao"


@torch.no_grad()
def chunked_diagonal(context, occupied, virtual, *, budget_bytes=None, dtype=torch.float32, range_bohr=None):
    """MOChartTDAExchange.diagonal without the full virtual tables: D_ia = -sum_{ordered (A,B)} sum_pq Phi_o^A[p,i]^2
    H_AB[p,q] Phi_v^B[q,a]^2, the virtual columns in chunks (memory O(natm 300 (nocc + chunk))).  The same values to
    FP32 summation order (the Davidson preconditioner of the AO-form action).  ``range_bohr``: only the THC pairs
    closer than this (a cheaper approximate preconditioner: the full sum costs ~nvir / (2 L6) actions, 6-16 at
    1000-1500 atoms; the converged roots do not depend on it)."""
    if budget_bytes is None:
        budget_bytes = int(float(os.environ.get("MLES_K_TDA_MO_BUDGET_GB", "1.5")) * 2**30)
    top = context.topology
    if range_bohr is not None:
        pos = top._positions
        r = (pos.index_select(0, top.left) - pos.index_select(0, top.right)).norm(dim=-1)
        index = torch.nonzero(r < float(range_bohr)).flatten()
        if index.numel() < top.npairs:
            context = context.pair_subset(index)
            top = context.topology
    chart = context.chart.detach().to(dtype)
    natm, p, l6 = top.natm, top.points, top.L6
    device = chart.device
    cache = getattr(context, "_cache", None)

    def table(coefficients):
        c = coefficients.to(dtype)
        padded = torch.cat((c, c.new_zeros(1, c.shape[1])))
        out = torch.empty(natm, p, c.shape[1], dtype=dtype, device=device)
        step = max(1, min(natm, budget_bytes // max(1, 4 * l6 * c.shape[1])))
        for a0 in range(0, natm, step):
            a1 = min(a0 + step, natm)
            out[a0:a1] = chart[a0:a1] @ padded[top.loc6[a0:a1]]
        return out

    def coupling(p0, p1):
        if cache is not None:
            return cache[p0:p1].to(dtype)
        return context.coupling(p0, p1, context.coords, context.raw, context.dual, context.taper).detach().to(dtype)
    po2 = table(occupied.detach()).square()                              # [natm, 300, nocc]
    nocc, nvir = occupied.shape[1], virtual.shape[1]
    out = torch.empty(nocc, nvir, dtype=torch.float64, device=device)
    chunk = max(64, min(nvir, int(budget_bytes // max(1, 3 * 4 * natm * p))))
    left, right = top.left, top.right
    off = left != right
    for v0 in range(0, nvir, chunk):
        v1 = min(nvir, v0 + chunk)
        pv2 = table(virtual[:, v0:v1].detach()).square()                 # [natm, 300, m]
        w = torch.zeros_like(pv2)
        m = v1 - v0
        per_pair = 4 * 2 * p * (p + 2 * m)
        size = max(1, min(int(budget_bytes // per_pair), 1024))
        for p0 in range(0, top.npairs, size):
            p1 = min(p0 + size, top.npairs)
            lp, rp = left[p0:p1], right[p0:p1]
            h = coupling(p0, p1)
            w.index_add_(0, lp, h @ pv2.index_select(0, rp))
            o = off[p0:p1]
            if bool(o.any()):
                idx = torch.nonzero(o).flatten()
                w.index_add_(0, rp.index_select(0, idx), h.index_select(0, idx).mT @ pv2.index_select(0, lp.index_select(0, idx)))
        out[:, v0:v1] = -torch.einsum("npi,npa->ia", po2.double(), w.double())
        del pv2, w
    return out


class AOTDAExchange:
    """X [..., nocc, nvir] -> C_o^T K1(C_o X C_v^T) C_v through the AO half-transformed THC contraction
    (LinearTHCContext.oriented_operator), with ``symmetric`` (C_o^T K1(T + T^T) C_v, the CPHF exchange part) and the
    exact ``diagonal`` of the one-sided action (chunked_diagonal: the same Davidson preconditioner as the MO chart).
    Vectors run in blocks whose FP32 transition densities and FP64 operator accumulators stay within
    MLES_K_TDA_AO_BLOCK_GB (default 2)."""

    def __init__(self, context, occupied, virtual):
        self.context = context
        self.dtype = context.chart.dtype
        # the dense transforms T = C_o X C_v^T and C_o^T K C_v: MLES_K_AO_TRANSFORM = "auto" (default: FP64 on GPUs
        # with full-rate FP64, compute capability 8.0 / 9.0 / 10.0, where they cost ~30% of the pair work at 1000
        # atoms; FP32 elsewhere, ~1e-5 relative in the action as the original AO path), "float64", "float32"
        mode = os.environ.get("MLES_K_AO_TRANSFORM", "auto")
        if mode == "auto":
            device = context.chart.device
            full_fp64 = device.type == "cuda" and torch.cuda.get_device_capability(device) in ((8, 0), (9, 0), (10, 0))
            mode = "float64" if full_fp64 else "float32"
        self.transform = getattr(torch, mode)
        self.occupied, self.virtual = occupied.detach().to(self.transform), virtual.detach().to(self.transform)
        self.nocc, self.nvir = self.occupied.shape[1], self.virtual.shape[1]
        nao = self.occupied.shape[0]
        item = torch.empty((), dtype=self.transform).element_size()
        per_vector = (8 + 2 * item) * nao * nao + 8 * nao * nao
        self.block = max(1, int(float(os.environ.get("MLES_K_TDA_AO_BLOCK_GB", "2")) * 2**30 // per_vector))

    @torch.no_grad()
    def __call__(self, amplitude, symmetric=False):
        shape = amplitude.shape
        x = amplitude.reshape(-1, *shape[-2:]).to(self.transform)
        co, cv = self.occupied, self.virtual
        outs = []
        for s in range(0, x.shape[0], self.block):
            t = co[None] @ (x[s:s + self.block] @ cv.mT[None])            # [b, nao, nao] (nocc-wide intermediate)
            if symmetric:
                t = t + t.mT
                # cphf_action's AO operator: C_o^T op(T + T^T) C_v, op = _single_operator_energy (symmetrised inside)
                from scripts.qm9_k_thc_linear import operator_only
                k = operator_only(self.context, t.to(self.dtype))
            else:
                k = self.context.oriented_operator(t.to(self.dtype))
            outs.append(co.mT[None] @ k.to(self.transform) @ cv[None])
            del t, k
        return torch.cat(outs).reshape(*shape[:-2], self.nocc, self.nvir)

    def symmetric(self, amplitude):
        return self(amplitude, symmetric=True)

    def diagonal(self):
        """chunked_diagonal; MLES_TDA_K_DIAGONAL_RANGE_ANG (default 6): the preconditioner from the THC pairs within this
        range (0: all pairs, the MO chart's exact diagonal).  Only the AO form (large systems) uses it."""
        value = float(os.environ.get("MLES_TDA_K_DIAGONAL_RANGE_ANG", "6"))
        return chunked_diagonal(self.context, self.occupied, self.virtual,
                                range_bohr=value / 0.529177210903 if value > 0 else None)
