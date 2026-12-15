"""Memory-bounded B97 and THC-K energies for component training (transition-metal model).

The dense training step keeps every point x AO and pair x 300 x 300 intermediate of the B97 and THC exchange energies
alive twice: once for the operator / force (first derivatives, built with create_graph) and once more for the
parameter gradient of the force and operator losses (second derivatives).  On def2-TZVP complexes that is ~13 GiB
(B97) and ~22 GiB (K) at 30 atoms and grows ~N^2.3.

Here the heavy, separable parts are evaluated through :func:`recompute`, a twice-differentiable recomputation
wrapper: its forward keeps no graph, its first derivative re-runs the wrapped function once (no graph kept), and its
second derivative (the Hessian-vector product the loss needs) re-runs it with a local double-backward graph that is
freed after use.  The decomposition is

  B97 : E = R_geometry + sum_point_chunks sum_g w_g e(rho_g, grad rho_g)    (AO collocation inside the chunks)
  K   : chart = cat_point_chunks AO(R, x_p) / |AO|             (AO collocation inside the chunks)
        dual  = Richardson map of the chart with every Gram action recomputed (64 iterations, O(P) kept each)
        E     = sum_pair_chunks -w_AB sum_pq (C_A dP C_B^T)_pq^2 H_AB,pq    (H_AB from the analytic cell kernel)

with exactly the dense code's functions and arithmetic inside each piece (ColdComponentBoundary.b97 / .k with T = I),
so energies, operators, forces, losses and parameter gradients agree with the dense path up to the order of floating
point reductions.  Peak memory is then the small geometry / parameter
graph plus one chunk.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import torch
from torch.func import functional_call
from torch.nn.utils.stateless import _reparametrize_module

__all__ = ["bounded_b97", "bounded_features", "bounded_k", "bounded_k_transition", "local_b97", "recompute"]

B97_POINT_CHUNK = int(os.environ.get("TM_B97_POINT_CHUNK", "16384"))
K_POINT_CHUNK = int(os.environ.get("TM_K_POINT_CHUNK", "8192"))
K_PAIR_CHUNK = int(os.environ.get("TM_K_PAIR_CHUNK", "48"))
# Faster K (same function): the dual's squared Gram formed once while points^2 fits (above: implicit actions), and the
# pair contraction with the AO-density rows c_A Delta formed once per atom instead of once per pair.
K_FAST = os.environ.get("TM_K_FAST", "1") == "1"
K_GRAM_POINTS = int(os.environ.get("TM_K_GRAM_POINTS", "15000"))
K_FAST_PAIR_CHUNK = int(os.environ.get("TM_K_FAST_PAIR_CHUNK", "256"))
# transition action (bounded_k_transition): pairs per recomputed chunk (each holds roots x pairs x points x nvir)
KT_PAIR_CHUNK = int(os.environ.get("TM_KT_PAIR_CHUNK", "32"))
_DEBUG = os.environ.get("TM_BOUNDED_DEBUG") == "1"
KEEP_GRAPH = os.environ.get("TM_KEEP_GRAPH", "0") == "1"   # recompute() keeps the forward graph (memory for time)


def _mark(label):
    if _DEBUG and torch.cuda.is_available():
        torch.cuda.synchronize()
        print(f"[tm_bounded] {label}: allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


# --------------------------------------------------------------------------- twice-differentiable recomputation


def _as_tuple(value):
    return value if isinstance(value, tuple) else (value,)


def _grad_inputs(tensors):
    return [t.detach().requires_grad_(True) if t.is_floating_point() else t.detach() for t in tensors]


class _Recompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fn, n_inputs, *inputs):
        ctx.fn = fn
        ctx.save_for_backward(*inputs)
        with torch.no_grad():
            out = _as_tuple(fn(*inputs))
        ctx.n_out = len(out)
        return out

    @staticmethod
    def backward(ctx, *grad_out):
        inputs = ctx.saved_tensors
        grads = _RecomputeVJP.apply(ctx.fn, len(inputs), *inputs, *grad_out)
        grads = _as_tuple(grads)
        return (None, None, *(g if need else None for g, need in zip(grads, ctx.needs_input_grad[2:])))


class _RecomputeVJP(torch.autograd.Function):
    """sum_k <dout_k/dx, g_k> by recomputation; its own backward is the matching Hessian-vector product."""

    @staticmethod
    def forward(ctx, fn, n_inputs, *args):
        inputs, grad_out = args[:n_inputs], args[n_inputs:]
        ctx.fn, ctx.n_inputs = fn, n_inputs
        ctx.save_for_backward(*inputs, *grad_out)
        with torch.enable_grad():
            x = _grad_inputs(inputs)
            out = _as_tuple(fn(*x))
            live = [i for i, t in enumerate(x) if t.requires_grad]
            used = [(o, g) for o, g in zip(out, grad_out) if o.requires_grad]
            grads = torch.autograd.grad([o for o, _ in used], [x[i] for i in live], [g for _, g in used],
                                        allow_unused=True) if used else [None] * len(live)
        result = [torch.zeros_like(t) if t.is_floating_point() else torch.zeros((), device=t.device)
                  for t in inputs]
        for i, g in zip(live, grads):
            if g is not None:
                result[i] = g
        return tuple(result)

    @staticmethod
    def backward(ctx, *grad_grads):
        saved = ctx.saved_tensors
        inputs, grad_out = saved[:ctx.n_inputs], saved[ctx.n_inputs:]
        with torch.enable_grad():
            x = _grad_inputs(inputs)
            g = [t.detach().requires_grad_(True) for t in grad_out]
            out = _as_tuple(ctx.fn(*x))
            live = [i for i, t in enumerate(x) if t.requires_grad]
            used = [(o, gi) for o, gi in zip(out, g) if o.requires_grad]
            first = torch.autograd.grad([o for o, _ in used], [x[i] for i in live], [gi for _, gi in used],
                                        create_graph=True, allow_unused=True)
            pairing = None
            for i, d in zip(live, first):
                if d is not None and grad_grads[i] is not None:
                    term = (d * grad_grads[i]).sum()
                    pairing = term if pairing is None else pairing + term
            if pairing is None:
                second = [None] * (len(live) + len(g))
            else:
                second = torch.autograd.grad(pairing, [x[i] for i in live] + g, allow_unused=True)
        result = [None] * (len(inputs) + len(grad_out))
        for i, s in zip(live, second[:len(live)]):
            result[i] = s
        for j, s in enumerate(second[len(live):]):
            result[len(inputs) + j] = s
        return (None, None, *result)


def recompute(fn, *inputs):
    """``fn(*inputs)`` (a tensor or tuple of tensors) with exact first and second derivatives and no stored graph.

    Non-tensor dependencies (indices, configuration) must be captured by ``fn``; every tensor it reads that may
    carry a gradient must be passed in ``inputs``.  Third derivatives are not supported (none are needed here).

    TM_KEEP_GRAPH=1 (large-memory GPUs): plain ``fn(*inputs)`` under autograd instead, so the forward graph of every
    chunk is kept for the first and second backward rather than rebuilt (same values and derivatives, more memory)."""
    out = _as_tuple(fn(*inputs)) if KEEP_GRAPH else _Recompute.apply(fn, len(inputs), *inputs)
    return out if len(out) > 1 else out[0]


# --------------------------------------------------------------------------- shared trunk


def bounded_features(model, row, positions):
    """(trunk node features, None) as ColdComponentBoundary.features, with the EquiformerV3 trunk recomputed: its
    O(edges x irreps) activations are rebuilt for each derivative instead of being held through the force-loss
    backward.  The trunk parameters are explicit inputs, so they receive their gradients.  No attention-edge scalars
    are returned (only an ML-J readout reads them; the TM model has none)."""
    _, z, _ = model.topology(row)
    trunk = model.trunk
    names = [n for n, _ in trunk.named_parameters()]
    tensors = [q for _, q in trunk.named_parameters()]

    def run(x, *params):
        with _reparametrize_module(trunk, dict(zip(names, params))):
            return tuple(trunk.hub_features_batch(x.float()[None], z))

    return list(_as_tuple(recompute(run, positions, *tensors))), None


# --------------------------------------------------------------------------- B97


_BECKE_ROWS = {}


def _becke_rows(natm, device):
    """[natm, natm - 1] rows of the pair-factor stack (model.grids.becke: tril pairs i > j; rows k for atom i,
    npairs + k for atom j) that belong to each atom: the gather index of the dense cell-function product."""
    key = (int(natm), str(device))
    if key not in _BECKE_ROWS:
        atom_i, atom_j = torch.tril_indices(natm, natm, offset=-1)
        npairs = atom_i.numel()
        owner = torch.cat((atom_i, atom_j))
        rows = torch.argsort(owner, stable=True).reshape(natm, natm - 1)     # each atom owns natm - 1 factors
        if not bool((owner[rows] == torch.arange(natm)[:, None]).all()):
            raise AssertionError("Becke factor rows")
        _BECKE_ROWS[key] = rows.to(device)
        del npairs
    return _BECKE_ROWS[key]


def _becke_dense_product(grid_coords, atom_coords, parent, a_matrix, eps: float = 1e-300):
    """model.grids.becke.becke_partition_weights (its unchunked branch, same arithmetic) with the per-atom
    product of the pair cell functions taken as one prod over a gathered [natm, natm - 1, P] stack.  The library's
    differentiable branch loops over atoms with boolean masks (one host synchronization each, thousands per training
    pass); prod over a dimension has the same double backward, including zero factors."""
    import os as _os
    natm = atom_coords.shape[0]
    work = getattr(torch, _os.environ.get("TM_BECKE_DTYPE", "float64"))
    out_dtype = grid_coords.dtype
    grid_coords, atom_coords, a_matrix = grid_coords.to(work), atom_coords.to(work), a_matrix.to(work)
    eps = eps if work == torch.float64 else max(float(eps), 1e-30)
    diff = grid_coords.unsqueeze(0) - atom_coords.unsqueeze(1)
    grid_dist = diff.norm(dim=-1)
    atom_i, atom_j = torch.tril_indices(natm, natm, offset=-1, device=atom_coords.device)
    pair_distance = (atom_coords[atom_i] - atom_coords[atom_j]).norm(dim=-1)
    mu = (grid_dist[atom_i] - grid_dist[atom_j]) / pair_distance.unsqueeze(-1)
    smooth = mu + a_matrix[atom_i, atom_j].unsqueeze(-1) * (1.0 - mu.square())
    for _ in range(int(_os.environ.get("MLES_BECKE_ITERATIONS", "3"))):
        smooth = 0.5 * smooth * (3.0 - smooth.square())
    factors = torch.cat((0.5 * (1.0 - smooth), 0.5 * (1.0 + smooth)), dim=0)          # [2 npairs, P]
    rows = _becke_rows(natm, factors.device)
    pbecke = factors.index_select(0, rows.reshape(-1)).reshape(natm, natm - 1, -1).prod(dim=1)
    total = pbecke.sum(dim=0).clamp_min(eps)
    par_p = pbecke.gather(0, parent.unsqueeze(0)).squeeze(0)
    return (par_p / total).to(out_dtype)


def _bounded_becke(grid_coords, atom_coords, parent, a_matrix, eps: float = 1e-300):
    """model.grids.becke.becke_partition_weights in recomputed point chunks: the same per-point algebra, but no
    O(points x atom pairs) activation survives into the second-order (force-loss) backward."""
    from model.grids import becke
    natm = atom_coords.shape[0]
    if natm == 1:
        return becke.becke_partition_weights(grid_coords, atom_coords, parent, a_matrix, eps=eps)
    if os.environ.get("TM_BECKE_DENSE_PRODUCT", "1") == "1":
        # one prod over the gathered pair factors (no per-atom masks / host syncs); larger chunks
        fn = _becke_dense_product
        chunk = max(1, int(os.environ.get("TM_BECKE_PAIR_POINTS", "4000000")) // (natm * (natm - 1) // 2))
    else:
        fn = becke.becke_partition_weights
        chunk = max(1, 600_000 // (natm * (natm - 1) // 2))      # below the library's own tiling threshold
    parts = []
    for start in range(0, grid_coords.shape[0], chunk):
        local_parent = parent[start:start + chunk]
        parts.append(recompute(
            lambda x, r, local_parent=local_parent: fn(x, r, local_parent, a_matrix, eps=eps),
            grid_coords[start:start + chunk], atom_coords))
    return torch.cat(parts)


def bounded_b97(model, row, positions, density, shared, *, create_graph=True, chunk=None):
    """ColdComponentBoundary.b97 (b97_mode 'full') with the point x AO work in recomputed chunks.

    Returns (energy, operator) like the dense path; the operator is dE/dP with create_graph (second order through
    the recomputation)."""
    from model.pbe_operator.adaptive_quadrature_v3 import PreparedGridBatch
    if model.b97_mode != "full":
        raise ValueError("the bounded B97 implements the full integrand only")
    if getattr(model.topology(row)[2][0].grid, "_reference_center_p_alpha", None) is not None:
        raise ValueError("the bounded B97 implements the uncentered (full) integrand only")
    chunk = int(chunk or B97_POINT_CHUNK)
    _, _, (b97, _) = model.topology(row)
    grid = b97.grid
    params = {"grid.controller." + n: p for n, p in model.master.named_parameters()}
    import model.pbe_operator.transport_quadrature as transport
    library_becke = transport.becke_partition_weights
    transport.becke_partition_weights = _bounded_becke
    try:
        with _reparametrize_module(b97, params):
            prepared = grid.prepare_density_batch(positions[None], detach_geometry=False, evaluate_ao=False,
                                                  precomputed_controller_features=shared[0])
    finally:
        transport.becke_partition_weights = library_becke
    grid.last_transport_grids, grid.last_transport_grid, grid.last_diagnostics = (), None, None
    coords = prepared.coordinates[0]
    weights = prepared.grid_weights[0]
    atomic = prepared.atomic_grid_weights.reshape(-1)
    sizes = prepared.atomic_grid_sizes

    def point_energy(x, w, aw, r, p):
        ao, aog = grid._eval_ao_batch(r[None], x[None])
        sub = PreparedGridBatch(ao=ao, ao_gradient=aog, coordinates=x[None], grid_weights=w[None],
                                 atomic_grid_weights=aw[None], atomic_grid_sizes=sizes, positions=r[None],
                                 point_counts=(int(x.shape[0]),))
        packed = grid.density_features_from_prepared_batch(p[None] * 0.5, p[None] * 0.5, sub)
        e = grid.functional.get_exc_density(packed)
        return (e.reshape(-1).to(dtype=w.dtype) * w.reshape(-1)).sum()

    energy = None
    for start in range(0, coords.shape[0], chunk):
        stop = min(start + chunk, coords.shape[0])
        part = recompute(point_energy, coords[start:stop], weights[start:stop], atomic[start:stop], positions,
                         density)
        energy = part if energy is None else energy + part
    if prepared.geometry_residual_energy is not None:
        energy = energy + prepared.geometry_residual_energy.to(energy).reshape(())
    operator, = torch.autograd.grad(energy, density, create_graph=create_graph, retain_graph=True)
    return energy, operator


# --------------------------------------------------------------------------- B97, tile-local AOs


def _tile_ao(pts, positions, batch, groups):
    """phi [B,T,n] and grad phi [B,3,T,n] of one batch of k-d tiles, on the batch's screened AOs only (the arithmetic
    of qm9_b97_tiled.eval_batch_ao without torch.compile, so it is differentiable to any order in the point
    coordinates and the AO centres)."""
    from scripts.qm9_b97_tiled import _monomials
    values, grads = [], []
    for slot, group in zip(batch.slots, groups):
        if slot.shape[1] == 0:
            continue
        valid = slot >= 0
        s = slot.clamp_min(0)
        d = pts[:, :, None, :] - positions[group.atom[s]][:, None, :, :]        # [B,T,S,3]
        r2 = d.square().sum(-1)
        exps = group.exps[s]                                                    # [B,S,K]
        coeffs = group.coeffs[s] * valid[..., None]                             # padding slots: zero AOs
        e = torch.exp(-r2[..., None] * exps[:, None])                           # [B,T,S,K]
        r0 = torch.einsum("btsk,bsk->bts", e, coeffs)
        r1 = torch.einsum("btsk,bsk->bts", e, -exps * coeffs)
        mono, dmono, _ = _monomials(group.powers, d, False)
        value = (r0[..., None] * mono) @ group.transform                        # [B,T,S,m]
        grad = (2.0 * r1[..., None, None] * d[..., :, None] * mono[..., None, :]
                + r0[..., None, None] * dmono) @ group.transform                # [B,T,S,3,m]
        B, T, S, m = value.shape
        values.append(value.reshape(B, T, S * m))
        grads.append(grad.permute(0, 3, 1, 2, 4).reshape(B, 3, T, S * m))
    return torch.cat(values, -1), torch.cat(grads, -1)


def local_b97(model, row, positions, density, shared, *, create_graph=True, ao_threshold=None, tile_points=128,
              batch_elements=1 << 23, ao_dtype=None, batch_tiles=None):
    """bounded_b97 with locality: the learned points are cut into k-d tiles (qm9_b97_tiled.build_plan, the runtime's
    execution plan), and each batch of tiles evaluates only the AOs whose bound reaches its tiles (ao_threshold,
    default the runtime's 1e-9) against the matching density sub-block, in a recomputed (twice-differentiable) chunk.
    Work per point drops from nao AOs and nao^2 density elements to the local ones.  ``ao_threshold=0`` keeps every
    AO everywhere and reproduces bounded_b97 to summation order.  ``ao_dtype`` (e.g. torch.float32) evaluates the AOs
    and the local density contraction in that precision; the integrand and the energy sum stay in FP64."""
    from scripts.qm9_b97_tiled import TiledOptions, _table_groups, build_plan, build_shell_table
    if model.b97_mode != "full":
        raise ValueError("the local B97 implements the full integrand only")
    _, _, (b97, _) = model.topology(row)
    grid = b97.grid
    if getattr(grid, "_reference_center_p_alpha", None) is not None:
        raise ValueError("the local B97 implements the uncentered (full) integrand only")
    params = {"grid.controller." + n: p for n, p in model.master.named_parameters()}
    import model.pbe_operator.transport_quadrature as transport
    library_becke = transport.becke_partition_weights
    transport.becke_partition_weights = _bounded_becke
    try:
        with _reparametrize_module(b97, params):
            prepared = grid.prepare_density_batch(positions[None], detach_geometry=False, evaluate_ao=False,
                                                  precomputed_controller_features=shared[0])
    finally:
        transport.becke_partition_weights = library_becke
    grid.last_transport_grids, grid.last_transport_grid, grid.last_diagnostics = (), None, None
    coords = prepared.coordinates[0]
    weights = prepared.grid_weights[0]
    threshold = TiledOptions().ao_threshold if ao_threshold is None else float(ao_threshold)
    table = build_shell_table(grid.template.basis, threshold, positions.device)
    batch_tiles = int(batch_tiles or os.environ.get("TM_B97_BATCH_TILES", "128"))   # tiles per recomputed batch
    plan = build_plan(coords.detach(), positions.detach(), table, tile_points=tile_points,
                      batch_elements=batch_elements, max_batch_tiles=batch_tiles)
    work = ao_dtype or coords.dtype
    groups = _table_groups(table, work)
    functional, floor = grid.functional, grid.controller.config.density_derivative_floor

    def batch_energy(x, w, r, p, batch):
        pts = x[batch.points].to(work)                                          # [B,T,3]
        phi, dphi = _tile_ao(pts, r.to(work), batch, groups)
        idx = batch.ao_index                                                     # [B,n]
        B, n = idx.shape
        # rows then columns: index_select / gather, whose backwards are scatter-adds (advanced indexing p[i, j]
        # back-propagates through a sort-based kernel that was half of the pass)
        rows = p.index_select(0, idx.reshape(-1)).reshape(B, n, p.shape[1])
        block = rows.gather(2, idx[:, None, :].expand(B, n, n))
        block = (0.5 * (block + block.mT)).to(work)                              # [B,n,n]
        xp = phi @ block                                                         # [B,T,n]
        rho = (xp * phi).sum(-1).to(torch.float64)                               # [B,T]
        grad = (2.0 * torch.einsum("bxtn,btn->bxt", dphi, xp)).to(torch.float64)  # [B,3,T]
        half_r = 0.5 * rho.reshape(-1)
        half_g = 0.5 * grad.permute(1, 0, 2).reshape(3, -1)
        e = functional.get_exc_density(dict(density=torch.stack((half_r, half_r)).clamp_min(floor),
                                            grad=torch.stack((half_g, half_g))))
        wt = w[batch.points] * batch.weight.to(w)                                # padding points weigh 0
        return (e.reshape(-1).to(wt.dtype) * wt.reshape(-1)).sum()

    energy = None
    for batch in plan.batches:
        part = recompute(lambda x, w, r, p, batch=batch: batch_energy(x, w, r, p, batch), coords, weights, positions,
                         density)
        energy = part if energy is None else energy + part
    if prepared.geometry_residual_energy is not None:
        energy = energy + prepared.geometry_residual_energy.to(energy).reshape(())
    operator, = torch.autograd.grad(energy, density, create_graph=create_graph, retain_graph=True)
    local_b97.last_plan_stats = plan.stats
    return energy, operator


# --------------------------------------------------------------------------- K (THC deformation exchange, T = I)


def _gram_action(chart, vector, ridge):
    """overlap_moment._implicit_gram_action + ridge (fixed_residual_overlap_moment_weights' action)."""
    ao_moment = chart.mT @ (vector[:, None] * chart)
    return torch.einsum("pi,ij,pj->p", chart, ao_moment, chart) + float(ridge) * vector


def _richardson(chart, overlap, initial, iterations, ridge):
    """fixed_residual_overlap_moment_weights with the identity preconditioner and damping 1 (the accepted K), with
    each Gram action recomputed: O(points) kept per iteration instead of O(points x AO)."""
    right = recompute(lambda c, s: torch.einsum("pi,ij,pj->p", c, s, c), chart, overlap)
    row_sum = recompute(lambda c: _gram_action(c, torch.ones(c.shape[0], dtype=c.dtype, device=c.device), ridge),
                        chart).clamp_min(torch.finfo(chart.dtype).tiny)
    weights = initial
    for _ in range(int(iterations)):
        action = recompute(lambda c, v: _gram_action(c, v, ridge), chart, weights)
        weights = weights + (right - action) / row_sum
    return weights


def _richardson_explicit(chart, overlap, initial, iterations, ridge):
    """_richardson with the squared Gram M = (C C^T) o (C C^T) formed once: each iteration is one mat-vec, O(points^2),
    instead of two O(points x AO^2) products (about 8x fewer operations at tmQM sizes; points^2 memory)."""
    m = (chart @ chart.mT).square()
    right = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
    row_sum = (m.sum(-1) + float(ridge)).clamp_min(torch.finfo(chart.dtype).tiny)
    weights = initial
    for _ in range(int(iterations)):
        weights = weights + (right - (m @ weights + float(ridge) * weights)) / row_sum
    return weights


def _pair_energy_operator(chart, coords, raw, dual, delta, taper, left, right, width_scale):
    """Energy and Fock contribution of a chunk of atom pairs (AtomLocalDualTHCContext._single_operator_energy with
    the dense identity-dualizer blocks of ColdComponentBoundary.k_context)."""
    from scripts.qm9_cs_thc_kernel import _analytic_blocks
    pairs = torch.stack((left, right))
    base = _analytic_blocks(coords, raw, pairs, width_scale)
    blocks = dual[left][:, :, None] * base * dual[right][:, None, :] * taper[:, None, None]
    c_left = chart.index_select(0, left)
    c_right = chart.index_select(0, right)
    left_density = torch.einsum("bpi,ij->bpj", c_left, delta)
    gamma = torch.einsum("bpi,bqi->bpq", left_density, c_right)
    action = gamma * blocks
    diagonal = left == right
    energy_weight = (1.0 - 0.5 * diagonal.to(gamma.dtype)).to(torch.float64)
    block_energy = torch.sum((gamma * action).to(torch.float64), dim=(-2, -1))
    energy = -torch.sum(block_energy * energy_weight)
    right_action = torch.einsum("bpq,bqj->bpj", action, c_right)
    cross = torch.einsum("bpi,bpj->ij", c_left, right_action)
    off = right_action * (~diagonal).to(action)[:, None, None]
    off_cross = torch.einsum("bpi,bpj->ij", c_left, off)
    return energy, -cross - off_cross.mT


def _pair_energy_rows(chart, density_rows, coords, raw, dual, taper, left, right, width_scale):
    """_pair_energy_operator with the AO-density rows c_A Delta of every atom precomputed (``density_rows``) and the
    operator returned as per-atom rows Q_A = sum_B W_AB c_B (W_AB = action_AB, W_BA = action_AB^T): the operator is
    -sum_A c_A^T Q_A.  Only O(points^2 x AO) work per pair (the O(points x AO^2) products are per atom)."""
    from scripts.qm9_cs_thc_kernel import _analytic_blocks
    base = _analytic_blocks(coords, raw, torch.stack((left, right)), width_scale)
    blocks = dual[left][:, :, None] * base * dual[right][:, None, :] * taper[:, None, None]
    c_left = chart.index_select(0, left)
    c_right = chart.index_select(0, right)
    gamma = torch.einsum("bpi,bqi->bpq", density_rows.index_select(0, left), c_right)
    action = gamma * blocks
    diagonal = left == right
    energy_weight = (1.0 - 0.5 * diagonal.to(gamma.dtype)).to(torch.float64)
    block_energy = torch.sum((gamma * action).to(torch.float64), dim=(-2, -1))
    energy = -torch.sum(block_energy * energy_weight)
    rows = torch.zeros_like(chart).index_add(0, left, torch.einsum("bpq,bqj->bpj", action, c_right))
    off = ~diagonal
    if bool(off.any()):
        rows = rows.index_add(0, right[off], torch.einsum("bpq,bpi->bqi", action[off], c_left[off]))
    return energy, rows


def _k_geometry(model, row, positions, overlap, ip_s, ao_owner, shared, *, point_chunk=None, pair_cutoff_ang=None):
    """The density-independent part of bounded_k: live K points, cut chart [atoms, points, AO], dual weights, the
    retained atom pairs and their taper (ColdComponentBoundary.k_context with T = I, in recomputed chunks).
    ``pair_cutoff_ang``: the THC pair range (default: the model's, i.e. the training range)."""
    from model.grids.ao import eval_ao_values
    from model.grids.becke import becke_partition_weights_radius
    from model.integrals.one_electron import overlap_of_positions
    from scripts.qm9_cs_contract import BOHR_ANG
    from scripts.qm9_cs_thc_kernel import _c2_cutoff
    if model.adapter is not None or not model._identity_dualizer():
        raise ValueError("the bounded K implements the accepted T = I scheme only")
    point_chunk = int(point_chunk or K_POINT_CHUNK)
    cfg = model.config
    features = shared[0]
    template, z, (_, k) = model.topology(row)
    parameters = dict(model.k_master.named_parameters())
    _mark("k start")
    evaluation = functional_call(k, parameters, (positions.float(), z, [value[0] for value in features]), strict=False)
    _mark("k chart points")
    coords = evaluation.coordinates.double()
    raw = evaluation.raw_weights
    a_matrix = template.a_matrix.double()
    owners = evaluation.point_owners
    cutoff_bohr = cfg["becke_cutoff_ang"] / BOHR_ANG
    partition = []
    for start in range(0, coords.shape[0], point_chunk):
        local_owners = owners[start:start + point_chunk]
        # per-point candidate domains and Becke algebra: chunking the points changes nothing but the memory
        partition.append(recompute(
            lambda x, r, local_owners=local_owners: becke_partition_weights_radius(
                x, r, local_owners, a_matrix, cutoff_bohr=cutoff_bohr, checkpoint_derivatives=False),
            coords[start:start + point_chunk], positions))
    weights = raw.double() * torch.cat(partition)
    _mark("k becke")
    basis = template.basis
    pieces = []
    for start in range(0, coords.shape[0], point_chunk):
        stop = min(start + point_chunk, coords.shape[0])
        pieces.append(recompute(lambda r, x: eval_ao_values(basis, r, x).float(), positions, coords[start:stop]))
    ao = torch.cat(pieces)
    _mark("k chart ao")
    norm = ao.square().sum(-1).clamp_min(1e-24)
    chart = ao / norm.sqrt()[:, None]
    owner = torch.as_tensor(ao_owner, device=positions.device, dtype=torch.long)
    atoms, points = len(z), model.k_angular * model.k_shells
    live_s = overlap_of_positions(positions[None], overlap[None], ip_s[None], owner, atoms)[0]
    if getattr(model, "k_weight_mode", "dual") == "quadrature":
        # the chart's own quadrature weights w |phi|^2 (ColdComponentBoundary.k_weights): no overlap fit
        dual = weights.float() * norm
    elif model.k_gram_iterations <= 0:
        raise ValueError("the bounded K implements the fixed-depth Richardson dualizer")
    elif K_FAST and chart.shape[0] <= K_GRAM_POINTS:
        dual = _richardson_explicit(chart, live_s.float(), weights.float() * norm, model.k_gram_iterations,
                                    cfg["overlap_ridge"])
    else:
        dual = _richardson(chart, live_s.float(), weights.float() * norm, model.k_gram_iterations,
                           cfg["overlap_ridge"])
    _mark("k dual")
    # the overlap fit as it stands (flat, uncut chart; ColdComponentBoundary.k_overlap_residual reads it)
    fit = SimpleNamespace(chart=chart, dual=dual, live_overlap=live_s)
    chart = chart.reshape(atoms, points, -1)
    distance = (positions[:, None] - positions.index_select(0, owner)[None]).norm(dim=-1)
    chart = chart * _c2_cutoff(distance.float(), cfg["thc_chart_cutoff_angstrom"] / BOHR_ANG,
                               cfg["thc_chart_onset_fraction"])[:, None, :]
    coords = evaluation.coordinates.reshape(atoms, points, 3)
    raw = evaluation.raw_weights.reshape(atoms, points)
    dual = dual.reshape(atoms, points)
    pairs = torch.triu_indices(atoms, atoms, device=positions.device)
    distances = (positions[pairs[0]] - positions[pairs[1]]).norm(dim=-1)
    cutoff = (cfg["thc_pair_cutoff_angstrom"] if pair_cutoff_ang is None else float(pair_cutoff_ang)) / BOHR_ANG
    retained = distances < cutoff
    pairs = pairs[:, retained]
    taper = _c2_cutoff(distances[retained], cutoff, cfg["thc_pair_onset_fraction"]).float()
    return SimpleNamespace(chart=chart, coords=coords, raw=raw, dual=dual, pairs=pairs, taper=taper,
                           width=float(cfg["width_scale"]), fit=fit)


def bounded_k(model, row, positions, density, reference, overlap, ip_s, ao_owner, shared, *, pair_chunk=None,
              point_chunk=None):
    """ColdComponentBoundary.k (dense execution, T = I) with the chart, the dual weights and the pair blocks in
    recomputed chunks.  Returns (2 * spin energy, analytic operator) like the dense path."""
    pair_chunk = int(pair_chunk or K_PAIR_CHUNK)
    g = _k_geometry(model, row, positions, overlap, ip_s, ao_owner, shared, point_chunk=point_chunk)
    model._k_points_last = g.fit        # the chart of this context (k_overlap_residual reads it)
    chart, coords, raw, dual, pairs, taper = g.chart, g.coords, g.raw, g.dual, g.pairs, g.taper
    delta = ((density - reference) * 0.5).float()
    delta = 0.5 * (delta + delta.mT)
    width = g.width
    if K_FAST:
        pair_chunk = int(K_FAST_PAIR_CHUNK)
        density_rows = (chart.reshape(-1, chart.shape[-1]) @ delta).reshape(chart.shape)
        energy, rows = None, None
        for start in range(0, pairs.shape[1], pair_chunk):
            stop = min(start + pair_chunk, pairs.shape[1])
            left, right = pairs[0, start:stop], pairs[1, start:stop]
            e, q = recompute(
                lambda c, l, x, w, d, t, left=left, right=right: _pair_energy_rows(c, l, x, w, d, t, left, right,
                                                                                   width),
                chart, density_rows, coords, raw, dual, taper[start:stop])
            energy = e if energy is None else energy + e
            rows = q if rows is None else rows + q
        fock = -torch.einsum("api,apj->ij", chart, rows)
        fock = 0.5 * (fock + fock.mT)
        _mark("k energy")
        return 2.0 * energy, fock
    energy, fock = None, None
    for start in range(0, pairs.shape[1], pair_chunk):
        stop = min(start + pair_chunk, pairs.shape[1])
        left, right = pairs[0, start:stop], pairs[1, start:stop]
        e, f = recompute(
            lambda c, x, w, d, dm, t, left=left, right=right: _pair_energy_operator(c, x, w, d, dm, t, left, right,
                                                                                    width),
            chart, coords, raw, dual, delta, taper[start:stop])
        energy = e if energy is None else energy + e
        fock = f if fock is None else fock + f
    fock = 0.5 * (fock + fock.mT)
    _mark("k energy")
    return 2.0 * energy, fock


def _pair_transition(y, occupied, virtual, coords, raw, dual, taper, left, right, width_scale):
    """-sum over the chunk's ordered atom pairs (A, B) of C_o,A^T (G_AB o (C_o,A X C_v,B^T)) C_v,B for every root
    (``y`` = C_o,A X per atom and root [m, atoms, points, nvir]); A != B pairs also in the (B, A) orientation, with
    G_BA = G_AB^T (AtomLocalDualTHCContext._projected_orbital_one_sided with the T = I blocks)."""
    from scripts.qm9_cs_thc_kernel import _analytic_blocks
    base = _analytic_blocks(coords, raw, torch.stack((left, right)), width_scale)
    blocks = dual[left][:, :, None] * base * dual[right][:, None, :] * taper[:, None, None]      # [b, p, q]

    def oriented(a, b, g):
        gamma = torch.einsum("mbpj,bqj->mbpq", y[:, a], virtual.index_select(0, b)) * g          # [m, b, p, q]
        half = torch.einsum("bpl,mbpq->mlbq", occupied.index_select(0, a), gamma)               # [m, nocc, b, q]
        m, nocc = half.shape[:2]
        return -(half.reshape(m, nocc, -1) @ virtual.index_select(0, b).reshape(-1, virtual.shape[-1]))

    out = oriented(left, right, blocks)
    off = left != right
    if bool(off.any()):
        out = out + oriented(right[off], left[off], blocks[off].mT)
    return out


KT_PAIR_CUTOFF_ANG = float(os.environ.get("TM_KT_PAIR_CUTOFF_ANG", "12"))


def bounded_k_transition(model, row, positions, overlap, ip_s, ao_owner, shared, occupied, virtual, amplitudes, *,
                         pair_chunk=None, point_chunk=None, pair_cutoff_ang=None):
    """The THC exchange's TDA action on transition amplitudes, R = -C_o^T K_THC[C_o X C_v^T] C_v [m, nocc, nvir]
    (the K part of the model's singlet / triplet TDA A matrix; the target is -c_x C_o^T K[T] C_v = -0.2 KX of
    the --kt-bank records of train_tm_cs.py).  The same chart, duals and pair blocks as bounded_k (T = I), the pair
    sum in recomputed chunks; differentiable in the K parameters (first derivatives only are needed).
    ``pair_cutoff_ang`` (default TM_KT_PAIR_CUTOFF_ANG = 12): the THC pair range of the action, that of the linear
    runtime's excitation kernel (check_qm9_cs_linear_runtime.configure: 12 A ground range, 10 A TDA floor), not the
    6 A training range of the ground-state K: the electron-hole exchange of a transition is long-ranged, and with the
    training range the action of a 19-atom Zn complex (JAYXIR) is 0.12 eV short of the exact one although its
    runtime triplets are right to 0.03 eV."""
    pair_chunk = int(pair_chunk or KT_PAIR_CHUNK)
    g = _k_geometry(model, row, positions, overlap, ip_s, ao_owner, shared, point_chunk=point_chunk,
                    pair_cutoff_ang=KT_PAIR_CUTOFF_ANG if pair_cutoff_ang is None else pair_cutoff_ang)
    chart = g.chart                                                                             # [atoms, points, AO]
    dtype = chart.dtype
    co = chart @ occupied.to(dtype)                                                             # [atoms, points, nocc]
    cv = chart @ virtual.to(dtype)                                                              # [atoms, points, nvir]
    y = torch.einsum("api,mij->mapj", co, amplitudes.to(dtype))                                 # [m, atoms, points, nvir]
    out = None
    for start in range(0, g.pairs.shape[1], pair_chunk):
        stop = min(start + pair_chunk, g.pairs.shape[1])
        left, right = g.pairs[0, start:stop], g.pairs[1, start:stop]
        r = recompute(
            lambda y_, o_, v_, x, w, d, t, left=left, right=right: _pair_transition(y_, o_, v_, x, w, d, t, left,
                                                                                    right, g.width),
            y, co, cv, g.coords, g.raw, g.dual, g.taper[start:stop])
        out = r if out is None else out + r
    _mark("k transition")
    return out


# --------------------------------------------------------------------------- J grid (stage 2: cell J on a learned grid)


def bounded_j_grid(model, j_master, row, positions, shared):
    """scripts/train_qm9_j_grid.j_grid without AO tensors: the learned J points and weights (live), Becke recomputed.
    Returns a light object (coordinates, grid_weights, positions, grid) for :func:`bounded_cell_energy`."""
    from types import SimpleNamespace
    import model.pbe_operator.transport_quadrature as transport
    _, _, (clone, _) = model.j_topology(row)
    grid = clone.grid
    params = {"controller." + n: v for n, v in j_master.named_parameters() if not n.startswith("backbone.")}
    library_becke = transport.becke_partition_weights
    transport.becke_partition_weights = _bounded_becke
    try:
        with _reparametrize_module(grid, params):
            prepared = grid.prepare_density_batch(positions[None], detach_geometry=False, evaluate_ao=False,
                                                  precomputed_controller_features=shared[0])
    finally:
        transport.becke_partition_weights = library_becke
    grid.last_transport_grids, grid.last_transport_grid, grid.last_diagnostics = (), None, None
    return SimpleNamespace(coordinates=prepared.coordinates, grid_weights=prepared.grid_weights, positions=positions,
                           grid=grid)


def _tile_ao_values(pts, positions, batch, groups):
    """_tile_ao without the AO gradients (phi [B,T,n] only)."""
    from scripts.qm9_b97_tiled import _monomials
    values = []
    for slot, group in zip(batch.slots, groups):
        if slot.shape[1] == 0:
            continue
        valid = slot >= 0
        s = slot.clamp_min(0)
        d = pts[:, :, None, :] - positions[group.atom[s]][:, None, :, :]        # [B,T,S,3]
        r2 = d.square().sum(-1)
        coeffs = group.coeffs[s] * valid[..., None]
        r0 = torch.einsum("btsk,bsk->bts", torch.exp(-r2[..., None] * group.exps[s][:, None]), coeffs)
        mono, _, _ = _monomials(group.powers, d, False)
        value = (r0[..., None] * mono) @ group.transform                        # [B,T,S,m]
        B, T, S, m = value.shape
        values.append(value.reshape(B, T, S * m))
    return torch.cat(values, -1)


def local_cell_energy(cell, base, prepared, delta, overlap, charge, twice=False, *, ao_threshold=None,
                      tile_points=128, batch_tiles=None, batch_elements=1 << 23, ao_dtype=None):
    """bounded_cell_energy with locality (local_b97's k-d tile plan on the J points): each batch of tiles evaluates
    only its screened AOs, for the weighted grid overlap (AO-charge correction) and the point charges against the
    matching density sub-blocks; ``ao_dtype`` (e.g. FP32) for the AOs and contractions, the charge algebra in FP64."""
    from scripts.qm9_b97_tiled import TiledOptions, _table_groups, build_plan, build_shell_table
    from scripts.qm9_gaussian_cell_j import cell_apply
    from scripts.train_qm9_j_grid import twice_differentiable_quadratic
    grid, r = prepared.grid, prepared.positions
    coords, w = prepared.coordinates[0].double(), prepared.grid_weights[0].double()
    threshold = TiledOptions().ao_threshold if ao_threshold is None else float(ao_threshold)
    table = build_shell_table(grid.template.basis, threshold, r.device)
    batch_tiles = int(batch_tiles or os.environ.get("TM_B97_BATCH_TILES", "128"))
    plan = build_plan(coords.detach(), r.detach(), table, tile_points=tile_points, batch_elements=batch_elements,
                      max_batch_tiles=batch_tiles)
    work = ao_dtype or coords.dtype
    groups = _table_groups(table, work)
    nao = delta.shape[0]

    def phi_of(x, rr, batch):
        return _tile_ao_values(x[batch.points].to(work), rr.to(work), batch, groups)          # [B,T,n]

    def weights_of(ww, batch):
        return (ww[batch.points] * batch.weight.to(ww)).to(work)                            # padding points: 0

    if charge == "ao":
        def weighted_overlap(x, ww, rr, batch):
            phi = phi_of(x, rr, batch)
            block = torch.einsum("btm,bt,btn->bmn", phi, weights_of(ww, batch), phi).double()
            idx = batch.ao_index
            flat = (idx[:, :, None] * nao + idx[:, None, :]).reshape(-1)
            return torch.zeros(nao * nao, dtype=block.dtype, device=block.device).index_add(
                0, flat, block.reshape(-1)).reshape(nao, nao)
        s_grid = None
        for batch in plan.batches:
            part = recompute(lambda x, ww, rr, batch=batch: weighted_overlap(x, ww, rr, batch), coords, w, r)
            s_grid = part if s_grid is None else s_grid + part
        error = s_grid - overlap
        delta = delta - torch.diag_embed((delta * error).sum(-1) / s_grid.diagonal())

    def charges(x, ww, rr, d, batch):
        phi = phi_of(x, rr, batch)
        idx = batch.ao_index
        B, n = idx.shape
        rows = d.index_select(0, idx.reshape(-1)).reshape(B, n, d.shape[1])
        block = rows.gather(2, idx[:, None, :].expand(B, n, n))
        block = (0.5 * (block + block.mT)).to(work)
        return (weights_of(ww, batch) * ((phi @ block) * phi).sum(-1)).double()             # [B,T]

    q = torch.zeros_like(w)
    for batch in plan.batches:
        part = recompute(lambda x, ww, rr, d, batch=batch: charges(x, ww, rr, d, batch), coords, w, r, delta)
        q = q.index_add(0, batch.points.reshape(-1), part.reshape(-1))
    sigma = w.abs().clamp_min(1e-18).pow(1.0 / 3.0) * base
    if twice:
        return twice_differentiable_quadratic(q, coords, sigma)
    return 0.5 * (q * cell_apply(q, coords, sigma, cell)).sum()


def bounded_cell_energy(cell, base, prepared, delta, overlap, charge, twice=False, chunk=None):
    """train_qm9_j_grid.cell_energy with the point x AO work in recomputed chunks (same algebra)."""
    from scripts.qm9_gaussian_cell_j import cell_apply
    from scripts.train_qm9_j_grid import twice_differentiable_quadratic
    chunk = int(chunk or B97_POINT_CHUNK)
    grid, r = prepared.grid, prepared.positions
    coords, w = prepared.coordinates[0].double(), prepared.grid_weights[0].double()

    def ao_of(x, rr):
        return grid._eval_ao_batch(rr[None], x[None])[0][0].double()

    def slices():
        return [slice(s, min(s + chunk, coords.shape[0])) for s in range(0, coords.shape[0], chunk)]

    if charge == "ao":
        def weighted_overlap(x, ww, rr):
            ao = ao_of(x, rr)
            return ao.mT @ (ww[:, None] * ao)
        s_grid = None
        for sl in slices():
            part = recompute(weighted_overlap, coords[sl], w[sl], r)
            s_grid = part if s_grid is None else s_grid + part
        error = s_grid - overlap
        delta = delta - torch.diag_embed((delta * error).sum(-1) / s_grid.diagonal())

    def charges(x, ww, rr, d):
        ao = ao_of(x, rr)
        return ww * ((ao @ d) * ao).sum(-1)

    q = torch.cat([recompute(charges, coords[sl], w[sl], r, delta) for sl in slices()])
    sigma = w.abs().clamp_min(1e-18).pow(1.0 / 3.0) * base
    if twice:
        return twice_differentiable_quadratic(q, coords, sigma)
    return 0.5 * (q * cell_apply(q, coords, sigma, cell)).sum()
