# This file is part of JXCNet and is distributed under the GNU General Public License, version 3 or later
# (LICENSE at the top of the repository).
#
# The Becke partition of this file is a port to PyTorch, made in 2026 and extended since, of
# ``get_partition`` of pyscf/dft/gen_grid.py of PySCF (https://pyscf.org), with the size adjustment of
# ``treutler_atomic_radii_adjust`` of pyscf/dft/radi.py (its matrix is built by ``bragg_a_matrix`` of
# atom_grid.py). The two PySCF files carry this notice:
#
#     Copyright 2014-2022 The PySCF Developers. All Rights Reserved.
#
#     Licensed under the Apache License, Version 2.0 (the "License");
#     you may not use this file except in compliance with the License.
#     You may obtain a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#     Unless required by applicable law or agreed to in writing, software
#     distributed under the License is distributed on an "AS IS" BASIS,
#     WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#     See the License for the specific language governing permissions and
#     limitations under the License.
#
#     Author: Qiming Sun <osirpt.sun@gmail.com>
#
# A copy of the License and of PySCF's NOTICE file is in LICENSES/ (Apache-2.0.txt, PySCF-NOTICE.txt).
"""Torch Becke fuzzy-Voronoi partition (the geometry-dependent grid weights).

Exact torch port of PySCF's ``get_partition`` inner loop with the Treutler
atomic-radii size adjustment and the original Becke smoothing (iterated 3x):

    for i>j:  g = (|r-R_i| - |r-R_j|) / |R_i - R_j|
              g = g + a[i,j] (1 - g^2)                 # Treutler size adjust
              g = 0.5 g (3 - g^2)   x3                 # original_becke
              pbecke[i] *= 0.5(1-g);  pbecke[j] *= 0.5(1+g)
    w_A(r) = pbecke[A] / sum_k pbecke[k]

Differentiable in the nuclear coordinates (both R_i and, through r = R_parent +
offset, the grid points), so autograd yields the grid-response contribution to
forces.
"""

from __future__ import annotations

from collections import OrderedDict
import os
import weakref

import torch
from torch.utils.checkpoint import checkpoint

__all__ = [
    "becke_partition_weights",
    "becke_partition_weights_local",
    "becke_partition_weights_components",
    "becke_partition_weights_radius",
    "becke_partition_weights_radius_directional",
    "becke_partition_first_jet_input_bars",
    "becke_radius_candidate_buckets",
    "becke_partition_weights_and_derivatives",
    "becke_partition_weights_and_directional_derivatives",
]


def _detached_atom_components(
    atom_coords: torch.Tensor,
    *,
    link_cutoff_bohr: float,
) -> tuple[torch.Tensor, ...]:
    """Return geometry-frozen connected atom domains.

    The domains are a deployment topology, just like compact-support neighbor
    lists.  All continuous Becke algebra within a domain remains
    differentiable.  Increasing ``link_cutoff_bohr`` past the separation
    between every atom pair merges the domains and recovers the ordinary
    global operator.
    """

    if link_cutoff_bohr <= 0.0:
        raise ValueError("component link cutoff must be positive")
    atom_count = int(atom_coords.shape[0])
    if atom_count == 0:
        return ()
    with torch.no_grad():
        linked = torch.cdist(atom_coords.detach(), atom_coords.detach()) < float(
            link_cutoff_bohr
        )
        linked.fill_diagonal_(True)
        remaining = set(range(atom_count))
        components: list[torch.Tensor] = []
        while remaining:
            seed = min(remaining)
            frontier = [seed]
            members = {seed}
            remaining.remove(seed)
            while frontier:
                current = frontier.pop()
                neighbors = torch.nonzero(
                    linked[current], as_tuple=False
                ).flatten().tolist()
                for neighbor in neighbors:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        members.add(neighbor)
                        frontier.append(neighbor)
            components.append(
                torch.tensor(
                    sorted(members),
                    dtype=torch.long,
                    device=atom_coords.device,
                )
            )
    return tuple(components)


def becke_partition_weights_components(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    parent: torch.Tensor,
    a_matrix: torch.Tensor,
    *,
    link_cutoff_bohr: float,
) -> torch.Tensor:
    """Evaluate a full Becke partition independently in disconnected domains.

    This is intended for well-separated finite molecules.  It does not prune
    atoms within a molecule: the detached atom graph first identifies whole
    connected components, and every component then uses the unmodified global
    Becke expression.  Cross-component factors are omitted only after a
    force-level saturation certificate has qualified the chosen separation.
    """

    components = _detached_atom_components(
        atom_coords, link_cutoff_bohr=link_cutoff_bohr
    )
    if len(components) <= 1:
        return becke_partition_weights(
            grid_coords, atom_coords, parent, a_matrix
        )
    atom_component = torch.empty(
        len(atom_coords), dtype=torch.long, device=atom_coords.device
    )
    for component_index, atoms in enumerate(components):
        atom_component[atoms] = component_index
    point_component = atom_component[parent]
    pieces: list[torch.Tensor] = []
    point_rows: list[torch.Tensor] = []
    for component_index, atoms in enumerate(components):
        rows = torch.nonzero(
            point_component == component_index, as_tuple=False
        ).flatten()
        local_lookup = torch.empty(
            len(atom_coords), dtype=torch.long, device=atom_coords.device
        )
        local_lookup[atoms] = torch.arange(
            len(atoms), device=atom_coords.device
        )
        local_parent = local_lookup[parent[rows]]
        local_a = a_matrix.index_select(0, atoms).index_select(1, atoms)
        pieces.append(
            becke_partition_weights(
                grid_coords.index_select(0, rows),
                atom_coords.index_select(0, atoms),
                local_parent,
                local_a,
            )
        )
        point_rows.append(rows)
    rows = torch.cat(point_rows)
    values = torch.cat(pieces)
    inverse = torch.empty_like(rows)
    inverse[rows] = torch.arange(len(rows), device=rows.device)
    return values.index_select(0, inverse)


_STATIC_RADIUS_PLANS: dict[tuple, tuple[tuple[torch.Tensor, ...], ...]] = {}
_SEGMENTED_GATHER_PLANS: OrderedDict[
    int,
    tuple[weakref.ReferenceType[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor],
] = OrderedDict()


def _segmented_gather_plan(candidates: torch.Tensor):
    """Reuse the immutable reduction ordering across primal/tangent gathers."""

    key = id(candidates)
    cached = _SEGMENTED_GATHER_PLANS.get(key)
    if cached is not None and cached[0]() is candidates:
        _SEGMENTED_GATHER_PLANS.move_to_end(key)
        return cached[1:]
    labels = candidates.reshape(-1)
    order = torch.argsort(labels, stable=True)
    sorted_labels = labels.index_select(0, order)
    unique, counts = torch.unique_consecutive(
        sorted_labels, return_counts=True
    )
    _SEGMENTED_GATHER_PLANS[key] = (
        weakref.ref(candidates), order, unique, counts
    )
    while len(_SEGMENTED_GATHER_PLANS) > 256:
        _SEGMENTED_GATHER_PLANS.popitem(last=False)
    return order, unique, counts


class _SegmentedCandidateAtomGather(torch.autograd.Function):
    """Candidate-coordinate gather with a deterministic segmented transpose.

    Native advanced-index backward emits one atomic/index-put contribution per
    point-candidate row.  Local Becke domains can contain hundreds of
    thousands of such rows but reduce into only a few dozen atoms.  Sorting
    the immutable candidate labels once per transformed call lets the reverse
    perform one contiguous segment reduction per atom instead.
    """

    @staticmethod
    def forward(
        atom_values: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        return atom_values.index_select(0, candidates.reshape(-1)).reshape(
            *candidates.shape, *atom_values.shape[1:]
        )

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        del output
        atom_values, candidates = inputs
        order, unique, counts = _segmented_gather_plan(candidates)
        ctx.atom_count = int(atom_values.shape[0])
        ctx.value_tail = tuple(atom_values.shape[1:])
        ctx.save_for_backward(order, unique, counts)
        ctx.save_for_forward(candidates)

    @staticmethod
    def jvp(ctx, atom_tangent, _candidate_tangent):
        if atom_tangent is None:
            return None
        (candidates,) = ctx.saved_tensors
        return atom_tangent.index_select(
            0, candidates.reshape(-1)
        ).reshape(*candidates.shape, *atom_tangent.shape[1:])

    @staticmethod
    def backward(ctx, output_bar):
        # Import lazily to avoid making the low-level Becke module depend on
        # the eager public ``pbe_operator`` package initialization.  That
        # package also exports NAO grid controllers which themselves import
        # Becke, so a module-level import here creates a circular dependency.
        from model.pbe_operator.segmented_ops import (
            contiguous_segment_sum,
        )

        order, unique, counts = ctx.saved_tensors
        flattened = output_bar.reshape(len(order), -1).index_select(0, order)
        reduced = contiguous_segment_sum(flattened, counts)
        atom_bar = output_bar.new_zeros(
            ctx.atom_count, flattened.shape[-1]
        ).index_copy(0, unique, reduced)
        return atom_bar.reshape(ctx.atom_count, *ctx.value_tail), None


def _candidate_atom_gather(
    atom_values: torch.Tensor,
    candidates: torch.Tensor,
) -> torch.Tensor:
    if os.environ.get("NAO_SEGMENTED_CANDIDATE_TRANSPOSE", "0") == "1":
        return _SegmentedCandidateAtomGather.apply(atom_values, candidates)
    return atom_values[candidates]


def _owner_column(candidates: torch.Tensor, owner: torch.Tensor, width: int) -> torch.Tensor:
    """Column of each point's owner among its distance-sorted candidates, or the last column when the owner is not
    among them (a point beyond the cutoff from its owner with ``width`` nearer atoms).  The caller writes the owner
    into column 0 and the displaced nearest atom into this column, so a missing owner replaces the farthest
    candidate, which lies beyond the cutoff and is not admitted (every admitted atom is nearer than such an owner).
    Without this, argmax over an all-False row is column 0 and the nearest atom's partition is returned."""
    present = candidates == owner[:, None]
    column = present.to(torch.int64).argmax(dim=-1)
    return torch.where(present.any(dim=-1), column, torch.full_like(column, width - 1))


def becke_radius_candidate_buckets(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    parent: torch.Tensor,
    *,
    cutoff_bohr: float,
    maximum_work_entries: int = 750_000,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int], ...]:
    """Build the detached, packed local-domain interface used by Becke kernels.

    Candidate topology is deliberately separate from continuous partition
    algebra.  Compiled primal/JVP/VJP implementations can therefore share the
    exact same deterministic owner-first domains without depending on the grid
    controller or radial chart.
    """

    if cutoff_bohr <= 0.0:
        raise ValueError("Becke distance cutoff must be positive")
    natm = int(atom_coords.shape[0])
    distance = torch.cdist(grid_coords.detach(), atom_coords.detach())
    admitted = distance < float(cutoff_bohr)
    admitted.scatter_(1, parent[:, None], True)
    active_count = admitted.sum(dim=-1)
    bucket_width = torch.clamp(
        ((active_count + 3) // 4) * 4, min=1, max=natm
    )
    plan_rows = []
    for width_tensor in torch.unique(bucket_width, sorted=True):
        width = int(width_tensor)
        rows = torch.nonzero(bucket_width == width, as_tuple=False).flatten()
        local_distance = distance.index_select(0, rows)
        candidates = torch.topk(
            local_distance, width, dim=-1, largest=False, sorted=True
        ).indices
        valid = admitted.index_select(0, rows).gather(1, candidates)
        local_parent = parent.index_select(0, rows)
        owner_column = _owner_column(candidates, local_parent, width)
        first = candidates[:, 0].clone()
        first_valid = valid[:, 0].clone()
        local_rows = torch.arange(len(rows), device=grid_coords.device)
        candidates[:, 0] = local_parent
        valid[:, 0] = True
        candidates[local_rows, owner_column] = first
        valid[local_rows, owner_column] = first_valid
        chunk_points = max(
            1, int(maximum_work_entries) // (width * width)
        )
        plan_rows.append((rows, candidates, valid, chunk_points))
    return tuple(plan_rows)


def becke_partition_weights_radius(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    parent: torch.Tensor,
    a_matrix: torch.Tensor,
    *,
    cutoff_bohr: float,
    maximum_work_entries: int = 750_000,
    checkpoint_derivatives: bool = True,
    static_topology_key: object | None = None,
) -> torch.Tensor:
    """Distance-domain Becke partition with a fixed force topology.

    Candidate atoms are selected by their distance to each quadrature point,
    not by an arbitrary neighbor count.  The discrete candidate selection is
    detached; all continuous distances and Becke factors within the selected
    domain remain differentiable.  The owner is retained even for long radial
    points outside the declared cutoff.
    """

    if cutoff_bohr <= 0.0:
        raise ValueError("Becke distance cutoff must be positive")
    natm = int(atom_coords.shape[0])
    if natm == 1:
        return torch.ones(
            len(grid_coords), dtype=atom_coords.dtype, device=atom_coords.device
        )
    static_topology = os.environ.get("NAO_BECKE_STATIC_TOPOLOGY", "0") == "1"
    plan_key = (
        grid_coords.device.type,
        grid_coords.device.index,
        tuple(grid_coords.shape),
        static_topology_key,
        natm,
        float(cutoff_bohr),
    )
    cached_plan = _STATIC_RADIUS_PLANS.get(plan_key) if static_topology else None
    if cached_plan is None:
        distance = torch.cdist(grid_coords.detach(), atom_coords.detach())
        admitted = distance < float(cutoff_bohr)
        admitted.scatter_(1, parent[:, None], True)
        active_count = admitted.sum(dim=-1)
    # Do not pad every point to the single densest chemical domain.  In a
    # water cluster, a handful of central/long-radial points can have several
    # times as many candidates as typical points; global padding changes the
    # live second-derivative graph from sum_g K_g^2 to N_g max(K)^2.  Four-wide
    # buckets retain stable kernel shapes while preserving the exact same
    # detached 6-A candidate topology and continuous Becke algebra.
        bucket_width = torch.clamp(
            ((active_count + 3) // 4) * 4,
            min=1,
            max=natm,
        )
        plan_rows = []
        if os.environ.get("MLES_BECKE_PLAN_ONE_SYNC", "1") != "0":
            # the buckets from one stable sort and one read-back (the same ascending rows per width as the nonzero
            # of each width; MLES_BECKE_PLAN_ONE_SYNC=0: a unique, then an int and a nonzero per bucket)
            widths_sorted, by_width = torch.sort(bucket_width, stable=True)
            unique_widths, unique_counts = torch.unique_consecutive(widths_sorted, return_counts=True)
            widths_host, counts_host = torch.stack((unique_widths, unique_counts)).tolist()
            buckets = list(zip(widths_host, torch.split(by_width, counts_host)))
        else:
            buckets = None
        for width_tensor in (buckets if buckets is not None else torch.unique(bucket_width, sorted=True)):
            if buckets is not None:
                width, rows = width_tensor
                width = int(width)
            else:
                width = int(width_tensor)
                rows = torch.nonzero(bucket_width == width, as_tuple=False).flatten()
            local_distance = distance.index_select(0, rows)
            candidates = torch.topk(
                local_distance,
                width,
                dim=-1,
                largest=False,
                sorted=True,
            ).indices
            valid = admitted.index_select(0, rows).gather(1, candidates)
            local_parent = parent.index_select(0, rows)
            owner_column = _owner_column(candidates, local_parent, width)
            first = candidates[:, 0].clone()
            first_valid = valid[:, 0].clone()
            local_rows = torch.arange(len(rows), device=grid_coords.device)
            candidates[:, 0] = local_parent
            valid[:, 0] = True
            candidates[local_rows, owner_column] = first
            valid[local_rows, owner_column] = first_valid
            chunk_points = max(
                1, int(maximum_work_entries) // (width * width)
            )
            plan_rows.append((rows, candidates, valid, chunk_points))
        cached_plan = tuple(plan_rows)
        if static_topology:
            _STATIC_RADIUS_PLANS[plan_key] = cached_plan
    differentiable = bool(
        torch.is_grad_enabled()
        and (grid_coords.requires_grad or atom_coords.requires_grad)
    )
    output_chunks = []
    output_rows = []
    assert cached_plan is not None
    for rows, candidates, valid, chunk_points in cached_plan:
        bucket_coordinates = grid_coords.index_select(0, rows)
        bucket_chunks = []
        for start in range(0, len(rows), chunk_points):
            local_coordinates = bucket_coordinates[start : start + chunk_points]
            local_candidates = candidates[start : start + chunk_points]
            local_valid = valid[start : start + chunk_points]
            if (
                differentiable
                and checkpoint_derivatives
                and not (
                    grid_coords.is_cuda
                    and torch.cuda.is_current_stream_capturing()
                )
            ):
                bucket_chunks.append(
                    checkpoint(
                        _becke_chunk_fn(grid_coords, local_candidates),
                        local_coordinates,
                        atom_coords,
                        a_matrix,
                        local_candidates,
                        local_valid,
                        use_reentrant=False,
                        determinism_check="none",
                    )
                )
            else:
                bucket_chunks.append(
                    _becke_chunk_fn(grid_coords, local_candidates)(
                        local_coordinates,
                        atom_coords,
                        a_matrix,
                        local_candidates,
                        local_valid,
                    )
                )
        output_chunks.append(torch.cat(bucket_chunks))
        output_rows.append(rows)
    concatenated_rows = torch.cat(output_rows)
    concatenated_values = torch.cat(output_chunks)
    restore_order = torch.argsort(concatenated_rows)
    return concatenated_values.index_select(0, restore_order)


_BECKE_COMPILED = {}


def _becke_chunk_fn(grid_coords: torch.Tensor, candidates: torch.Tensor | None = None):
    """_becke_local_chunk, compiled into fused elementwise kernels (MLES_BECKE_COMPILE=1, default, CUDA, outside
    CUDA-graph captures): ~75 launches per point chunk forward, as many in its checkpoint recomputation and backward
    (the learned J grid's Becke weights in the context and the force backward).  dynamic=True: one graph per grad mode
    for any chunk and candidate count; chunks with one point or one candidate stay eager (a size-1 dimension would
    specialize a new graph: seconds of compilation the first time a molecule produces one)."""
    if (
        os.environ.get("MLES_BECKE_COMPILE", "1") != "1"
        or not grid_coords.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or (candidates is not None and min(candidates.shape) < 2)
    ):
        return _becke_local_chunk
    if "fn" not in _BECKE_COMPILED:
        persistent_compile_cache()
        _BECKE_COMPILED["fn"] = independent_shapes(torch.compile(_becke_local_chunk, dynamic=True))
    return _BECKE_COMPILED["fn"]


def persistent_compile_cache():
    """Point inductor's cache at a persistent directory: $MLES_COMPILE_CACHE (default ~/.cache/ml-electronic-structure/inductor);
    MLES_COMPILE_CACHE=0 keeps inductor's default.  That default, /tmp/torchinductor_<user>, is node-local on the
    clusters and RAM-backed on a workstation, so cluster jobs compiled the runtime's kernels cold (~270 s for the first M1 S1
    force of a process on a 4-CPU B200 node, ~14 s warm).  Called when this module is imported and before each
    runtime torch.compile.  An explicit TORCHINDUCTOR_CACHE_DIR is kept; inductor's own default, which it writes into
    the environment when torch._inductor.codecache is imported, is replaced (inductor reads the variable at every
    cache access).  No per-GPU subdirectory: the inductor and Triton cache keys include the device and the toolchain."""
    if os.environ.get("MLES_COMPILE_CACHE") == "0":
        return
    current = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if current:
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir
        if current != default_cache_dir():
            return
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.environ.get("MLES_COMPILE_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "ml-electronic-structure", "inductor")


persistent_compile_cache()


def independent_shapes(compiled):
    """``compiled`` called with dynamo's duck shaping off (torch.fx.experimental._config.use_duck_shape): every
    dynamic dimension gets its own symbol.  With duck shaping, dimensions equal at the first trace share one (a
    3-candidate Becke chunk and the xyz axis), and the compiled backward of a later call was handed tensors of
    another shape (AssertionError in assert_size_stride when atorvastatin was the first frame of a process)."""
    import torch.fx.experimental._config as fx_config

    def call(*args, **kwargs):
        previous = fx_config.use_duck_shape          # read when a (re)compilation creates its ShapeEnv
        fx_config.use_duck_shape = False
        try:
            return compiled(*args, **kwargs)
        finally:
            fx_config.use_duck_shape = previous
    return call


def _becke_local_chunk(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    a_matrix: torch.Tensor,
    candidates: torch.Tensor,
    valid: torch.Tensor,
    eps: float = 1e-300,
) -> torch.Tensor:
    """Becke parent weights in fixed parent-atom chemical domains."""

    candidate_coords = _candidate_atom_gather(atom_coords, candidates)
    point_distance = torch.linalg.vector_norm(
        grid_coords[:, None, :] - candidate_coords, dim=-1
    )
    displacement = candidate_coords[:, :, None, :] - candidate_coords[:, None, :, :]
    pair_distance = torch.linalg.vector_norm(displacement, dim=-1).clamp_min(1e-30)
    mu = (
        point_distance[:, :, None] - point_distance[:, None, :]
    ) / pair_distance
    local_a = a_matrix[candidates[:, :, None], candidates[:, None, :]]
    smooth = mu + local_a * (1.0 - mu.square())
    for _ in range(3):
        smooth = 0.5 * smooth * (3.0 - smooth.square())
    pair_valid = valid[:, :, None] & valid[:, None, :]
    diagonal = torch.eye(
        candidates.shape[1], dtype=torch.bool, device=grid_coords.device
    )[None]
    factor = 0.5 * (1.0 - smooth)
    factor = torch.where(pair_valid & ~diagonal, factor, torch.ones_like(factor))
    # Products of many fuzzy-cell factors underflow on large local domains,
    # especially at cold-start identity grids where smoothed pair factors can
    # reach an exact endpoint.  Normalize in log space; this is the same Becke
    # ratio but keeps its first and mixed derivatives finite at W30/W64 domain
    # widths.
    # Below 1e-30 a local fuzzy-cell factor is physically zero at any relevant
    # force tolerance.  Using the hardware FP64 minimum here would expose
    # meaningless 1e300 logarithmic derivatives in the mixed transpose.
    # (a Python scalar bound: factor.new_tensor(1e-30) was a host-to-device copy, i.e. a host synchronization per
    # eager chunk; the same clamp)
    log_cell = torch.log(factor.clamp_min(1.0e-30)).sum(dim=-1)
    log_cell = torch.where(
        valid, log_cell, torch.full_like(log_cell, -1.0e30)
    )
    return torch.softmax(log_cell, dim=-1)[:, 0]


def _becke_local_chunk_directional(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    grid_direction: torch.Tensor,
    atom_direction: torch.Tensor,
    a_matrix: torch.Tensor,
    candidates: torch.Tensor,
    valid: torch.Tensor,
    eps: float = 1e-300,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local Becke values and one exact coordinate directional derivative."""

    candidate_coords = _candidate_atom_gather(atom_coords, candidates)
    candidate_direction = _candidate_atom_gather(atom_direction, candidates)
    point_vector = grid_coords[:, None, :] - candidate_coords
    point_distance = torch.linalg.vector_norm(point_vector, dim=-1)
    point_unit = point_vector / point_distance.clamp_min(1e-30)[..., None]
    point_distance_dot = (
        point_unit
        * (grid_direction[:, None, :] - candidate_direction)
    ).sum(-1)

    pair_vector = (
        candidate_coords[:, :, None, :]
        - candidate_coords[:, None, :, :]
    )
    pair_distance = torch.linalg.vector_norm(pair_vector, dim=-1).clamp_min(1e-30)
    pair_unit = pair_vector / pair_distance[..., None]
    pair_distance_dot = (
        pair_unit
        * (
            candidate_direction[:, :, None, :]
            - candidate_direction[:, None, :, :]
        )
    ).sum(-1)
    distance_difference = (
        point_distance[:, :, None] - point_distance[:, None, :]
    )
    distance_difference_dot = (
        point_distance_dot[:, :, None] - point_distance_dot[:, None, :]
    )
    mu = distance_difference / pair_distance
    mu_dot = (
        distance_difference_dot / pair_distance
        - distance_difference * pair_distance_dot / pair_distance.square()
    )
    local_a = a_matrix[candidates[:, :, None], candidates[:, None, :]]
    smooth = mu + local_a * (1.0 - mu.square())
    smooth_dot = (1.0 - 2.0 * local_a * mu) * mu_dot
    for _ in range(3):
        smooth_dot = 1.5 * (1.0 - smooth.square()) * smooth_dot
        smooth = 0.5 * smooth * (3.0 - smooth.square())
    pair_valid = valid[:, :, None] & valid[:, None, :]
    diagonal = torch.eye(
        candidates.shape[1], dtype=torch.bool, device=grid_coords.device
    )[None]
    active = pair_valid & ~diagonal
    factor = torch.where(
        active, 0.5 * (1.0 - smooth), torch.ones_like(smooth)
    )
    factor_dot = torch.where(
        active, -0.5 * smooth_dot, torch.zeros_like(smooth_dot)
    )
    tiny = factor.new_tensor(1.0e-30)
    safe_factor = factor.clamp_min(tiny)
    log_cell = torch.log(safe_factor).sum(dim=-1)
    log_cell = torch.where(
        valid, log_cell, torch.full_like(log_cell, -1.0e30)
    )
    log_cell_dot = (factor_dot / safe_factor).sum(dim=-1)
    log_cell_dot = torch.where(valid, log_cell_dot, torch.zeros_like(log_cell_dot))
    normalized = torch.softmax(log_cell, dim=-1)
    value = normalized[:, 0]
    directional = value * (
        log_cell_dot[:, 0] - (normalized * log_cell_dot).sum(dim=-1)
    )
    return value, directional


def _becke_first_jet_scalar(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    grid_direction: torch.Tensor,
    atom_direction: torch.Tensor,
    a_matrix: torch.Tensor,
    candidates: torch.Tensor,
    valid: torch.Tensor,
    value_bar: torch.Tensor,
    directional_bar: torch.Tensor,
) -> torch.Tensor:
    value, directional = _becke_local_chunk_directional(
        grid_coords,
        atom_coords,
        grid_direction,
        atom_direction,
        a_matrix,
        candidates,
        valid,
    )
    return (value * value_bar + directional * directional_bar).sum()


_becke_first_jet_input_grad = torch.func.grad(
    _becke_first_jet_scalar, argnums=(0, 2)
)
_compiled_becke_first_jet_input_grad = None


def becke_partition_first_jet_input_bars(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    grid_direction: torch.Tensor,
    atom_direction: torch.Tensor,
    a_matrix: torch.Tensor,
    candidates: torch.Tensor,
    valid: torch.Tensor,
    value_bar: torch.Tensor,
    directional_bar: torch.Tensor,
    *,
    compiled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mixed transpose of the Becke first jet at the raw-grid interface.

    Only grid-coordinate and grid-direction cotangents are returned.  Nuclear
    positions and their direction are external constants at the controller
    boundary.  The compiled route lets AOTAutograd/Inductor generate the
    complete second-order point-local kernel while the Torch function remains
    the FP64 authority.
    """

    function = _becke_first_jet_input_grad
    backend = os.environ.get(
        "NAO_BECKE_MIXED_TRANSPOSE_BACKEND", "inductor"
    ).lower()
    if backend not in {"triton", "inductor", "authority"}:
        raise ValueError(
            "NAO_BECKE_MIXED_TRANSPOSE_BACKEND must be triton, inductor, or authority"
        )
    if (
        compiled
        and grid_coords.is_cuda
        and backend == "triton"
        and int(candidates.shape[1]) <= 64
    ):
        from model.nao.eval_cuda import (
            radius_becke_first_jet_transpose_cuda,
        )

        return radius_becke_first_jet_transpose_cuda(
            grid_coords,
            atom_coords,
            grid_direction,
            atom_direction,
            candidates,
            valid,
            a_matrix,
            value_bar,
            directional_bar,
        )
    if compiled and grid_coords.is_cuda and backend != "authority":
        global _compiled_becke_first_jet_input_grad
        if _compiled_becke_first_jet_input_grad is None:
            _compiled_becke_first_jet_input_grad = torch.compile(
                _becke_first_jet_input_grad,
                fullgraph=True,
                dynamic=True,
            )
        function = _compiled_becke_first_jet_input_grad
    return function(
        grid_coords,
        atom_coords,
        grid_direction,
        atom_direction,
        a_matrix,
        candidates,
        valid,
        value_bar,
        directional_bar,
    )


def becke_partition_weights_radius_directional(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    grid_direction: torch.Tensor,
    atom_direction: torch.Tensor,
    parent: torch.Tensor,
    a_matrix: torch.Tensor,
    *,
    cutoff_bohr: float,
    maximum_work_entries: int = 750_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance-domain Becke value and exact one-direction JVP.

    Candidate selection is the same detached radius rule as
    :func:`becke_partition_weights_radius`; all continuous value and tangent
    algebra remains differentiable for the subsequent transpose.
    """

    if cutoff_bohr <= 0.0:
        raise ValueError("Becke distance cutoff must be positive")
    if grid_direction.shape != grid_coords.shape:
        raise ValueError("grid direction must match grid coordinates")
    if atom_direction.shape != atom_coords.shape:
        raise ValueError("atom direction must match atom coordinates")
    natm = int(atom_coords.shape[0])
    if natm == 1:
        return (
            torch.ones(len(grid_coords), dtype=grid_coords.dtype, device=grid_coords.device),
            torch.zeros(len(grid_coords), dtype=grid_coords.dtype, device=grid_coords.device),
        )
    value = grid_coords.new_empty(len(grid_coords))
    directional = grid_coords.new_empty(len(grid_coords))
    plan = becke_radius_candidate_buckets(
        grid_coords,
        atom_coords,
        parent,
        cutoff_bohr=cutoff_bohr,
        maximum_work_entries=maximum_work_entries,
    )
    for rows, candidates, valid, chunk_points in plan:
        bucket_values = []
        bucket_directionals = []
        for start in range(0, len(rows), chunk_points):
            stop = min(len(rows), start + chunk_points)
            local_value, local_directional = _becke_local_chunk_directional(
                grid_coords.index_select(0, rows[start:stop]),
                atom_coords,
                grid_direction.index_select(0, rows[start:stop]),
                atom_direction,
                a_matrix,
                candidates[start:stop],
                valid[start:stop],
            )
            bucket_values.append(local_value)
            bucket_directionals.append(local_directional)
        value = value.index_copy(0, rows, torch.cat(bucket_values))
        directional = directional.index_copy(
            0, rows, torch.cat(bucket_directionals)
        )
    return value, directional


def becke_partition_weights_local(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    parent: torch.Tensor,
    a_matrix: torch.Tensor,
    *,
    maximum_neighbors: int = 32,
    maximum_work_entries: int = 750_000,
) -> torch.Tensor:
    """Local fixed-domain Becke partition for large compact systems.

    Column zero is always the grid owner.  Remaining candidates are the
    nearest atoms to that owner, selected from detached geometry so the domain
    topology is fixed during a force/VJP.  The continuous Becke algebra inside
    the domain is unchanged and scales as ``Ngrid * maximum_neighbors**2``.
    """

    natm = int(atom_coords.shape[0])
    neighbors = min(natm, max(1, int(maximum_neighbors)))
    # Select candidates around each *point*, rather than around its owner.
    # Long radial grids can reach a neighboring chemical domain even when that
    # neighbor is far from the parent atom.  Point-local selection removes the
    # rare large errors of parent-local domains while keeping K bounded.
    distance = torch.cdist(grid_coords.detach(), atom_coords.detach())
    nearest = torch.topk(
        distance, neighbors, dim=-1, largest=False, sorted=True
    ).indices
    owner = parent[:, None]
    owner_present = nearest == owner
    missing_owner = ~owner_present.any(dim=-1)
    owner_column = owner_present.to(torch.int64).argmax(dim=-1)
    owner_column = torch.where(
        missing_owner,
        torch.full_like(owner_column, neighbors - 1),
        owner_column,
    )
    first = nearest[:, 0].clone()
    nearest[:, 0] = parent
    nearest[torch.arange(len(grid_coords), device=atom_coords.device), owner_column] = first
    neighbor_mask = torch.ones_like(nearest, dtype=torch.bool)
    chunk_points = max(1, int(maximum_work_entries) // (neighbors * neighbors))
    chunks = []
    differentiable = bool(
        torch.is_grad_enabled()
        and (grid_coords.requires_grad or atom_coords.requires_grad)
    )
    for start in range(0, len(grid_coords), chunk_points):
        local_coordinates = grid_coords[start : start + chunk_points]
        local_candidates = nearest[start : start + chunk_points]
        local_mask = neighbor_mask[start : start + chunk_points]
        if differentiable:
            chunks.append(
                checkpoint(
                    _becke_chunk_fn(grid_coords, local_candidates),
                    local_coordinates,
                    atom_coords,
                    a_matrix,
                    local_candidates,
                    local_mask,
                    use_reentrant=False,
                    determinism_check="none",
                )
            )
        else:
            chunks.append(
                _becke_chunk_fn(grid_coords, local_candidates)(
                    local_coordinates,
                    atom_coords,
                    a_matrix,
                    local_candidates,
                    local_mask,
                )
            )
    return torch.cat(chunks)


def becke_partition_weights(grid_coords, atom_coords, parent, a_matrix, eps: float = 1e-300):
    """Return the normalized Becke cell weight of each grid point's parent atom.

    grid_coords (ngrid, 3), atom_coords (natm, 3), parent (ngrid,) long,
    a_matrix (natm, natm) Treutler adjustment. Result: (ngrid,) in [0, 1].
    """
    natm = atom_coords.shape[0]
    if natm == 1:
        return torch.ones(
            len(grid_coords),
            dtype=atom_coords.dtype,
            device=atom_coords.device,
        )
    # The fully vectorized expression has an O(n_grid * n_atom^2) temporary
    # (``smooth`` and its two factor copies).  That is ideal for small
    # molecules but exceeds accelerator memory for W16 even though the final
    # partition is only O(n_grid).  Chunking points is algebraically exact,
    # remains differentiable through ``torch.cat``, and gives the medium/large
    # execution plans bounded working memory.
    # Backward recomputation happens while the learned controller and compact
    # endpoint buffers are live.  Use a materially smaller tile whenever the
    # partition participates in a geometry VJP; otherwise W30 can fit the
    # forward but run out of memory while replaying this exact algebra.
    differentiable_partition = bool(
        torch.is_grad_enabled()
        and (grid_coords.requires_grad or atom_coords.requires_grad)
    )
    maximum_pair_points = (
        750_000 if differentiable_partition else 8_000_000
    )
    pair_count = natm * (natm - 1) // 2
    if pair_count * len(grid_coords) > maximum_pair_points:
        chunk_points = max(1, maximum_pair_points // pair_count)
        chunks = []
        for start in range(0, len(grid_coords), chunk_points):
            local_coordinates = grid_coords[start : start + chunk_points]
            local_parent = parent[start : start + chunk_points]
            if differentiable_partition:
                chunks.append(
                    checkpoint(
                        becke_partition_weights,
                        local_coordinates,
                        atom_coords,
                        local_parent,
                        a_matrix,
                        use_reentrant=False,
                        determinism_check="none",
                    )
                )
            else:
                chunks.append(
                    becke_partition_weights(
                        local_coordinates,
                        atom_coords,
                        local_parent,
                        a_matrix,
                        eps=eps,
                    )
                )
        return torch.cat(chunks)
    # grid_dist[i, g] = |r_g - R_i|
    diff = grid_coords.unsqueeze(0) - atom_coords.unsqueeze(1)  # (natm, ngrid, 3)
    grid_dist = diff.norm(dim=-1)  # (natm, ngrid)
    pair = torch.tril_indices(
        natm, natm, offset=-1, device=atom_coords.device
    )
    atom_i, atom_j = pair
    pair_distance = (
        atom_coords[atom_i] - atom_coords[atom_j]
    ).norm(dim=-1)
    mu = (
        grid_dist[atom_i] - grid_dist[atom_j]
    ) / pair_distance.unsqueeze(-1)
    smooth = mu + a_matrix[atom_i, atom_j].unsqueeze(-1) * (
        1.0 - mu.square()
    )
    # Becke's cell-function iteration count (3 in the original scheme). Fewer
    # iterations give smoother, more overlapping cells; any count is still an
    # exact partition of unity.  Opt-in experiment knob; default unchanged.
    for _ in range(int(os.environ.get("MLES_BECKE_ITERATIONS", "3"))):
        smooth = 0.5 * smooth * (3.0 - smooth.square())

    # Each unordered pair contributes one multiplicative factor to each of its
    # atoms. A single scatter-product replaces the O(natom^2) Python loop and
    # its many tiny accelerator launches while preserving the exact formula.
    factor_atoms = torch.cat((atom_i, atom_j))
    factors = torch.cat(
        (0.5 * (1.0 - smooth), 0.5 * (1.0 + smooth)),
        dim=0,
    )
    if (
        atom_coords.requires_grad
        and torch.is_grad_enabled()
    ) or os.environ.get("MLES_DETERMINISTIC_BECKE_PRODUCT", "0") == "1":
        # ``scatter_reduce(prod)`` has no CUDA double backward when multiple
        # zero factors land on one atom. Force-loss training differentiates the
        # coordinate force once more with respect to model parameters, so use a
        # compact atom loop in that case. The number of atoms is small and each
        # product remains a single accelerator reduction.
        pbecke = torch.stack(
            [
                factors[factor_atoms == atom].prod(dim=0)
                for atom in range(natm)
            ],
            dim=0,
        )
    else:
        factor_index = factor_atoms.unsqueeze(-1).expand_as(factors)
        pbecke = torch.ones_like(grid_dist).scatter_reduce(
            0,
            factor_index,
            factors,
            reduce="prod",
            include_self=True,
        )

    total = pbecke.sum(dim=0).clamp_min(eps)  # (ngrid,)
    par_p = pbecke.gather(0, parent.unsqueeze(0)).squeeze(0)  # (ngrid,)
    return par_p / total


def becke_partition_weights_and_derivatives(
    grid_coords,
    atom_coords,
    parent,
    a_matrix,
    eps: float = 1e-300,
):
    """Parent Becke weights and explicit nuclear derivatives.

    The grid points move with ``parent``. Returns ``(weight, derivative)`` with
    derivative shape ``(natom, 3, ngrid)`` and no coordinate autograd. All
    product and quotient rules follow the same three-pass Becke/Treutler formula
    as :func:`becke_partition_weights`.
    """
    natm = atom_coords.shape[0]
    ng = grid_coords.shape[0]
    if natm == 1:
        return (
            torch.ones(
                ng,
                dtype=atom_coords.dtype,
                device=atom_coords.device,
            ),
            torch.zeros(
                1,
                3,
                ng,
                dtype=atom_coords.dtype,
                device=atom_coords.device,
            ),
        )
    diff = grid_coords.unsqueeze(0) - atom_coords.unsqueeze(1)
    grid_dist = diff.norm(dim=-1)
    grid_unit = diff / grid_dist.clamp_min(eps).unsqueeze(-1)

    # dr[i,g] / dR[A,x] = unit[i,g,x] (delta_parent,A - delta_i,A)
    atom_ids = torch.arange(natm, device=atom_coords.device)
    parent_delta = (
        parent.unsqueeze(0) == atom_ids.unsqueeze(1)
    ).to(atom_coords.dtype)
    center_delta = torch.eye(
        natm, dtype=atom_coords.dtype, device=atom_coords.device
    )
    dr = (
        parent_delta.unsqueeze(0)
        - center_delta.unsqueeze(-1)
    ).unsqueeze(2) * grid_unit.permute(0, 2, 1).unsqueeze(1)
    # dr has (distance-center i, derivative-atom A, xyz, grid)

    pair = torch.tril_indices(
        natm, natm, offset=-1, device=atom_coords.device
    )
    atom_i, atom_j = pair
    pair_vector = atom_coords[atom_i] - atom_coords[atom_j]
    pair_distance = pair_vector.norm(dim=-1)
    pair_unit = pair_vector / pair_distance.unsqueeze(-1)
    mu = (
        grid_dist[atom_i] - grid_dist[atom_j]
    ) / pair_distance.unsqueeze(-1)

    incidence = (
        torch.nn.functional.one_hot(atom_i, num_classes=natm)
        - torch.nn.functional.one_hot(atom_j, num_classes=natm)
    ).to(atom_coords.dtype)
    distance_derivative = (
        incidence.unsqueeze(-1) * pair_unit.unsqueeze(1)
    )
    dmu = (
        (dr[atom_i] - dr[atom_j])
        / pair_distance.reshape(-1, 1, 1, 1)
        - mu.reshape(-1, 1, 1, ng)
        * distance_derivative.unsqueeze(-1)
        / pair_distance.reshape(-1, 1, 1, 1)
    )

    adjustment = a_matrix[atom_i, atom_j].unsqueeze(-1)
    smooth = mu + adjustment * (1.0 - mu.square())
    dsmooth = (
        1.0 - 2.0 * adjustment * mu
    ).reshape(-1, 1, 1, ng) * dmu
    for _ in range(3):
        dsmooth = (
            1.5
            * (1.0 - smooth.square()).reshape(-1, 1, 1, ng)
            * dsmooth
        )
        smooth = 0.5 * smooth * (3.0 - smooth.square())

    factor_i = 0.5 * (1.0 - smooth)
    factor_j = 0.5 * (1.0 + smooth)
    dfactor_i = -0.5 * dsmooth
    dfactor_j = 0.5 * dsmooth
    factor_atoms = torch.cat((atom_i, atom_j))
    factors = torch.cat((factor_i, factor_j), dim=0)
    factor_derivatives = torch.cat(
        (dfactor_i, dfactor_j), dim=0
    )
    factor_index = factor_atoms.unsqueeze(-1).expand_as(factors)
    pbecke = torch.ones_like(grid_dist).scatter_reduce(
        0,
        factor_index,
        factors,
        reduce="prod",
        include_self=True,
    )

    # d product(f_k) = product(f_k) sum_k(df_k/f_k). Becke factors are
    # nonnegative; the signed clamp only protects points at a limiting zero.
    tiny = torch.finfo(atom_coords.dtype).tiny
    safe_factors = torch.where(
        factors.abs() < tiny,
        torch.where(
            factors < 0.0,
            factors.new_full((), -tiny),
            factors.new_full((), tiny),
        ),
        factors,
    )
    logarithmic_derivatives = factor_derivatives / safe_factors.reshape(
        -1, 1, 1, ng
    )
    dlog = torch.zeros(
        natm,
        natm,
        3,
        ng,
        dtype=atom_coords.dtype,
        device=atom_coords.device,
    ).index_add(0, factor_atoms, logarithmic_derivatives)
    dp = pbecke.reshape(natm, 1, 1, ng) * dlog

    total = pbecke.sum(0).clamp_min(eps)
    dtotal = dp.sum(0)
    grid_index = torch.arange(ng, device=atom_coords.device)
    numerator = pbecke[parent, grid_index]
    dnumerator = dp[parent, :, :, grid_index].permute(1, 2, 0)
    weight = numerator / total
    derivative = (
        dnumerator * total.reshape(1, 1, ng)
        - numerator.reshape(1, 1, ng) * dtotal
    ) / total.square().reshape(1, 1, ng)
    return weight, derivative


def becke_partition_weights_and_directional_derivatives(
    grid_coords,
    atom_coords,
    parent,
    a_matrix,
    directions,
    eps: float = 1e-300,
):
    """Parent Becke weights and native nuclear directional derivatives.

    ``directions`` has shape ``(ndirection, natom, 3)`` (or ``(natom, 3)``
    for one direction) and is expressed in the same coordinate units as
    ``atom_coords``. Grid points move with their parent atoms. The returned
    derivative has shape ``(ndirection, ngrid)`` and is evaluated directly;
    the full ``(natom, 3, ngrid)`` coordinate-response tensor is never
    materialized.
    """
    if directions.ndim == 2:
        directions = directions.unsqueeze(0)
    if (
        directions.ndim != 3
        or directions.shape[1:] != atom_coords.shape
    ):
        raise ValueError(
            "directions must have shape (ndirection, natom, 3)"
        )
    natm = atom_coords.shape[0]
    ng = grid_coords.shape[0]
    ndirection = directions.shape[0]
    if natm == 1:
        return (
            torch.ones(
                ng,
                dtype=atom_coords.dtype,
                device=atom_coords.device,
            ),
            torch.zeros(
                ndirection,
                ng,
                dtype=atom_coords.dtype,
                device=atom_coords.device,
            ),
        )

    directions = directions.to(
        dtype=atom_coords.dtype, device=atom_coords.device
    )
    diff = grid_coords.unsqueeze(0) - atom_coords.unsqueeze(1)
    grid_dist = diff.norm(dim=-1)
    grid_unit = diff / grid_dist.clamp_min(eps).unsqueeze(-1)
    grid_velocity = directions[:, parent, :]
    relative_velocity = (
        grid_velocity.unsqueeze(0)
        - directions.permute(1, 0, 2).unsqueeze(2)
    )
    distance_direction = torch.einsum(
        "igx,ikgx->ikg", grid_unit, relative_velocity
    )

    pair = torch.tril_indices(
        natm, natm, offset=-1, device=atom_coords.device
    )
    atom_i, atom_j = pair
    pair_vector = atom_coords[atom_i] - atom_coords[atom_j]
    pair_distance = pair_vector.norm(dim=-1)
    pair_unit = pair_vector / pair_distance.unsqueeze(-1)
    mu = (
        grid_dist[atom_i] - grid_dist[atom_j]
    ) / pair_distance.unsqueeze(-1)
    pair_distance_direction = torch.einsum(
        "px,kpx->kp",
        pair_unit,
        directions[:, atom_i] - directions[:, atom_j],
    )
    dmu = (
        distance_direction[atom_i] - distance_direction[atom_j]
    ) / pair_distance.reshape(-1, 1, 1)
    dmu = dmu - (
        mu.unsqueeze(1)
        * pair_distance_direction.transpose(0, 1).unsqueeze(-1)
        / pair_distance.reshape(-1, 1, 1)
    )

    adjustment = a_matrix[atom_i, atom_j].unsqueeze(-1)
    smooth = mu + adjustment * (1.0 - mu.square())
    dsmooth = (
        1.0 - 2.0 * adjustment * mu
    ).unsqueeze(1) * dmu
    for _ in range(3):
        dsmooth = (
            1.5 * (1.0 - smooth.square())
        ).unsqueeze(1) * dsmooth
        smooth = 0.5 * smooth * (3.0 - smooth.square())

    factor_i = 0.5 * (1.0 - smooth)
    factor_j = 0.5 * (1.0 + smooth)
    dfactor_i = -0.5 * dsmooth
    dfactor_j = 0.5 * dsmooth
    factor_atoms = torch.cat((atom_i, atom_j))
    factors = torch.cat((factor_i, factor_j), dim=0)
    factor_derivatives = torch.cat(
        (dfactor_i, dfactor_j), dim=0
    )
    factor_index = factor_atoms.unsqueeze(-1).expand_as(factors)
    pbecke = torch.ones_like(grid_dist).scatter_reduce(
        0,
        factor_index,
        factors,
        reduce="prod",
        include_self=True,
    )

    tiny = torch.finfo(atom_coords.dtype).tiny
    safe_factors = torch.where(
        factors.abs() < tiny,
        torch.where(
            factors < 0.0,
            factors.new_full((), -tiny),
            factors.new_full((), tiny),
        ),
        factors,
    )
    logarithmic_derivatives = (
        factor_derivatives / safe_factors.unsqueeze(1)
    )
    dlog = torch.zeros(
        natm,
        ndirection,
        ng,
        dtype=atom_coords.dtype,
        device=atom_coords.device,
    ).index_add(0, factor_atoms, logarithmic_derivatives)
    dp = pbecke.unsqueeze(1) * dlog

    total = pbecke.sum(0).clamp_min(eps)
    dtotal = dp.sum(0)
    grid_index = torch.arange(ng, device=atom_coords.device)
    numerator = pbecke[parent, grid_index]
    dnumerator = dp[parent, :, grid_index].transpose(0, 1)
    weight = numerator / total
    derivative = (
        dnumerator * total.unsqueeze(0)
        - numerator.unsqueeze(0) * dtotal
    ) / total.square().unsqueeze(0)
    return weight, derivative
