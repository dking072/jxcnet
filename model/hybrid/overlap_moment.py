"""Memory-bounded implicit differentiation for overlap-moment weights.

The P192 deformation exchange chart determines quadrature weights ``a`` by
matching the AO overlap matrix in the normalized point-product basis,

``((U U^T) ** 2 + ridge I) a = diag(U S U^T)``.

Differentiating a generic Cholesky factorization retains and differentiates a
large factorization graph.  Only the solution derivative is required for the
physical force.  This module supplies its exact implicit VJP while treating
the Cholesky factor as a numerical solver workspace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

__all__ = [
    "IterativeOverlapMomentTelemetry",
    "LocalOverlapMomentTelemetry",
    "OwnerBlockProductGramChart",
    "SparsePairFeatureChart",
    "SparsePairFeatureTelemetry",
    "compile_owner_block_product_gram_chart",
    "compile_sparse_pair_feature_chart",
    "compile_sparse_pair_feature_chart_from_csr_support",
    "fixed_residual_overlap_moment_weights",
    "iterative_overlap_moment_weights",
    "local_overlap_moment_weights",
    "overlap_moment_point_context",
    "overlap_moment_relative_residual",
    "overlap_moment_weights",
    "radially_screen_overlap_chart",
    "sparse_pair_feature_gram_action",
]


@dataclass(frozen=True)
class OwnerBlockProductGramChart:
    """Exact bounded-owner executor for a compact AO-product chart.

    Rows are grouped by their owning atom.  For every pair of owner blocks
    whose compact AO supports overlap, the product Gram block is evaluated as
    ``(C_A C_B.T)**2``.  No molecular point-by-point or AO-by-AO matrix is
    stored.  With fixed points per atom and a fixed AO-support radius, both
    work and storage are linear in system size.

    This Python implementation is the differentiable correctness path.  Its
    small dense owner blocks are deliberately suitable for later packing into
    a bucketed CUDA kernel without changing the algebra.
    """

    owner_rows: tuple[torch.Tensor, ...]
    owner_ao_support: tuple[torch.Tensor, ...]
    owner_pairs: tuple[tuple[int, int, torch.Tensor], ...]
    points: int
    ao_dimension: int

    def _validate(self, chart: torch.Tensor, point_owners: torch.Tensor) -> None:
        if chart.shape != (self.points, self.ao_dimension):
            raise ValueError("chart and owner-block Gram topology disagree")
        if point_owners.shape != (self.points,):
            raise ValueError("point ownership and owner-block Gram disagree")
        for index in (*self.owner_rows, *self.owner_ao_support):
            if index.dtype != torch.long or index.device != chart.device:
                raise ValueError("owner-block indices must be long on chart device")
        for _left, _right, common in self.owner_pairs:
            if common.dtype != torch.long or common.device != chart.device:
                raise ValueError("owner-pair AO indices must be long on chart device")

    def action(self, chart: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        """Return ``((chart chart.T)**2) vector`` by local owner blocks."""

        if vector.shape != (self.points,):
            raise ValueError("owner-block Gram vector must have shape (points,)")
        result = torch.zeros_like(vector)
        for left_owner, right_owner, common in self.owner_pairs:
            left_rows = self.owner_rows[left_owner]
            right_rows = self.owner_rows[right_owner]
            left = chart.index_select(0, left_rows).index_select(1, common)
            right = chart.index_select(0, right_rows).index_select(1, common)
            gram = (left @ right.mT).square()
            result = result.index_add(
                0,
                left_rows,
                gram @ vector.index_select(0, right_rows),
            )
            if left_owner != right_owner:
                result = result.index_add(
                    0,
                    right_rows,
                    gram.mT @ vector.index_select(0, left_rows),
                )
        return result

    def right(self, chart: torch.Tensor, overlap: torch.Tensor) -> torch.Tensor:
        """Return ``diag(chart overlap chart.T)`` using local AO domains."""

        if overlap.shape != (self.ao_dimension, self.ao_dimension):
            raise ValueError("overlap and owner-block Gram topology disagree")
        result = chart.new_zeros(self.points)
        for rows, support in zip(
            self.owner_rows, self.owner_ao_support, strict=True
        ):
            local = chart.index_select(0, rows).index_select(1, support)
            metric = overlap.index_select(0, support).index_select(1, support)
            values = torch.sum((local @ metric) * local, dim=-1)
            result = result.index_add(0, rows, values)
        return result


def compile_owner_block_product_gram_chart(
    chart: torch.Tensor,
    point_owners: torch.Tensor,
) -> OwnerBlockProductGramChart:
    """Compile exact owner/AO support metadata from a compact live chart."""

    if chart.ndim != 2:
        raise ValueError("chart must have shape (points, AO)")
    if point_owners.shape != (chart.shape[0],):
        raise ValueError("point owners must have shape (points,)")
    if point_owners.dtype != torch.long or point_owners.device != chart.device:
        raise ValueError("point owners must be long and share the chart device")
    atoms = int(point_owners.max()) + 1 if point_owners.numel() else 0
    owner_rows = tuple(
        torch.where(point_owners == atom)[0] for atom in range(atoms)
    )
    owner_ao_support = tuple(
        torch.where(
            torch.any(chart.detach().index_select(0, rows) != 0.0, dim=0)
        )[0]
        for rows in owner_rows
    )
    owner_pairs: list[tuple[int, int, torch.Tensor]] = []
    support_masks = []
    for support in owner_ao_support:
        mask = torch.zeros(
            chart.shape[1], dtype=torch.bool, device=chart.device
        )
        mask[support] = True
        support_masks.append(mask)
    for left in range(atoms):
        for right in range(left, atoms):
            common = torch.where(support_masks[left] & support_masks[right])[0]
            if common.numel():
                owner_pairs.append((left, right, common))
    return OwnerBlockProductGramChart(
        owner_rows=owner_rows,
        owner_ao_support=owner_ao_support,
        owner_pairs=tuple(owner_pairs),
        points=int(chart.shape[0]),
        ao_dimension=int(chart.shape[1]),
    )


def overlap_moment_relative_residual(
    chart: torch.Tensor,
    overlap: torch.Tensor,
    weights: torch.Tensor,
    *,
    ridge: float = 1.0e-4,
) -> torch.Tensor:
    r"""Return ``||M weights - b|| / ||b||`` without solving for weights.

    This is intended as a differentiable training constraint for a one-shot
    learned dualizer.  It performs one implicit product-Gram action, but no
    inverse, factorization, update, or iteration.  In particular, production
    inference need not evaluate this diagnostic at all.
    """

    _validate_inputs(chart, overlap, float(ridge))
    if weights.shape != (chart.shape[0],):
        raise ValueError("weights must have shape (points,)")
    if weights.device != chart.device or weights.dtype != chart.dtype:
        raise ValueError("weights and chart must share device/dtype")
    right = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
    moment = chart.mT @ (weights[:, None] * chart)
    action = torch.sum((chart @ moment) * chart, dim=-1)
    action = action + float(ridge) * weights
    tiny = torch.finfo(chart.dtype).tiny
    return (action - right).norm() / right.norm().clamp_min(tiny)


def overlap_moment_point_context(
    chart: torch.Tensor,
    overlap: torch.Tensor,
    native_weights: torch.Tensor,
    *,
    ridge: float = 1.0e-4,
) -> torch.Tensor:
    r"""Return one-shot pointwise context for a learned Gram-aware model.

    The returned columns are normalized versions of the overlap-moment right
    hand side ``b``, the native-measure action ``M w``, its residual
    ``b-Mw``, and the row sum ``M 1``.  Computing these quantities applies the
    product Gram operator exactly once.  It does *not* update a weight vector,
    solve a linear system, factor a matrix, or execute a data-dependent
    iteration.  A geometry network can therefore use the physical local
    conditioning information while retaining a one-shot inference graph.

    Normalization is by a differentiable RMS for each column, so the feature
    definition retains its complete geometry derivative for conservative
    force training.
    """

    _validate_inputs(chart, overlap, float(ridge))
    if native_weights.shape != (chart.shape[0],):
        raise ValueError("native weights must have shape (points,)")
    if (
        native_weights.device != chart.device
        or native_weights.dtype != chart.dtype
    ):
        raise ValueError("native weights and chart must share device and dtype")

    right = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
    native_moment = chart.mT @ (native_weights[:, None] * chart)
    native_action = torch.sum((chart @ native_moment) * chart, dim=-1)
    native_action = native_action + float(ridge) * native_weights
    unit_moment = chart.mT @ chart
    row_sum = torch.sum((chart @ unit_moment) * chart, dim=-1)
    row_sum = row_sum + float(ridge)
    values = torch.stack(
        (right, native_action, right - native_action, row_sum), dim=-1
    )
    epsilon = torch.finfo(values.dtype).eps
    scale = values.square().mean(dim=0).clamp_min(epsilon).sqrt()
    return values / scale[None]


def fixed_residual_overlap_moment_weights(
    chart: torch.Tensor,
    overlap: torch.Tensor | None,
    point_owners: torch.Tensor,
    *,
    iterations: int,
    ridge: float = 1.0e-4,
    damping: float = 1.0,
    identity_update_scale: float = 1.0,
    initial_weights: torch.Tensor | None = None,
    local_left_modes: torch.Tensor | None = None,
    local_right_modes: torch.Tensor | None = None,
    local_mode_coefficients: torch.Tensor | None = None,
    sparse_pair_features: SparsePairFeatureChart | None = None,
    sparse_overlap_metric_features: torch.Tensor | None = None,
    owner_block_gram: OwnerBlockProductGramChart | None = None,
) -> tuple[torch.Tensor, IterativeOverlapMomentTelemetry]:
    r"""Apply a fixed polynomial overlap-moment dualizer without a solve.

    The overlap-moment system is ``M a = b`` with the non-negative Gram
    matrix ``M_ij = (c_i . c_j)^2 + ridge delta_ij``.  Its row sum is a
    safe, geometry-dependent diagonal scale.  Starting from a learned or
    analytic local prediction ``a_0``, this routine executes the fixed map

    ``a_{t+1} = a_t + damping * P_t diag(M 1)^-1 (b - M a_t)``.

    By default ``P_t`` is the identity.  ``identity_update_scale`` exposes the
    coefficient of that full-space path so stability audits can distinguish it
    from the learned mode path.  Optional atom-local left/right mode
    matrices and per-layer coefficients add the equivariant low-rank map
    ``P_t = I + L diag(c_t) R.T``.  The modes must be grouped as
    ``[atom,point,mode]`` and the point rows must be an equally sized,
    owner-major prefix.  This remains a fixed local contraction rather than a
    numerical solve.

    There are no Cholesky factors, Krylov reductions, convergence tests, or
    data-dependent iteration counts.  It is therefore a deterministic-depth
    polynomial dualization whose ordinary autograd derivative is exactly the
    derivative of the executed algorithm.  With ``SparsePairFeatureChart``
    the Gram actions retain bounded-neighbour linear scaling.
    """

    if overlap is None:
        if chart.ndim != 2:
            raise ValueError("chart must have shape (points, AO)")
        if not ridge > 0.0:
            raise ValueError("ridge must be positive")
    else:
        _validate_inputs(chart, overlap, float(ridge))
    if iterations < 1:
        raise ValueError("fixed residual iterations must be positive")
    if not 0.0 < float(damping) <= 1.0:
        raise ValueError("fixed residual damping must lie in (0,1]")
    if not 0.0 <= float(identity_update_scale) <= 1.0:
        raise ValueError("identity update scale must lie in [0,1]")
    if point_owners.ndim != 1 or point_owners.shape[0] != chart.shape[0]:
        raise ValueError("point owners must have shape (points,)")
    if point_owners.dtype != torch.long or point_owners.device != chart.device:
        raise ValueError("point owners must be long and share the chart device")
    if initial_weights is not None:
        if initial_weights.shape != (chart.shape[0],):
            raise ValueError("initial weights must have shape (points,)")
        if initial_weights.device != chart.device or initial_weights.dtype != chart.dtype:
            raise ValueError("initial weights and chart must share device/dtype")
    mode_arguments = (local_left_modes, local_right_modes, local_mode_coefficients)
    if any(value is not None for value in mode_arguments):
        if any(value is None for value in mode_arguments):
            raise ValueError("all local mode preconditioner arguments are required")
        assert local_left_modes is not None
        assert local_right_modes is not None
        assert local_mode_coefficients is not None
        if local_left_modes.shape != local_right_modes.shape:
            raise ValueError("local left/right mode shapes differ")
        if local_left_modes.ndim not in (2, 3):
            raise ValueError(
                "local modes must have shape [point,mode] or [atom,point,mode]"
            )
        if local_left_modes.ndim == 2:
            if local_left_modes.shape[0] != chart.shape[0]:
                raise ValueError("flat local modes and point chart disagree")
            mode_count = local_left_modes.shape[-1]
        else:
            if local_left_modes.shape[0] * local_left_modes.shape[1] != chart.shape[0]:
                raise ValueError("local modes and owner-major point chart disagree")
            mode_count = local_left_modes.shape[-1]
        valid_coefficient_shapes = {
            (int(iterations), mode_count),
            (
                int(iterations),
                int(point_owners.max()) + 1 if point_owners.numel() else 0,
                mode_count,
            ),
        }
        if tuple(local_mode_coefficients.shape) not in valid_coefficient_shapes:
            raise ValueError(
                "local mode coefficients must have shape [layer,mode] or "
                "[layer,atom,mode]"
            )
    if sparse_pair_features is not None:
        sparse_pair_features._validate(chart)
    if owner_block_gram is not None:
        owner_block_gram._validate(chart, point_owners)
        if sparse_pair_features is not None:
            raise ValueError(
                "sparse pair features and owner-block Gram are mutually exclusive"
            )
    if sparse_overlap_metric_features is not None:
        if sparse_pair_features is None:
            raise ValueError("sparse overlap features require sparse pair topology")
        if sparse_overlap_metric_features.shape != (
            sparse_pair_features.unique_features,
        ):
            raise ValueError("sparse overlap features and pair topology disagree")
        if (
            sparse_overlap_metric_features.device != chart.device
            or sparse_overlap_metric_features.dtype != chart.dtype
        ):
            raise ValueError("sparse overlap features and chart must share device/dtype")
    elif overlap is None:
        raise ValueError(
            "an overlap matrix or sparse overlap metric features are required"
        )

    sparse_values = (
        None
        if sparse_pair_features is None
        else sparse_pair_features.values(chart)
    )

    def action(value: torch.Tensor) -> torch.Tensor:
        if owner_block_gram is not None:
            gram = owner_block_gram.action(chart, value)
        elif sparse_pair_features is None:
            gram = _implicit_gram_action(chart, value)
        else:
            gram = sparse_pair_features.action_from_values(sparse_values, value)
        return gram + float(ridge) * value

    if owner_block_gram is not None:
        assert overlap is not None
        right = owner_block_gram.right(chart, overlap)
    elif sparse_pair_features is None:
        assert overlap is not None
        right = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
    else:
        right = sparse_pair_features.right_from_metric_features(
            chart,
            (
                sparse_pair_features.metric_features_from_dense_overlap(
                    chart, overlap
                )
                if sparse_overlap_metric_features is None
                else sparse_overlap_metric_features
            ),
            feature_values=sparse_values,
        )
    row_sum = action(torch.ones_like(right)).clamp_min(
        torch.finfo(chart.dtype).tiny
    )
    weights = (
        right / row_sum if initial_weights is None else initial_weights
    )
    normalized_left = None
    normalized_right = None
    if local_left_modes is not None:
        epsilon = torch.finfo(chart.dtype).eps
        normalized_left = local_left_modes.to(chart).reshape(chart.shape[0], -1)
        normalized_right = local_right_modes.to(chart).reshape(chart.shape[0], -1)
        atoms = int(point_owners.max()) + 1 if point_owners.numel() else 0

        def normalize_by_owner(value: torch.Tensor) -> torch.Tensor:
            norm = value.new_zeros(atoms, value.shape[-1])
            norm.index_add_(0, point_owners, value.square())
            return value / norm.index_select(0, point_owners).clamp_min(epsilon).sqrt()

        normalized_left = normalize_by_owner(normalized_left)
        normalized_right = normalize_by_owner(normalized_right)
    for layer in range(int(iterations)):
        update = (right - action(weights)) / row_sum
        if normalized_left is not None:
            assert normalized_right is not None
            assert local_mode_coefficients is not None
            atoms = int(point_owners.max()) + 1 if point_owners.numel() else 0
            amplitudes = update.new_zeros(atoms, normalized_right.shape[-1])
            amplitudes.index_add_(
                0, point_owners, normalized_right * update[:, None]
            )
            coefficients = local_mode_coefficients[layer].to(chart)
            if coefficients.ndim == 1:
                amplitudes = amplitudes * coefficients[None]
            else:
                amplitudes = amplitudes * coefficients
            projected = (
                normalized_left
                * amplitudes.index_select(0, point_owners)
            ).sum(dim=-1)
            update = float(identity_update_scale) * update + projected
        else:
            update = float(identity_update_scale) * update
        weights = weights + float(damping) * update

    with torch.no_grad():
        residual = action(weights) - right
        relative_residual = float(
            residual.norm() / right.norm().clamp_min(torch.finfo(chart.dtype).tiny)
        )
    sparse_telemetry = (
        None if sparse_pair_features is None else sparse_pair_features.telemetry
    )
    atoms = int(point_owners.max()) + 1 if point_owners.numel() else 0
    return weights, IterativeOverlapMomentTelemetry(
        atoms=atoms,
        points=int(chart.shape[0]),
        ao_dimension=int(chart.shape[1]),
        iterations=int(iterations),
        block_jacobi_scalars=0,
        preconditioner="analytic-gram-row-sum",
        retained_directed_atom_edges=0,
        maximum_points_per_subdomain=0,
        dense_point_pair_scalars=0,
        relative_residual=relative_residual,
        gram_action=(
            "owner-block-point-gram"
            if owner_block_gram is not None
            else (
                "implicit-dense-ao-contractions"
                if sparse_telemetry is None
                else "sparse-symmetric-ao-pair-features"
            )
        ),
        retained_pair_feature_values=(
            0 if sparse_telemetry is None else sparse_telemetry.retained_pair_values
        ),
        unique_ao_pair_features=(
            0 if sparse_telemetry is None else sparse_telemetry.unique_features
        ),
        right_hand_side=(
            "owner-block-overlap-contraction"
            if owner_block_gram is not None
            else (
                "dense-overlap-contraction"
                if sparse_telemetry is None
                else "sparse-screened-overlap-features"
            )
        ),
    )


def _validate_inputs(
    chart: torch.Tensor,
    overlap: torch.Tensor,
    ridge: float,
) -> None:
    if chart.ndim != 2:
        raise ValueError("chart must have shape (points, AO)")
    if overlap.ndim != 2 or overlap.shape[0] != overlap.shape[1]:
        raise ValueError("overlap must be square")
    if chart.shape[1] != overlap.shape[0]:
        raise ValueError("chart and overlap AO dimensions differ")
    if chart.device != overlap.device or chart.dtype != overlap.dtype:
        raise ValueError("chart and overlap must share device and dtype")
    if not ridge > 0.0:
        raise ValueError("ridge must be positive")


def _solve(
    chart: torch.Tensor,
    overlap: torch.Tensor,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    point_overlap = chart @ chart.mT
    gram = point_overlap.square()
    gram.diagonal().add_(ridge)
    factor = torch.linalg.cholesky(gram)
    right = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
    weights = torch.cholesky_solve(right[:, None], factor)[:, 0]
    return weights, factor


class _OverlapMomentWeights(torch.autograd.Function):
    @staticmethod
    def forward(
        chart: torch.Tensor,
        overlap: torch.Tensor,
        ridge: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_inputs(chart, overlap, float(ridge))
        return _solve(chart, overlap, float(ridge))

    @staticmethod
    def setup_context(
        ctx: Any,
        inputs: tuple[torch.Tensor, torch.Tensor, float],
        output: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        chart, overlap, ridge = inputs
        weights, factor = output
        ctx.save_for_backward(chart, overlap, weights, factor)
        ctx.ridge = float(ridge)
        ctx.mark_non_differentiable(factor)

    @staticmethod
    def backward(
        ctx: Any,
        weights_cotangent: torch.Tensor | None,
        factor_cotangent: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        del factor_cotangent
        if weights_cotangent is None:
            return None, None, None

        chart, overlap, weights, factor = ctx.saved_tensors
        adjoint = torch.cholesky_solve(weights_cotangent[:, None], factor)[:, 0]

        # G = C o C, C = U U^T.  Only symmetric perturbations of G occur,
        # hence symmetrize -q a^T before propagating it into C and U.
        # Avoid reconstructing the forbidden point-pair matrix in the VJP.
        # For C=U U.T and G=C**2, the Gram contribution is
        # -2[diag(q) U (U.T diag(a) U) + diag(a) U (U.T diag(q) U)].
        weight_moment = chart.mT @ (weights[:, None] * chart)
        adjoint_moment = chart.mT @ (adjoint[:, None] * chart)
        chart_cotangent = -2.0 * (
            adjoint[:, None] * (chart @ weight_moment)
            + weights[:, None] * (chart @ adjoint_moment)
        )

        # b_p = u_p^T S u_p.  Keep the general S + S^T expression rather
        # than silently assuming exact bitwise symmetry of the live overlap.
        chart_cotangent = chart_cotangent + adjoint[:, None] * (
            chart @ (overlap + overlap.mT)
        )
        overlap_cotangent = chart.mT @ (adjoint[:, None] * chart)
        return chart_cotangent, overlap_cotangent, None


def overlap_moment_weights(
    chart: torch.Tensor,
    overlap: torch.Tensor,
    *,
    ridge: float = 1.0e-4,
    implicit_backward: bool = True,
) -> torch.Tensor:
    """Solve for global overlap-moment weights.

    ``implicit_backward=False`` is the ordinary differentiable-Cholesky
    authority.  The default returns exactly the same forward solution but
    uses the analytic implicit VJP, avoiding Cholesky-factor differentiation.
    """

    _validate_inputs(chart, overlap, float(ridge))
    if not implicit_backward:
        weights, _factor = _solve(chart, overlap, float(ridge))
        return weights
    weights, _factor = _OverlapMomentWeights.apply(chart, overlap, float(ridge))
    return weights


def _c2_cutoff(distance: torch.Tensor, cutoff: float, onset_fraction: float) -> torch.Tensor:
    onset = float(onset_fraction) * float(cutoff)
    reduced = ((distance - onset) / (float(cutoff) - onset)).clamp(0.0, 1.0)
    smoothstep = reduced**3 * (10.0 + reduced * (-15.0 + 6.0 * reduced))
    return torch.where(distance < float(cutoff), 1.0 - smoothstep, 0.0)


def radially_screen_overlap_chart(
    chart: torch.Tensor,
    point_coordinates: torch.Tensor,
    atom_positions: torch.Tensor,
    ao_owners: torch.Tensor,
    *,
    cutoff: float,
    onset_fraction: float = 0.8,
) -> torch.Tensor:
    """Apply a differentiable finite-support window to point/AO values.

    The window is one inside ``onset_fraction * cutoff`` and reaches zero with
    two zero derivatives at ``cutoff``.  AO ownership is discrete topology;
    chart values and both point/source coordinates remain live differentiable
    inputs.  This routine deliberately does not renormalize chart rows: the
    screened chart defines the approximate overlap moment and the downstream
    exchange representation consistently.
    """

    if chart.ndim != 2:
        raise ValueError("chart must have shape (points, AO)")
    if point_coordinates.shape != (chart.shape[0], 3):
        raise ValueError("point coordinates and chart rows disagree")
    if atom_positions.ndim != 2 or atom_positions.shape[-1] != 3:
        raise ValueError("atom positions must have shape (atoms,3)")
    if ao_owners.shape != (chart.shape[1],) or ao_owners.dtype != torch.long:
        raise ValueError("AO owners must be a long vector with one entry per AO")
    if any(
        value.device != chart.device or value.dtype != chart.dtype
        for value in (point_coordinates, atom_positions)
    ):
        raise ValueError("chart and radial-screen coordinates must share device/dtype")
    if ao_owners.device != chart.device:
        raise ValueError("AO owners and chart must share device")
    if not cutoff > 0.0:
        raise ValueError("cutoff must be positive")
    if not 0.0 < onset_fraction < 1.0:
        raise ValueError("onset fraction must lie strictly between zero and one")
    distances = torch.cdist(point_coordinates, atom_positions)
    windows = _c2_cutoff(distances, float(cutoff), float(onset_fraction))
    return chart * windows.index_select(1, ao_owners)


def _local_solve(
    chart: torch.Tensor,
    overlap: torch.Tensor,
    scales: torch.Tensor,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    point_overlap = chart @ chart.mT
    gram = scales[:, None] * point_overlap.square() * scales[None, :]
    gram.diagonal().add_(ridge)
    factor = torch.linalg.cholesky(gram)
    moments = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
    local_coordinates = torch.cholesky_solve(
        (scales * moments)[:, None], factor
    )[:, 0]
    weights = scales * local_coordinates
    return weights, factor, local_coordinates


class _LocalOverlapMomentWeights(torch.autograd.Function):
    """Implicit VJP for one smoothly weighted Schwarz subdomain."""

    @staticmethod
    def forward(
        chart: torch.Tensor,
        overlap: torch.Tensor,
        scales: torch.Tensor,
        ridge: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights, factor, _coordinates = _local_solve(
            chart, overlap, scales, float(ridge)
        )
        return weights, factor

    @staticmethod
    def setup_context(
        ctx: Any,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float],
        output: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        chart, overlap, scales, ridge = inputs
        weights, factor = output
        # Avoid dividing by a cutoff scale which can be exactly zero.  The
        # local coordinates are inexpensive to reconstruct with the retained
        # factor and are required by the implicit adjoint below.
        moments = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
        coordinates = torch.cholesky_solve(
            (scales * moments)[:, None], factor
        )[:, 0]
        ctx.save_for_backward(chart, overlap, scales, weights, factor, coordinates)
        ctx.ridge = float(ridge)
        ctx.mark_non_differentiable(factor)

    @staticmethod
    def backward(
        ctx: Any,
        weights_cotangent: torch.Tensor | None,
        factor_cotangent: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        del factor_cotangent
        if weights_cotangent is None:
            return None, None, None, None

        chart, overlap, scales, _weights, factor, coordinates = ctx.saved_tensors
        point_overlap = chart @ chart.mT
        moments = torch.einsum("pi,ij,pj->p", chart, overlap, chart)

        # a = D y, (D G D + ridge I)y = D b.  Propagate the direct D
        # dependence first, then solve the symmetric adjoint system.
        scales_cotangent = weights_cotangent * coordinates
        coordinate_cotangent = scales * weights_cotangent
        adjoint = torch.cholesky_solve(coordinate_cotangent[:, None], factor)[:, 0]

        system_cotangent = -0.5 * (
            adjoint[:, None] * coordinates[None, :]
            + coordinates[:, None] * adjoint[None, :]
        )
        gram_cotangent = scales[:, None] * system_cotangent * scales[None, :]
        scales_cotangent = scales_cotangent + adjoint * moments
        scales_cotangent = scales_cotangent + 2.0 * (
            (system_cotangent * point_overlap.square()) @ scales
        )

        moment_cotangent = scales * adjoint
        point_overlap_cotangent = 2.0 * point_overlap * gram_cotangent
        chart_cotangent = 2.0 * (point_overlap_cotangent @ chart)
        chart_cotangent = chart_cotangent + moment_cotangent[:, None] * (
            chart @ (overlap + overlap.mT)
        )
        overlap_cotangent = chart.mT @ (moment_cotangent[:, None] * chart)
        return chart_cotangent, overlap_cotangent, scales_cotangent, None


@dataclass(frozen=True)
class LocalOverlapMomentTelemetry:
    """Work certificate for one atom-local overlap-moment solve."""

    atoms: int
    points: int
    subdomains: int
    retained_directed_atom_edges: int
    maximum_atoms_per_subdomain: int
    maximum_points_per_subdomain: int
    sum_subdomain_points_squared: int
    sum_subdomain_points_cubed: int

    def as_dict(self) -> dict[str, int | str]:
        return {
            "algorithm": "smooth-overlapping-atom-schwarz",
            "atoms": self.atoms,
            "points": self.points,
            "subdomains": self.subdomains,
            "retained_directed_atom_edges": self.retained_directed_atom_edges,
            "maximum_atoms_per_subdomain": self.maximum_atoms_per_subdomain,
            "maximum_points_per_subdomain": self.maximum_points_per_subdomain,
            "sum_subdomain_points_squared": self.sum_subdomain_points_squared,
            "sum_subdomain_points_cubed": self.sum_subdomain_points_cubed,
        }


def local_overlap_moment_weights(
    chart: torch.Tensor,
    overlap: torch.Tensor,
    point_owners: torch.Tensor,
    atom_positions: torch.Tensor,
    *,
    cutoff: float,
    onset_fraction: float = 0.8,
    ridge: float = 1.0e-4,
    implicit_backward: bool = True,
) -> tuple[torch.Tensor, LocalOverlapMomentTelemetry]:
    """Approximate global weights with smoothly overlapping local solves.

    Each atom owns the output weights of its chart rows.  Its Schwarz
    subdomain contains rows owned by atoms inside ``cutoff``.  Neighbor rows
    are multiplied by a C2 window before solving the local normal equations;
    the central atom has unit weight.  At the cutoff a neighbor therefore
    enters or leaves with zero value and two zero derivatives.

    With a fixed number of chart rows per atom, finite cutoff, and bounded
    neighbor count, both factor storage and solve work are ``O(N)``.  This
    routine deliberately never constructs the global point-by-point Gram.
    The current dense AO columns remain an independent implementation-level
    scaling issue; a production realization must store each chart row in
    finite-support AO shell blocks.
    """

    _validate_inputs(chart, overlap, float(ridge))
    if point_owners.ndim != 1 or point_owners.shape[0] != chart.shape[0]:
        raise ValueError("point owners must have shape (points,)")
    if point_owners.dtype != torch.long or point_owners.device != chart.device:
        raise ValueError("point owners must be long and share the chart device")
    if atom_positions.ndim != 2 or atom_positions.shape[-1] != 3:
        raise ValueError("atom positions must have shape (atoms,3)")
    if atom_positions.device != chart.device or atom_positions.dtype != chart.dtype:
        raise ValueError("atom positions and chart must share device/dtype")
    if not cutoff > 0.0:
        raise ValueError("cutoff must be positive")
    if not 0.0 < onset_fraction < 1.0:
        raise ValueError("onset fraction must lie strictly between zero and one")
    atoms = int(atom_positions.shape[0])
    if point_owners.numel() and (
        int(point_owners.min()) < 0 or int(point_owners.max()) >= atoms
    ):
        raise ValueError("point owner lies outside the atom inventory")

    distances = torch.cdist(atom_positions, atom_positions)
    windows = _c2_cutoff(distances, float(cutoff), float(onset_fraction))
    # Topology is a control-flow object.  Detaching only the eligibility test
    # does not detach the physical C2 window used in each selected solve.
    candidates = distances.detach() < float(cutoff)
    output = chart.new_empty(chart.shape[0])
    retained_edges = 0
    maximum_atoms = 0
    maximum_points = 0
    sum_squared = 0
    sum_cubed = 0
    for atom in range(atoms):
        neighbor_atoms = torch.where(candidates[atom])[0]
        selected = torch.isin(point_owners, neighbor_atoms)
        local_rows = torch.where(selected)[0]
        central_rows = torch.where(point_owners == atom)[0]
        if central_rows.numel() == 0:
            continue
        local_chart = chart.index_select(0, local_rows)
        local_scales = windows[atom].index_select(
            0, point_owners.index_select(0, local_rows)
        )
        if implicit_backward:
            local_weights, _factor = _LocalOverlapMomentWeights.apply(
                local_chart, overlap, local_scales, float(ridge)
            )
        else:
            local_weights, _factor, _coordinates = _local_solve(
                local_chart, overlap, local_scales, float(ridge)
            )
        # ``local_rows`` is owner-major only by accident for the current P192
        # selection.  Preserve the generic mapping explicitly.
        central_local = torch.where(
            point_owners.index_select(0, local_rows) == atom
        )[0]
        output = output.index_copy(
            0, central_rows, local_weights.index_select(0, central_local)
        )
        local_atoms = int(neighbor_atoms.numel())
        local_points = int(local_rows.numel())
        retained_edges += local_atoms
        maximum_atoms = max(maximum_atoms, local_atoms)
        maximum_points = max(maximum_points, local_points)
        sum_squared += local_points**2
        sum_cubed += local_points**3

    return output, LocalOverlapMomentTelemetry(
        atoms=atoms,
        points=int(chart.shape[0]),
        subdomains=atoms,
        retained_directed_atom_edges=retained_edges,
        maximum_atoms_per_subdomain=maximum_atoms,
        maximum_points_per_subdomain=maximum_points,
        sum_subdomain_points_squared=sum_squared,
        sum_subdomain_points_cubed=sum_cubed,
    )


def _implicit_gram_action(chart: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Apply ``(chart @ chart.T)**2`` without a point-pair matrix."""

    ao_moment = chart.mT @ (vector[:, None] * chart)
    return torch.einsum("pi,ij,pj->p", chart, ao_moment, chart)


@dataclass(frozen=True)
class SparsePairFeatureTelemetry:
    """Storage certificate for the exact sparse AO-pair feature chart."""

    points: int
    ao_dimension: int
    retained_ao_values: int
    formal_ao_values: int
    retained_pair_values: int
    formal_pair_values: int
    unique_ao_pair_features: int

    def as_dict(self) -> dict[str, int | float | str]:
        return {
            "algorithm": "sparse-symmetric-ao-pair-features",
            "points": self.points,
            "ao_dimension": self.ao_dimension,
            "retained_ao_values": self.retained_ao_values,
            "formal_ao_values": self.formal_ao_values,
            "ao_value_fraction": self.retained_ao_values / self.formal_ao_values,
            "retained_pair_values": self.retained_pair_values,
            "formal_pair_values": self.formal_pair_values,
            "pair_value_fraction": self.retained_pair_values / self.formal_pair_values,
            "unique_ao_pair_features": self.unique_ao_pair_features,
        }


@dataclass(frozen=True)
class SparsePairFeatureChart:
    """Topology for ``F`` where ``F F.T = (U U.T)**2`` exactly.

    Every row stores the nonzero symmetric AO-pair products

    ``U[p,i]**2`` and ``sqrt(2) U[p,i] U[p,j]`` for ``i < j``.

    Consequently ``F[p] @ F[q] = (U[p] @ U[q])**2``.  The topology tensors
    are nondifferentiable support metadata while the feature values are
    reconstructed from the live ``chart`` on every action, preserving its
    geometry derivative.
    """

    point_indices: torch.Tensor
    feature_indices: torch.Tensor
    feature_left_ao_indices: torch.Tensor
    feature_right_ao_indices: torch.Tensor
    row_offsets: torch.Tensor
    points: int
    ao_dimension: int
    unique_features: int
    telemetry: SparsePairFeatureTelemetry

    def _validate(self, chart: torch.Tensor) -> None:
        if chart.shape != (self.points, self.ao_dimension):
            raise ValueError("chart and sparse pair-feature topology disagree")
        for index in (
            self.point_indices,
            self.feature_indices,
            self.feature_left_ao_indices,
            self.feature_right_ao_indices,
            self.row_offsets,
        ):
            if index.device != chart.device or index.dtype != torch.long:
                raise ValueError("pair-feature indices must be long on chart device")

    def values(
        self, chart: torch.Tensor, entries: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._validate(chart)
        point_indices = (
            self.point_indices
            if entries is None
            else self.point_indices.index_select(0, entries)
        )
        feature_indices = (
            self.feature_indices
            if entries is None
            else self.feature_indices.index_select(0, entries)
        )
        left_indices = self.feature_left_ao_indices.index_select(
            0, feature_indices
        )
        right_indices = self.feature_right_ao_indices.index_select(
            0, feature_indices
        )
        values = chart[point_indices, left_indices] * chart[
            point_indices, right_indices
        ]
        off_diagonal = left_indices != right_indices
        return values * torch.where(
            off_diagonal,
            values.new_tensor(2.0).sqrt(),
            values.new_tensor(1.0),
        )

    def action(self, chart: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        """Return ``F @ (F.T @ vector)`` using gather/index-add only."""

        self._validate(chart)
        return self.action_from_values(self.values(chart), vector)

    def action_from_values(
        self, feature_values: torch.Tensor, vector: torch.Tensor
    ) -> torch.Tensor:
        """Apply the Gram while reusing precomputed live feature values."""

        if feature_values.shape != self.point_indices.shape:
            raise ValueError("sparse pair-feature values and topology disagree")
        if vector.shape != (self.points,):
            raise ValueError("pair-feature vector must have shape (points,)")
        if (
            vector.device != feature_values.device
            or vector.dtype != feature_values.dtype
        ):
            raise ValueError("pair-feature vector and values must share device/dtype")
        feature_moment = torch.zeros(
            self.unique_features,
            dtype=feature_values.dtype,
            device=feature_values.device,
        ).index_add(
            0,
            self.feature_indices,
            feature_values * vector.index_select(0, self.point_indices),
        )
        return torch.zeros(
            self.points,
            dtype=feature_values.dtype,
            device=feature_values.device,
        ).index_add(
            0,
            self.point_indices,
            feature_values * feature_moment.index_select(0, self.feature_indices),
        )

    def metric_features_from_dense_overlap(
        self, chart: torch.Tensor, overlap: torch.Tensor
    ) -> torch.Tensor:
        """Gather the active symmetric metric entries from a dense authority."""

        self._validate(chart)
        if overlap.shape != (self.ao_dimension, self.ao_dimension):
            raise ValueError("overlap and sparse pair-feature topology disagree")
        if overlap.device != chart.device or overlap.dtype != chart.dtype:
            raise ValueError("overlap and chart must share device/dtype")
        diagonal = self.feature_left_ao_indices == self.feature_right_ao_indices
        left_right = overlap[
            self.feature_left_ao_indices, self.feature_right_ao_indices
        ]
        right_left = overlap[
            self.feature_right_ao_indices, self.feature_left_ao_indices
        ]
        return torch.where(
            diagonal,
            left_right,
            (left_right + right_left) / overlap.new_tensor(2.0).sqrt(),
        )

    def right_from_metric_features(
        self,
        chart: torch.Tensor,
        metric_features: torch.Tensor,
        *,
        feature_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the RHS from only screened two-center AO-pair overlaps.

        ``metric_features`` follows the topology's unique symmetric AO-pair
        ordering.  This is the production path: no dense AO by AO overlap is
        required once a screened one-electron backend supplies these values.
        """

        self._validate(chart)
        if metric_features.shape != (self.unique_features,):
            raise ValueError("sparse overlap features and pair topology disagree")
        if metric_features.device != chart.device or metric_features.dtype != chart.dtype:
            raise ValueError("sparse overlap features and chart must share device/dtype")
        values = self.values(chart) if feature_values is None else feature_values
        if values.shape != self.point_indices.shape:
            raise ValueError("sparse pair-feature values and topology disagree")
        return torch.zeros(
            self.points, dtype=chart.dtype, device=chart.device
        ).index_add(
            0,
            self.point_indices,
            values * metric_features.index_select(0, self.feature_indices),
        )

    def right(self, chart: torch.Tensor, overlap: torch.Tensor) -> torch.Tensor:
        """Dense-overlap authority bridge for ``diag(U S U.T)``."""

        return self.right_from_metric_features(
            chart, self.metric_features_from_dense_overlap(chart, overlap)
        )

    def dense_rows(
        self,
        chart: torch.Tensor,
        rows: torch.Tensor,
        *,
        feature_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Materialize only one bounded row block of ``F`` for a preconditioner."""

        self._validate(chart)
        if rows.ndim != 1 or rows.dtype != torch.long or rows.device != chart.device:
            raise ValueError("selected pair-feature rows must be long on chart device")
        entry_parts = [
            torch.arange(
                int(self.row_offsets[int(row)]),
                int(self.row_offsets[int(row) + 1]),
                dtype=torch.long,
                device=chart.device,
            )
            for row in rows.detach().cpu().tolist()
        ]
        if not entry_parts:
            return chart.new_empty((0, 0))
        entries = torch.cat(entry_parts)
        entry_features = self.feature_indices.index_select(0, entries)
        _features, inverse = torch.unique(
            entry_features, sorted=True, return_inverse=True
        )
        counts = self.row_offsets.index_select(0, rows + 1) - self.row_offsets.index_select(
            0, rows
        )
        local_rows = torch.repeat_interleave(
            torch.arange(rows.numel(), device=chart.device), counts
        )
        values = (
            self.values(chart, entries)
            if feature_values is None
            else feature_values.index_select(0, entries)
        )
        result = chart.new_zeros((rows.numel(), int(_features.numel())))
        return result.index_put((local_rows, inverse), values)


def compile_sparse_pair_feature_chart(
    chart: torch.Tensor,
    *,
    support_threshold: float = 0.0,
    maximum_pair_values: int | None = None,
) -> SparsePairFeatureChart:
    """Compile exact AO-pair features for the retained chart support.

    A zero threshold is mathematically exact when the input chart already has
    exact finite support.  A positive threshold is an explicitly approximate
    screening experiment and must be qualified independently.  This dense-
    chart convenience wrapper discovers support on the chart device.  A
    persistent shell planner should call
    :func:`compile_sparse_pair_feature_chart_from_csr_support` directly.
    """

    if chart.ndim != 2:
        raise ValueError("chart must have shape (points, AO)")
    if support_threshold < 0.0:
        raise ValueError("support threshold must be non-negative")
    if maximum_pair_values is not None and maximum_pair_values < 1:
        raise ValueError("maximum pair-feature count must be positive")
    points, ao_dimension = map(int, chart.shape)
    support = chart.detach().abs() > float(support_threshold)
    support_points, support_ao_indices = torch.where(support)
    support_counts = torch.bincount(support_points, minlength=points)
    row_offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.long, device=chart.device),
            torch.cumsum(support_counts, dim=0),
        )
    )
    return compile_sparse_pair_feature_chart_from_csr_support(
        support_ao_indices,
        row_offsets,
        ao_dimension=ao_dimension,
        maximum_pair_values=maximum_pair_values,
    )


def compile_sparse_pair_feature_chart_from_csr_support(
    ao_indices: torch.Tensor,
    row_offsets: torch.Tensor,
    *,
    ao_dimension: int,
    maximum_pair_values: int | None = None,
) -> SparsePairFeatureChart:
    """Compile pair features from persistent point/AO CSR support metadata.

    ``ao_indices[row_offsets[p]:row_offsets[p+1]]`` must contain the sorted,
    unique AO support of point ``p``.  Topology tensors remain on the input
    device and use a bounded triangular template, so fixed per-row support
    gives linear topology work and storage.  Only scalar validation/sizing
    values synchronize to the host; no dense point/AO mask, bulk host
    transfer, or Python loop over points is required by this production API.
    """

    if ao_indices.ndim != 1 or ao_indices.dtype != torch.long:
        raise ValueError("AO support indices must be one-dimensional long")
    if row_offsets.ndim != 1 or row_offsets.dtype != torch.long:
        raise ValueError("CSR row offsets must be one-dimensional long")
    if ao_indices.device != row_offsets.device:
        raise ValueError("AO support indices and row offsets must share device")
    if row_offsets.numel() < 2:
        raise ValueError("CSR support requires at least one point")
    if ao_dimension < 1:
        raise ValueError("AO dimension must be positive")
    if maximum_pair_values is not None and maximum_pair_values < 1:
        raise ValueError("maximum pair-feature count must be positive")
    if int(row_offsets[0]) != 0 or int(row_offsets[-1]) != ao_indices.numel():
        raise ValueError("CSR row offsets do not span the AO support indices")
    support_counts = row_offsets[1:] - row_offsets[:-1]
    if bool(torch.any(support_counts < 0)):
        raise ValueError("CSR row offsets must be nondecreasing")
    if ao_indices.numel() == 0:
        raise ValueError("sparse pair-feature chart has empty support")
    if int(ao_indices.min()) < 0 or int(ao_indices.max()) >= ao_dimension:
        raise ValueError("AO support index lies outside the AO dimension")
    support_points = torch.repeat_interleave(
        torch.arange(
            support_counts.numel(), dtype=torch.long, device=ao_indices.device
        ),
        support_counts,
    )
    if ao_indices.numel() > 1:
        same_row = support_points[1:] == support_points[:-1]
        if bool(torch.any(same_row & (ao_indices[1:] <= ao_indices[:-1]))):
            raise ValueError("AO support indices must be sorted and unique per row")

    projected_pair_values = int(
        torch.sum(support_counts * (support_counts + 1) // 2).item()
    )
    if (
        maximum_pair_values is not None
        and projected_pair_values > maximum_pair_values
    ):
        raise MemoryError(
            f"sparse pair chart requires {projected_pair_values} entries, above "
            f"the hard limit {maximum_pair_values}"
        )
    points = int(support_counts.numel())
    pair_counts = support_counts * (support_counts + 1) // 2
    pair_row_offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.long, device=ao_indices.device),
            torch.cumsum(pair_counts, dim=0),
        )
    )
    point_indices = torch.repeat_interleave(
        torch.arange(points, dtype=torch.long, device=ao_indices.device),
        pair_counts,
    )
    local_pair_index = torch.arange(
        projected_pair_values, dtype=torch.long, device=ao_indices.device
    ) - pair_row_offsets.index_select(0, point_indices)
    local_support = support_counts.index_select(0, point_indices)
    # Invert c(i)=i*(2*k-i+1)/2, the number of row-major upper-triangle
    # entries preceding local row i.  Float64 is exact enough for any
    # practically representable AO support count; the integer reconstruction
    # below preserves the original torch.triu_indices ordering.
    discriminant = (
        (2 * local_support + 1).square() - 8 * local_pair_index
    ).to(torch.float64)
    local_left = torch.floor(
        ((2 * local_support + 1).to(torch.float64) - discriminant.sqrt()) / 2.0
    ).to(torch.long)
    preceding = local_left * (2 * local_support - local_left + 1) // 2
    local_right = local_left + local_pair_index - preceding
    support_starts = row_offsets.index_select(0, point_indices)
    left_ao_indices = ao_indices.index_select(0, support_starts + local_left)
    right_ao_indices = ao_indices.index_select(0, support_starts + local_right)
    pair_keys = left_ao_indices * ao_dimension + right_ao_indices
    unique_keys, feature_indices = torch.unique(
        pair_keys, sorted=True, return_inverse=True
    )
    retained_pairs = int(point_indices.numel())
    formal_pairs_per_point = ao_dimension * (ao_dimension + 1) // 2
    telemetry = SparsePairFeatureTelemetry(
        points=points,
        ao_dimension=ao_dimension,
        retained_ao_values=int(ao_indices.numel()),
        formal_ao_values=points * ao_dimension,
        retained_pair_values=retained_pairs,
        formal_pair_values=points * formal_pairs_per_point,
        unique_ao_pair_features=int(unique_keys.numel()),
    )
    return SparsePairFeatureChart(
        point_indices=point_indices,
        feature_indices=feature_indices,
        feature_left_ao_indices=unique_keys // ao_dimension,
        feature_right_ao_indices=unique_keys % ao_dimension,
        row_offsets=pair_row_offsets,
        points=points,
        ao_dimension=ao_dimension,
        unique_features=int(unique_keys.numel()),
        telemetry=telemetry,
    )


def sparse_pair_feature_gram_action(
    chart: torch.Tensor,
    vector: torch.Tensor,
    topology: SparsePairFeatureChart,
) -> torch.Tensor:
    """Apply the point Gram through an exact sparse symmetric feature chart."""

    return topology.action(chart, vector)


def _preconditioner_factors(
    chart: torch.Tensor,
    point_owners: torch.Tensor,
    ridge: float,
    atom_positions: torch.Tensor | None,
    schwarz_cutoff: float | None,
    sparse_pair_features: SparsePairFeatureChart | None = None,
    sparse_pair_values: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    blocks = []
    atoms = int(point_owners.max()) + 1 if point_owners.numel() else 0
    for atom in range(atoms):
        if schwarz_cutoff is None:
            local_atoms = torch.as_tensor(
                [atom], dtype=torch.long, device=point_owners.device
            )
        else:
            assert atom_positions is not None
            local_atoms = torch.where(
                torch.linalg.vector_norm(atom_positions - atom_positions[atom], dim=-1)
                < float(schwarz_cutoff)
            )[0]
        rows = torch.where(torch.isin(point_owners, local_atoms))[0]
        if sparse_pair_features is None:
            local = chart.index_select(0, rows)
            gram = (local @ local.mT).square()
        else:
            local_features = sparse_pair_features.dense_rows(
                chart, rows, feature_values=sparse_pair_values
            )
            gram = local_features @ local_features.mT
        gram.diagonal().add_(ridge)
        blocks.append((rows, torch.linalg.cholesky(gram)))
    return tuple(blocks)


def _apply_preconditioner(
    value: torch.Tensor,
    factors: tuple[tuple[torch.Tensor, torch.Tensor], ...],
) -> torch.Tensor:
    result = torch.zeros_like(value)
    for rows, factor in factors:
        local = torch.cholesky_solve(
            value.index_select(0, rows)[:, None], factor
        )[:, 0]
        result = result.index_add(0, rows, local)
    return result


def _pcg_solve(
    chart: torch.Tensor,
    right: torch.Tensor,
    point_owners: torch.Tensor,
    *,
    ridge: float,
    iterations: int,
    atom_positions: torch.Tensor | None = None,
    schwarz_cutoff: float | None = None,
    initial_weights: torch.Tensor | None = None,
    sparse_pair_features: SparsePairFeatureChart | None = None,
    sparse_pair_values: torch.Tensor | None = None,
) -> torch.Tensor:
    factors = _preconditioner_factors(
        chart,
        point_owners,
        ridge,
        atom_positions,
        schwarz_cutoff,
        sparse_pair_features,
        sparse_pair_values,
    )

    def action(value: torch.Tensor) -> torch.Tensor:
        gram = (
            _implicit_gram_action(chart, value)
            if sparse_pair_features is None
            else (
                sparse_pair_features.action(chart, value)
                if sparse_pair_values is None
                else sparse_pair_features.action_from_values(
                    sparse_pair_values, value
                )
            )
        )
        return gram + ridge * value

    solution = (
        _apply_preconditioner(right, factors)
        if initial_weights is None
        else initial_weights
    )
    residual = right - action(solution)
    preconditioned = _apply_preconditioner(residual, factors)
    direction = preconditioned
    inner = torch.dot(residual, preconditioned)
    epsilon = torch.finfo(chart.dtype).tiny
    for _iteration in range(iterations):
        action_direction = action(direction)
        step = inner / torch.dot(direction, action_direction).clamp_min(epsilon)
        solution = solution + step * direction
        residual = residual - step * action_direction
        next_preconditioned = _apply_preconditioner(residual, factors)
        next_inner = torch.dot(residual, next_preconditioned)
        ratio = next_inner / inner.clamp_min(epsilon)
        direction = next_preconditioned + ratio * direction
        preconditioned = next_preconditioned
        inner = next_inner
    return solution


class _IterativeOverlapMomentWeights(torch.autograd.Function):
    """Implicit adjoint for converged matrix-free overlap-moment PCG."""

    @staticmethod
    def forward(
        chart: torch.Tensor,
        overlap: torch.Tensor,
        point_owners: torch.Tensor,
        atom_positions: torch.Tensor,
        initial_weights: torch.Tensor,
        ridge: float,
        iterations: int,
        schwarz_cutoff: float,
    ) -> torch.Tensor:
        right = torch.einsum("pi,ij,pj->p", chart, overlap, chart)
        return _pcg_solve(
            chart,
            right,
            point_owners,
            ridge=float(ridge),
            iterations=int(iterations),
            atom_positions=(None if atom_positions.numel() == 0 else atom_positions),
            schwarz_cutoff=(
                None if float(schwarz_cutoff) <= 0.0 else float(schwarz_cutoff)
            ),
            initial_weights=(None if initial_weights.numel() == 0 else initial_weights),
        )

    @staticmethod
    def setup_context(
        ctx: Any,
        inputs: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            float,
            int,
            float,
        ],
        output: torch.Tensor,
    ) -> None:
        (
            chart,
            overlap,
            point_owners,
            atom_positions,
            initial_weights,
            ridge,
            iterations,
            cutoff,
        ) = inputs
        ctx.save_for_backward(
            chart, overlap, point_owners, atom_positions, initial_weights, output
        )
        ctx.ridge = float(ridge)
        ctx.iterations = int(iterations)
        ctx.schwarz_cutoff = None if float(cutoff) <= 0.0 else float(cutoff)

    @staticmethod
    def backward(
        ctx: Any, weights_cotangent: torch.Tensor | None
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        if weights_cotangent is None:
            return None, None, None, None, None, None, None, None
        (
            chart,
            overlap,
            point_owners,
            atom_positions,
            _initial,
            weights,
        ) = ctx.saved_tensors
        adjoint = _pcg_solve(
            chart,
            weights_cotangent,
            point_owners,
            ridge=ctx.ridge,
            iterations=ctx.iterations,
            atom_positions=(None if atom_positions.numel() == 0 else atom_positions),
            schwarz_cutoff=ctx.schwarz_cutoff,
        )
        weight_moment = chart.mT @ (weights[:, None] * chart)
        adjoint_moment = chart.mT @ (adjoint[:, None] * chart)
        chart_cotangent = -2.0 * (
            adjoint[:, None] * (chart @ weight_moment)
            + weights[:, None] * (chart @ adjoint_moment)
        )
        chart_cotangent = chart_cotangent + adjoint[:, None] * (
            chart @ (overlap + overlap.mT)
        )
        overlap_cotangent = chart.mT @ (adjoint[:, None] * chart)
        # At convergence the solution is independent of the numerical initial
        # guess.  Callers needing the exact derivative of a deliberately
        # truncated warm refinement must select ``implicit_backward=False``.
        return (
            chart_cotangent,
            overlap_cotangent,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@dataclass(frozen=True)
class IterativeOverlapMomentTelemetry:
    """Residual and complexity certificate for matrix-free PCG weights."""

    atoms: int
    points: int
    ao_dimension: int
    iterations: int
    block_jacobi_scalars: int
    preconditioner: str
    retained_directed_atom_edges: int
    maximum_points_per_subdomain: int
    dense_point_pair_scalars: int
    relative_residual: float
    gram_action: str
    retained_pair_feature_values: int
    unique_ao_pair_features: int
    right_hand_side: str

    def as_dict(self) -> dict[str, int | float | str]:
        return {
            "algorithm": "implicit-gram-block-jacobi-pcg",
            "atoms": self.atoms,
            "points": self.points,
            "ao_dimension": self.ao_dimension,
            "iterations": self.iterations,
            "block_jacobi_scalars": self.block_jacobi_scalars,
            "preconditioner": self.preconditioner,
            "retained_directed_atom_edges": self.retained_directed_atom_edges,
            "maximum_points_per_subdomain": self.maximum_points_per_subdomain,
            "dense_point_pair_scalars": self.dense_point_pair_scalars,
            "relative_residual": self.relative_residual,
            "gram_action": self.gram_action,
            "retained_pair_feature_values": self.retained_pair_feature_values,
            "unique_ao_pair_features": self.unique_ao_pair_features,
            "right_hand_side": self.right_hand_side,
        }


def iterative_overlap_moment_weights(
    chart: torch.Tensor,
    overlap: torch.Tensor | None,
    point_owners: torch.Tensor,
    *,
    iterations: int,
    ridge: float = 1.0e-4,
    implicit_backward: bool = True,
    atom_positions: torch.Tensor | None = None,
    schwarz_cutoff: float | None = None,
    initial_weights: torch.Tensor | None = None,
    sparse_pair_features: SparsePairFeatureChart | None = None,
    sparse_overlap_metric_features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, IterativeOverlapMomentTelemetry]:
    """Solve collective overlap moments without a dense point Gram.

    The exact Gram action is evaluated as ``diag(C M C.T)`` with
    ``M=C.T@diag(x)@C`` and preconditioned by independent owner-atom blocks.
    This removes the ``O(P**2)`` point matrix and ``O(P**3)`` factorization.
    With finite-support sparse AO rows, both the implicit Gram action and the
    block preconditioner admit bounded-neighbor ``O(N)`` implementations.
    The dense AO tensors used here are the correctness bridge, not the final
    sparse-shell executor.
    """

    if overlap is None:
        if chart.ndim != 2:
            raise ValueError("chart must have shape (points, AO)")
        if not ridge > 0.0:
            raise ValueError("ridge must be positive")
    else:
        _validate_inputs(chart, overlap, float(ridge))
    if iterations < 1:
        raise ValueError("PCG iterations must be positive")
    if point_owners.ndim != 1 or point_owners.shape[0] != chart.shape[0]:
        raise ValueError("point owners must have shape (points,)")
    if point_owners.dtype != torch.long or point_owners.device != chart.device:
        raise ValueError("point owners must be long and share the chart device")
    if (atom_positions is None) != (schwarz_cutoff is None):
        raise ValueError("atom positions and Schwarz cutoff must be supplied together")
    if atom_positions is not None:
        if atom_positions.ndim != 2 or atom_positions.shape[-1] != 3:
            raise ValueError("atom positions must have shape (atoms,3)")
        if atom_positions.device != chart.device or atom_positions.dtype != chart.dtype:
            raise ValueError("atom positions and chart must share device/dtype")
        if not float(schwarz_cutoff) > 0.0:
            raise ValueError("Schwarz cutoff must be positive")
        stored_positions = atom_positions
        stored_cutoff = float(schwarz_cutoff)
    else:
        stored_positions = chart.new_empty((0, 3))
        stored_cutoff = -1.0
    if initial_weights is not None:
        if initial_weights.shape != (chart.shape[0],):
            raise ValueError("initial weights must have shape (points,)")
        if initial_weights.device != chart.device or initial_weights.dtype != chart.dtype:
            raise ValueError("initial weights and chart must share device/dtype")
        stored_initial = initial_weights
    else:
        stored_initial = chart.new_empty((0,))
    if sparse_pair_features is not None:
        sparse_pair_features._validate(chart)
        if implicit_backward:
            raise ValueError(
                "sparse pair features currently require algorithmic fixed-iteration "
                "differentiation"
            )
    if sparse_overlap_metric_features is not None:
        if sparse_pair_features is None:
            raise ValueError("sparse overlap features require sparse pair topology")
        if sparse_overlap_metric_features.shape != (
            sparse_pair_features.unique_features,
        ):
            raise ValueError("sparse overlap features and pair topology disagree")
        if (
            sparse_overlap_metric_features.device != chart.device
            or sparse_overlap_metric_features.dtype != chart.dtype
        ):
            raise ValueError("sparse overlap features and chart must share device/dtype")
    elif overlap is None:
        raise ValueError(
            "an overlap matrix or sparse overlap metric features are required"
        )
    if implicit_backward:
        assert overlap is not None
        weights = _IterativeOverlapMomentWeights.apply(
            chart,
            overlap,
            point_owners,
            stored_positions,
            stored_initial,
            float(ridge),
            int(iterations),
            stored_cutoff,
        )
    else:
        sparse_pair_values = (
            None
            if sparse_pair_features is None
            else sparse_pair_features.values(chart)
        )
        right = (
            torch.einsum("pi,ij,pj->p", chart, overlap, chart)
            if sparse_pair_features is None
            else (
                sparse_pair_features.right_from_metric_features(
                    chart,
                    sparse_pair_features.metric_features_from_dense_overlap(
                        chart, overlap
                    ),
                    feature_values=sparse_pair_values,
                )
                if sparse_overlap_metric_features is None
                else sparse_pair_features.right_from_metric_features(
                    chart,
                    sparse_overlap_metric_features,
                    feature_values=sparse_pair_values,
                )
            )
        )
        weights = _pcg_solve(
            chart,
            right,
            point_owners,
            ridge=float(ridge),
            iterations=int(iterations),
            atom_positions=atom_positions,
            schwarz_cutoff=schwarz_cutoff,
            initial_weights=initial_weights,
            sparse_pair_features=sparse_pair_features,
            sparse_pair_values=sparse_pair_values,
        )
    with torch.no_grad():
        residual_pair_values = (
            None
            if sparse_pair_features is None
            else sparse_pair_features.values(chart)
        )
        right = (
            torch.einsum("pi,ij,pj->p", chart, overlap, chart)
            if sparse_pair_features is None
            else (
                sparse_pair_features.right_from_metric_features(
                    chart,
                    sparse_pair_features.metric_features_from_dense_overlap(
                        chart, overlap
                    ),
                    feature_values=residual_pair_values,
                )
                if sparse_overlap_metric_features is None
                else sparse_pair_features.right_from_metric_features(
                    chart,
                    sparse_overlap_metric_features,
                    feature_values=residual_pair_values,
                )
            )
        )
        residual = (
            (
                _implicit_gram_action(chart, weights)
                if sparse_pair_features is None
                else sparse_pair_features.action_from_values(
                    residual_pair_values, weights
                )
            )
            + float(ridge) * weights
            - right
        )
        relative_residual = float(
            residual.norm() / right.norm().clamp_min(torch.finfo(chart.dtype).tiny)
        )
    counts = torch.bincount(point_owners)
    if atom_positions is None:
        subdomain_counts = counts
        retained_edges = int(counts.numel())
        preconditioner = "owner-atom-block-jacobi"
    else:
        distances = torch.cdist(atom_positions.detach(), atom_positions.detach())
        neighbors = distances < float(schwarz_cutoff)
        subdomain_counts = neighbors.to(counts.dtype) @ counts
        retained_edges = int(neighbors.sum())
        preconditioner = "overlapping-additive-schwarz"
    return weights, IterativeOverlapMomentTelemetry(
        atoms=int(counts.numel()),
        points=int(chart.shape[0]),
        ao_dimension=int(chart.shape[1]),
        iterations=int(iterations),
        block_jacobi_scalars=int(subdomain_counts.square().sum()),
        preconditioner=preconditioner,
        retained_directed_atom_edges=retained_edges,
        maximum_points_per_subdomain=int(subdomain_counts.max()),
        dense_point_pair_scalars=0,
        relative_residual=relative_residual,
        gram_action=(
            "dense-ao-moment"
            if sparse_pair_features is None
            else "sparse-symmetric-ao-pair-features"
        ),
        retained_pair_feature_values=(
            0
            if sparse_pair_features is None
            else sparse_pair_features.telemetry.retained_pair_values
        ),
        unique_ao_pair_features=(
            0
            if sparse_pair_features is None
            else sparse_pair_features.telemetry.unique_ao_pair_features
        ),
        right_hand_side=(
            "dense-ao-einsum"
            if sparse_pair_features is None
            else (
                "dense-overlap-active-pair-gather"
                if sparse_overlap_metric_features is None
                else "sparse-screened-overlap-features"
            )
        ),
    )
