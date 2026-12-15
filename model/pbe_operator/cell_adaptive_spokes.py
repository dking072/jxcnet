"""Cell-adaptive spoke extents for hub-and-spoke quantile charts.

In condensed water every atom's outer radial shells lie mostly inside other
atoms' Becke cells: on the trained W64 O194/H110 grid the outer four oxygen
shells (4.5–11.4 bohr) and two hydrogen shells (3.5, 5.8 bohr) carry Becke
weight 0.00–0.10.  Collectively they still integrate the interstitial voids,
so uniform truncation loses electrons.

Here each spoke ``(atom A, direction e)`` integrates only up to where A's
Becke cell product ``P_A = prod_B s(nu_AB)`` (k = 3, size adjusted) has
fallen to ``epsilon`` (1e-6) *along that direction*.  Every pair factor is
non-increasing along a ray from A, so the crossing is unique and the extent
is a smooth function of geometry (root found by bracketing and bisection,
reattached with the implicit function theorem).  Pointing at a neighbour, a
spoke ends about halfway there; pointing into a void, it runs long, up to a
per-element cap.

The chart then integrates ``r in [0, R(e)]``: with the learned inverse CDF
``v = F^{-1}(u)`` the radius is ``r = s M4(v_max v)``, with
``v_max = M4^{-1}(R / s)`` and ``dr/du = s M4'(v_max v) v_max / F'(v)``.
This is an exact change of variables, so every shell lies inside the atom's
own region, and the Becke partition is still applied to the integrand.
Everything is differentiable in atomic positions (``m4_inverse`` has exact
first and second derivatives), as forces and mixed derivatives require.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch

from model.pbe_operator.radial_grid_charts import (
    RadialImportanceQuantileChart,
    m4_shape,
    m4_shape_derivative,
)
from model.pbe_operator.smooth_partitions import m4_inverse


@dataclass(frozen=True)
class CellAdaptiveConfig:
    mode: str = "cone"                 # "cone" (pairwise, closed form) or "product"
    nu_star: float = 0.85              # cone mode: pairwise Becke level where a spoke ends
    tau_inverse_bohr: float = 0.02     # cone mode: smooth-min temperature in 1/r
    log_epsilon: float = math.log(1e-6)
    iterations: int = 3
    cap_bohr: dict[int, float] = field(default_factory=lambda: {1: 7.0, 6: 11.0, 8: 11.0})
    neighbor_cutoff_bohr: float = 14.0
    bracket_points: int = 48
    bisection_steps: int = 40


def boundary_mu(adjustment: torch.Tensor, nu_star: float) -> torch.Tensor:
    """``mu`` with ``mu + a (1 - mu^2) = nu_star`` (the root in [-1, 1])."""

    a = adjustment
    small = a.abs() < 1e-12
    safe = torch.where(small, torch.ones_like(a), a)
    root = (1.0 - torch.sqrt(1.0 - 4.0 * safe * (nu_star - safe))) / (2.0 * safe)
    return torch.where(small, torch.full_like(a, nu_star), root)


def neighbor_offsets(positions: torch.Tensor, cell: torch.Tensor | None, cutoff: float):
    """Offsets ``d = R_B + n L - R_A`` for every neighbour image within ``cutoff``.

    Returns ``(offsets [A, K, 3], neighbor [A, K], mask [A, K])`` for one
    configuration.
    """

    atoms = positions.shape[0]
    if cell is None:
        shifts = positions.new_zeros(1, 3)
    else:
        # |R_B - R_A + n L| < cutoff needs |n_i| <= cutoff / h_i + (fractional span of the positions along i), with
        # the perpendicular widths h_i (any lattice)
        from model.periodic.periodic_lattice import translation_range
        fractional = positions.detach() @ torch.linalg.inv(cell.detach())
        span = (fractional.amax(0) - fractional.amin(0)).tolist()
        extent = translation_range(cell, cutoff, span)
        grid = torch.cartesian_prod(*[torch.arange(-e, e + 1, device=positions.device) for e in extent])
        shifts = grid.to(positions) @ cell
    delta = positions[None, :, None, :] - positions[:, None, None, :] + shifts[None, None]  # [A, B, S, 3]
    with torch.no_grad():
        distance = torch.linalg.vector_norm(delta, dim=-1)
        self_image = (torch.arange(atoms, device=positions.device)[:, None, None]
                      == torch.arange(atoms, device=positions.device)[None, :, None]) & (
            (shifts == 0).all(-1)[None, None])
        keep = (distance < cutoff) & ~self_image
        width = int(keep.flatten(1).sum(-1).max())
        order = torch.argsort((~keep).flatten(1).to(torch.int8), dim=-1, stable=True)[:, :width]
    flat = delta.flatten(1, 2)
    offsets = torch.gather(flat, 1, order[..., None].expand(-1, -1, 3))
    neighbor = order // shifts.shape[0]
    mask = torch.gather(keep.flatten(1), 1, order)
    return offsets, neighbor, mask


def _log_cell(radius, projection, distance, adjustment, mask, iterations):
    """``log P_A`` along each spoke at ``radius``: sum over neighbours of log s(nu).

    ``radius`` [A, P]; ``projection`` e.d [A, P, K]; ``distance`` |d| [A, K];
    ``adjustment`` a_AB [A, K]; ``mask`` [A, K].
    """

    r = radius[..., None]
    other = (r.square() - 2.0 * r * projection + distance[:, None].square()).clamp_min(1e-24).sqrt()
    mu = ((r - other) / distance[:, None]).clamp(-1.0, 1.0)
    nu = mu + adjustment[:, None] * (1.0 - mu.square())
    for _ in range(iterations):
        nu = 0.5 * nu * (3.0 - nu.square())
    factor = (0.5 * (1.0 - nu)).clamp_min(1e-300)
    return torch.where(mask[:, None], factor.log(), torch.zeros_like(factor)).sum(-1)


def cone_extent(positions: torch.Tensor, cell: torch.Tensor | None, directions: torch.Tensor,
                adjustment: torch.Tensor, charges: torch.Tensor, config: CellAdaptiveConfig) -> torch.Tensor:
    """Pairwise extent: end a spoke where one neighbour's Becke level reaches ``nu_star``.

    For neighbour image B at offset d, along ``r e`` the size-adjusted
    ``nu_AB`` reaches ``nu_star`` at ``r_B = |d|^2 (1 - mu*^2) / (2 (e.d - mu* |d|))``
    (only inside B's cone ``e.d > mu* |d|``).  There B dominates A pairwise
    (``s(nu_star) ~ 1e-5`` for k = 3, ``nu_star = 0.85``).  Spokes outside
    every neighbour's cone, i.e. into voids, keep the per-element cap.  The
    combination is a smooth minimum in ``t = 1 / r``.
    """

    offsets, neighbor, mask = neighbor_offsets(positions, cell, config.neighbor_cutoff_bohr)
    distance = torch.linalg.vector_norm(offsets, dim=-1).clamp_min(1e-12)
    rows = torch.arange(positions.shape[0], device=positions.device)[:, None]
    mu = boundary_mu(adjustment.to(positions)[rows, neighbor], config.nu_star)
    projection = torch.einsum("apx,akx->apk", directions, offsets)
    inverse = 2.0 * (projection - mu[:, None] * distance[:, None]) / (
        distance[:, None].square() * (1.0 - mu[:, None].square()))
    tau = config.tau_inverse_bohr
    cap = torch.tensor([config.cap_bohr[int(z)] for z in charges.tolist()],
                       dtype=positions.dtype, device=positions.device)
    logits = torch.where(mask[:, None], inverse / tau, torch.full_like(inverse, -torch.inf))
    cap_logit = (1.0 / cap / tau)[:, None, None].expand(-1, directions.shape[1], 1)
    total = torch.logsumexp(torch.cat((logits, cap_logit), dim=-1), dim=-1)
    return 1.0 / (tau * total)


def spoke_extent(positions: torch.Tensor, cell: torch.Tensor | None, directions: torch.Tensor,
                 adjustment: torch.Tensor, charges: torch.Tensor, config: CellAdaptiveConfig) -> torch.Tensor:
    """Per-spoke extent (bohr), by ``config.mode``; see ``cone_extent`` and ``product_extent``."""

    if config.mode == "cone":
        return cone_extent(positions, cell, directions, adjustment, charges, config)
    if config.mode == "product":
        return product_extent(positions, cell, directions, adjustment, charges, config)
    raise ValueError(f"unknown cell-adaptive mode {config.mode!r}")


def product_extent(positions: torch.Tensor, cell: torch.Tensor | None, directions: torch.Tensor,
                   adjustment: torch.Tensor, charges: torch.Tensor, config: CellAdaptiveConfig) -> torch.Tensor:
    """Per-spoke radius where A's Becke cell product falls to ``exp(log_epsilon)``.

    Caution: in voids every atom's raw product is tiny while the normalized
    share is not, so this mode can drop partition weight there.

    Each Becke pair factor is non-increasing along a ray from A (``mu`` and
    ``nu`` increase monotonically with ``r``), so ``log P_A`` is monotone and
    the crossing is unique: the extent depends smoothly on geometry.  It is
    capped per element.  Gradients use the implicit function theorem with a
    second-order correction (exact first and second derivatives at the root).

    ``positions`` [A, 3]; ``directions`` [A, P, 3] unit; ``adjustment``
    [A, A]; ``charges`` [A].  Returns [A, P] (bohr).
    """

    offsets, neighbor, mask = neighbor_offsets(positions, cell, config.neighbor_cutoff_bohr)
    distance = torch.linalg.vector_norm(offsets, dim=-1).clamp_min(1e-12)
    rows = torch.arange(positions.shape[0], device=positions.device)[:, None]
    a = adjustment.to(positions)[rows, neighbor]
    projection = torch.einsum("apx,akx->apk", directions, offsets)
    cap = torch.tensor([config.cap_bohr[int(z)] for z in charges.tolist()],
                       dtype=positions.dtype, device=positions.device)[:, None].expand(-1, directions.shape[1])
    target = config.log_epsilon

    def g(radius, proj, dist, adj):
        return _log_cell(radius, proj, dist, adj, mask, config.iterations) - target

    with torch.no_grad():
        proj0, dist0, a0 = projection.detach(), distance.detach(), a.detach()
        fractions = torch.linspace(0.0, 1.0, config.bracket_points + 1, dtype=positions.dtype,
                                   device=positions.device)[1:]
        samples = cap[..., None] * fractions                                          # [A, P, J]
        values = torch.stack([g(samples[..., j], proj0, dist0, a0) for j in range(samples.shape[-1])], -1)
        below = values < 0
        crossed = below.any(-1)
        first = torch.where(crossed, below.to(torch.int8).argmax(-1), torch.full_like(cap, 0, dtype=torch.long))
        high = torch.gather(samples, -1, first[..., None]).squeeze(-1)
        low = torch.where(first > 0, torch.gather(samples, -1, (first - 1).clamp_min(0)[..., None]).squeeze(-1),
                          torch.zeros_like(high))
        for _ in range(config.bisection_steps):
            mid = 0.5 * (low + high)
            negative = g(mid, proj0, dist0, a0) < 0
            high = torch.where(negative, mid, high)
            low = torch.where(negative, low, mid)
        root = torch.where(crossed, 0.5 * (low + high), cap)
    if not torch.is_grad_enabled() or not (positions.requires_grad or directions.requires_grad):
        return root
    with torch.enable_grad():
        r0 = root.detach().requires_grad_(True)
        value = g(r0, projection, distance, a)
        (first_r,) = torch.autograd.grad(value.sum(), r0, create_graph=True)
        (second_r,) = torch.autograd.grad(first_r.sum(), r0, create_graph=True)
    slope = torch.where(first_r.abs() > 1e-12, first_r, torch.full_like(first_r, -1e-12))
    corrected = root - value / slope - 0.5 * second_r * value.square() / slope.pow(3)
    return torch.where(crossed, corrected, cap)


class CellAdaptiveQuantileChart(RadialImportanceQuantileChart):
    """Quantile chart whose spokes integrate ``[0, R(e)]`` (set ``spoke_extent``)."""

    spoke_extent: torch.Tensor | None = None

    def forward(self, log_scale_residual, height_logits, derivative_logits):
        extent = self.spoke_extent
        if extent is None:
            return super().forward(log_scale_residual, height_logits, derivative_logits)
        self._validate_inputs(log_scale_residual, height_logits, derivative_logits)
        batch = log_scale_residual.shape[0]
        quantiles = self.quantiles[self.atom_element_indices][None, :, None, :].to(
            log_scale_residual).expand(batch, self.atoms, self.directions, self.shells)
        inverse = self.cdf.inverse(quantiles, height_logits, derivative_logits)
        scale = (self.element_scale[self.atom_element_indices][None, :, None].to(log_scale_residual)
                 * torch.exp(log_scale_residual))
        v_max = m4_inverse((extent.to(scale) / scale)).clamp(max=1.0 - 1e-12)
        v = v_max[..., None] * inverse.value
        radii = scale[..., None] * m4_shape(v)
        dr_du = scale[..., None] * m4_shape_derivative(v) * v_max[..., None] / inverse.derivative
        canonical_weight = self.canonical_quantile_weights[self.atom_element_indices][
            None, :, None, :].to(radii)
        atomic_weight = (4.0 * math.pi * self.lebedev_weights[None, :, :, None].to(radii)
                         * radii.square() * canonical_weight * dr_du)
        valid = self.valid_mask[None].expand(batch, -1, -1, -1)
        radii = torch.where(valid, radii, torch.zeros_like(radii))
        dr_du = torch.where(valid, dr_du, torch.zeros_like(dr_du))
        atomic_weight = torch.where(valid, atomic_weight, torch.zeros_like(atomic_weight))
        radial_jacobian = torch.where(
            valid,
            atomic_weight / self.reference_atomic_weights[None].to(atomic_weight).clamp_min(
                torch.finfo(atomic_weight.dtype).tiny),
            torch.zeros_like(atomic_weight))
        diagnostics = {
            "quantile_normalized_radii": inverse.value,
            "quantile_bin_indices": inverse.bin_index,
            "quantile_cdf_derivative": inverse.derivative,
            "quantile_dr_du": dr_du,
            "quantile_bin_heights": inverse.bin_heights,
            "quantile_knot_derivatives": inverse.knot_derivatives,
            "quantile_cdf_knot_curvature": inverse.knot_derivatives[..., 1:] - inverse.knot_derivatives[..., :-1],
            "quantile_density_entropy": -(inverse.bin_heights * torch.log(
                inverse.bin_heights.clamp_min(torch.finfo(inverse.bin_heights.dtype).tiny))).sum(-1),
            "quantile_cdf_derivative_minimum": inverse.derivative.min(),
            "quantile_inverse_derivative_maximum": (1.0 / inverse.derivative).max(),
            "native_atomic_weight_minimum": atomic_weight.min(),
            "native_atomic_weight_maximum": atomic_weight.max(),
            "radial_jacobian": radial_jacobian,
            "native_atomic_weights": atomic_weight,
            "native_radii": radii,
            "cell_adaptive_extent": extent,
            "cell_adaptive_v_max": v_max,
        }
        return radii, atomic_weight, diagnostics


def promote_to_cell_adaptive(controller, template, config: CellAdaptiveConfig | None = None):
    """Make ``controller``'s quantile chart integrate each spoke to its cell edge.

    Swaps the controller's class for a subclass that captures the periodic
    cell and the rotated spoke directions and sets the chart's per-spoke
    extent before the radial head runs.  Parameters are unchanged, so a
    checkpoint loads as before.
    """

    config = config or CellAdaptiveConfig()
    charts = [m for m in controller.modules() if type(m) is RadialImportanceQuantileChart]
    if len(charts) != 1:
        raise ValueError(f"expected one quantile chart, found {len(charts)}")
    chart = charts[0]
    chart.__class__ = CellAdaptiveQuantileChart
    base = type(controller)

    def _set_extent(self, positions, direction, template):
        """``positions`` [B, A, 3]; ``direction`` [B, N, 3] in parent point order."""

        structured = template.unpack_physical(direction.transpose(-1, -2))   # [B, 3, A, P, S]
        spokes = structured[..., 0].permute(0, 2, 3, 1)                         # [B, A, P, 3]
        spokes = spokes / torch.linalg.vector_norm(spokes, dim=-1, keepdim=True).clamp_min(1e-30)
        cell = getattr(self, "_cell_adaptive_cell", None)
        charges = template.atomic_numbers.to(torch.long)
        extents = []
        for b in range(positions.shape[0]):
            cell_b = None if cell is None else (cell if cell.ndim == 2 else cell[b])
            extents.append(spoke_extent(positions[b], cell_b, spokes[b], template.a_matrix, charges,
                                        self._cell_adaptive_config))
        chart.spoke_extent = torch.stack(extents)

    class CellAdaptiveController(base):
        def forward(self, positions, template, **kwargs):
            self._cell_adaptive_cell = kwargs.get("cell")
            return super().forward(positions, template, **kwargs)

        def forward_batch(self, positions, template, **kwargs):
            self._cell_adaptive_cell = kwargs.get("cell")
            return super().forward_batch(positions, template, **kwargs)

        def _rotated_directions(self, features, positions, template, fallback_direction):
            direction, diagnostics = super()._rotated_directions(features, positions, template,
                                                                 fallback_direction)
            _set_extent(self, positions[None], direction[None], template)
            return direction, diagnostics

        def _rotated_directions_batch(self, features, positions, template, batch_size, fallback_direction):
            direction, diagnostics = super()._rotated_directions_batch(
                features, positions, template, batch_size, fallback_direction)
            _set_extent(self, positions, direction, template)
            return direction, diagnostics

    CellAdaptiveController.__name__ = "CellAdaptive" + base.__name__
    controller.__class__ = CellAdaptiveController
    controller._cell_adaptive_config = config
    return controller


# ---------------------------------------------------------------------------
# Cell-aware radial saturation (periodic port of hub_spoke_grid.cell_saturated_radii)
# ---------------------------------------------------------------------------

def saturation_length(positions: torch.Tensor, cell: torch.Tensor | None, directions: torch.Tensor,
                      adjustment: torch.Tensor, *, margin: float, softmin: float = 0.3,
                      facing_beta: float = 20.0) -> torch.Tensor:
    """Per-spoke saturation length ``L`` for one periodic configuration.

    Identical rule to the molecular ``cell_saturated_radii``: for neighbour B
    the size-adjusted Becke bisector sits at ``x = d (1 + mu*) / 2`` with
    ``mu* + a (1 - mu*^2) = 0``; along spoke ``n`` the plane is reached at
    ``t = x / cos(n, AB)`` (soft-clamped facing), and
    ``L = margin * softmin_B t``.  Neighbours use the (exact) nearest image (any lattice).

    ``positions`` [A, 3]; ``directions`` [A, P, 3] unit; ``adjustment`` [A, A].
    Returns [A, P].
    """

    vec = positions[None, :, :] - positions[:, None, :]                       # [A, B, 3]
    if cell is not None:
        from model.periodic.periodic_lattice import is_orthorhombic, nearest_image
        if is_orthorhombic(cell):
            fractional = vec @ torch.linalg.inv(cell)
            vec = (fractional - torch.round(fractional.detach())) @ cell
        else:
            vec = nearest_image(vec, cell)
    dist = torch.linalg.vector_norm(vec, dim=-1)
    self_mask = dist < 1e-8
    unit = vec / dist.clamp_min(1e-8)[..., None]
    cos = torch.einsum("apx,abx->apb", directions, unit)                      # [A, P, B]
    a = adjustment.to(positions)
    safe_a = torch.where(a.abs() > 1e-12, a, torch.full_like(a, 1e-12))
    mu_star = torch.where(a.abs() > 1e-12, (1.0 - torch.sqrt(1.0 + 4.0 * safe_a * safe_a)) / (2.0 * safe_a),
                          torch.zeros_like(a))
    boundary = (dist * 0.5 * (1.0 + mu_star))[:, None, :]                     # [A, 1, B]
    facing = torch.nn.functional.softplus(facing_beta * cos) / facing_beta + 1e-3
    t = boundary / facing
    t = torch.where(self_mask[:, None, :], torch.full_like(t, 1e6), t)
    return margin * (-softmin * torch.logsumexp(-t / softmin, dim=-1))


def saturate(radius: torch.Tensor, limit: torch.Tensor, power: float = 2.0):
    """``r' = r / (1 + (r/L)^p)^(1/p)`` and the atomic-weight factor ``(r'/r)^2 dr'/dr``."""

    ratio = (radius / limit.to(radius)).clamp_min(0.0)
    base = 1.0 + ratio.pow(power)
    new_radius = radius / base.pow(1.0 / power)
    jacobian = base.pow(-1.0 / power - 1.0)
    scale = torch.where(radius > 0, (new_radius / radius.clamp_min(1e-30)).square(), torch.ones_like(radius))
    return new_radius, scale * jacobian


def promote_to_cell_saturation(controller, template, *, margin: float, power: float = 2.0,
                               softmin: float = 0.3):
    """Apply periodic cell-aware radial saturation to a frozen W64 controller.

    The radial map's radii and raw weights are post-processed (exact change of
    variables; weights times ``(r'/r)^2 dr'/dr``) using the rotated spoke
    directions and the periodic cell captured from the controller call.
    Parameters are unchanged, so checkpoints load as before.
    """

    radial_map = controller.radial_map
    base_map = type(radial_map)
    base_controller = type(controller)
    state = {}

    def point_limits(positions, direction):
        structured = template.unpack_physical(direction.transpose(-1, -2))     # [B, 3, A, P, S]
        spokes = structured[..., 0].permute(0, 2, 3, 1)
        spokes = spokes / torch.linalg.vector_norm(spokes, dim=-1, keepdim=True).clamp_min(1e-30)
        cell = state.get("cell")
        limits = []
        for b in range(positions.shape[0]):
            cell_b = None if cell is None else (cell if cell.ndim == 2 else cell[b])
            limits.append(saturation_length(positions[b], cell_b, spokes[b], template.a_matrix,
                                            margin=margin, softmin=softmin))
        spoke_limit = torch.stack(limits)                                        # [B, A, P]
        return template.pack_structured(spoke_limit[..., None].expand(-1, -1, -1, template.maximum_shells))

    class SaturatedRadialMap(base_map):
        # Every public entry (forward, forward_batch, forward_direct*) runs
        # through _forward_batch with a batch dimension.
        def _forward_batch(self, *args, **kwargs):
            radius, raw_weights, radial = super()._forward_batch(*args, **kwargs)
            limit = state.pop("limit")
            new_radius, factor = saturate(radius, limit.to(radius), power)
            radial = dict(radial, radial_jacobian=radial["radial_jacobian"] * factor,
                          cell_saturation_limit=limit)
            return new_radius, raw_weights * factor, radial

    class SaturatedController(base_controller):
        def forward(self, positions, template_, **kwargs):
            state["cell"] = kwargs.get("cell")
            return super().forward(positions, template_, **kwargs)

        def forward_batch(self, positions, template_, **kwargs):
            state["cell"] = kwargs.get("cell")
            return super().forward_batch(positions, template_, **kwargs)

        def _rotated_directions(self, features, positions, template_, fallback_direction):
            direction, diagnostics = super()._rotated_directions(features, positions, template_,
                                                                 fallback_direction)
            state["limit"] = point_limits(positions[None], direction[None])
            return direction, diagnostics

        def _rotated_directions_batch(self, features, positions, template_, batch_size, fallback_direction):
            direction, diagnostics = super()._rotated_directions_batch(
                features, positions, template_, batch_size, fallback_direction)
            state["limit"] = point_limits(positions, direction)
            return direction, diagnostics

    SaturatedRadialMap.__name__ = "Saturated" + base_map.__name__
    SaturatedController.__name__ = "Saturated" + base_controller.__name__
    radial_map.__class__ = SaturatedRadialMap
    controller.__class__ = SaturatedController
    controller._cell_saturation = {"margin": margin, "power": power, "softmin": softmin}
    return controller
