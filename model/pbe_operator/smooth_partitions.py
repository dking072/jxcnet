"""Alternative smooth periodic partitions of unity for atom-centered XC grids.

The accepted periodic partition (``periodic_smooth_becke``, policy
``smooth-radius-v1``) uses every atom image inside a smooth radius switch and
the standard Becke cell function with three sharpening iterations.  The
teacher (GPU4PySCF multigrid) integrates on a uniform mesh and has no
partition at all, so the partition is purely a quadrature design choice: any
smooth partition of unity is exact in the continuum limit, but sharper cell
boundaries create higher angular frequencies in ``p_A f`` that an atom's
Lebedev rule must resolve.

Both families here keep the accepted complete image domain and C3 radial
switch, so topology changes stay invisible to the energy and its first and
mixed derivatives:

``becke-k1`` / ``becke-k2`` / ``becke-k3``
    Becke cell functions with 1, 2 or 3 sharpening iterations.  ``becke-k3``
    is algebraically identical to ``smooth-radius-v1``.

``stockholder-exp``
    ``p_A = s_A g_A / sum_B s_B g_B`` with monotone atomic profiles
    ``g_Z(r) = n_Z exp(-r / lambda)``.  For two atoms the boundary is a
    logistic in ``r_A - r_B`` of width ~4.4 lambda; the O/H prefactor ratio
    places the O-H boundary of the equilibrium bond where size-adjusted
    Becke puts it.  The score is a single sum, O(M) per point rather than
    Becke's O(M^2) pair product.

``stockholder-grid`` (balance heuristic)
    The stockholder profile of each atom is its own grid's point density,
    ``n_Z(r) = N_ang (n_rad + 1) / (pi 4 pi r^2 s phi'(y) sqrt(y (1 - y)))``
    with ``r = s phi(y)`` the Treutler--Ahlrichs M4 map on Chebyshev nodes
    used by the parent radial chart.  Each region is integrated mainly by the
    grid that samples it most densely (Veach and Guibas' balance heuristic),
    and ``n_Z ~ 1/r^2`` makes every atom own its own core.

``becke-k3-compact``
    Becke k3 cell functions with an additional per-element radial taper
    ``t_Z(|r - R_A|)`` (C3, 1 inside ``r_in(Z)``, 0 beyond ``r_out(Z)``)
    multiplying both the score and each atom's influence on its neighbours'
    cell functions.  An atom's weight vanishes exactly beyond ``r_out``, so
    its radial grid can be truncated there without losing any partitioned
    integrand.  Normalization stays well
    conditioned when every point lies within ``r_in`` of some atom, which is
    checked.

``install_partition_policy`` routes a functional's partition calls to one
of these policies without editing the frozen physics modules.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from model.pbe_operator.bounded_mixed_reverse import bounded_mixed_checkpoint
from model.pbe_operator.periodic_smooth_becke import (
    DEFAULT_INNER_BOHR,
    DEFAULT_OUTER_BOHR,
    DEFAULT_SKIN_BOHR,
    image_offsets,
    radial_switch,
    radius_domain,
    validate_radii,
)

__all__ = [
    "BECKE_POLICIES",
    "COMPACT_POLICIES",
    "CompactTapers",
    "STOCKHOLDER_POLICIES",
    "ExponentialProfiles",
    "GridDensityProfiles",
    "becke_local_weights",
    "install_partition_policy",
    "smooth_periodic_partition",
    "stockholder_local_weights",
]

BECKE_POLICIES = {"becke-k1": 1, "becke-k2": 2, "becke-k3": 3}
STOCKHOLDER_POLICIES = ("stockholder-exp", "stockholder-grid", "stockholder-grid-matched")
COMPACT_POLICIES = {"becke-k3-compact": 3}


@dataclass(frozen=True)
class CompactTapers:
    """Per-element radial support ``{charge: (r_in, r_out)}`` in bohr."""

    radii: dict[int, tuple[float, float]]

    def __post_init__(self) -> None:
        for number, (inner, outer) in self.radii.items():
            if not (0.0 < inner < outer and math.isfinite(outer)):
                raise ValueError(f"element {number}: need 0 < r_in < r_out")

    def _table(self, column: int, like: torch.Tensor) -> torch.Tensor:
        table = torch.full((max(self.radii) + 1,), math.nan, dtype=like.dtype, device=like.device)
        for number, pair in self.radii.items():
            table[number] = pair[column]
        return table

    def taper(self, distance: torch.Tensor, numbers: torch.Tensor) -> torch.Tensor:
        inner = self._table(0, distance)[numbers]
        outer = self._table(1, distance)[numbers]
        t = ((distance - inner) / (outer - inner)).clamp(0.0, 1.0)
        return (1.0 - t).pow(4) * (1.0 + t * (4.0 + t * (10.0 + 20.0 * t)))

    def covered(self, distance: torch.Tensor, numbers: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        inner = self._table(0, distance)[numbers]
        return ((distance <= inner) & mask).any(-1)


def _local_geometry(points, centers, cell, domain):
    local = centers[domain.atoms] + domain.shifts.to(cell) @ cell
    # Regularize before the square root: masked or coincident lanes must not
    # produce an undefined derivative that a later mask multiplies by zero.
    distance = (points[:, None] - local).square().sum(-1).clamp_min(1e-30).sqrt()
    return local, distance


def _normalized_parent(log_score: torch.Tensor, switch: torch.Tensor) -> torch.Tensor:
    """``switch * exp(log_score)`` normalized over the row; returns column 0."""

    positive = switch > 0
    shift = torch.where(positive, log_score, -torch.inf).max(-1, keepdim=True).values.detach()
    exponent = torch.where(positive, log_score - shift, torch.zeros_like(log_score))
    scores = switch * exponent.exp()
    return scores[:, 0] / scores.sum(-1)


def becke_local_weights(points, centers, cell, a_matrix, domain, *, inner, outer,
                        candidate_block, iterations, tapers=None, numbers=None):
    """Smooth-radius Becke weight of each point's parent with ``iterations``.

    With ``tapers`` (``CompactTapers``) each candidate's switch is further
    multiplied by its element taper, which makes the partition compact.
    """

    atoms, mask = domain.atoms, domain.mask
    local, distance = _local_geometry(points, centers, cell, domain)
    switch = radial_switch(distance, inner, outer) * mask
    if tapers is not None:
        elements = numbers.to(atoms.device)[atoms]
        if not bool(tapers.covered(distance.detach(), elements, mask).all()):
            raise ValueError("compact Becke: a point lies outside every atom's untapered core; "
                             "enlarge r_in")
        switch = switch * tapers.taper(distance, elements)
    width = atoms.shape[1]
    column = torch.arange(width, device=points.device)[None, None]
    logs = []
    for start in range(0, width, candidate_block):
        stop = min(start + candidate_block, width)
        row = torch.arange(start, stop, device=points.device)[None, :, None]
        active = mask[:, start:stop, None] & mask[:, None] & (row != column)
        pair = local[:, start:stop, None] - local[:, None]
        squared = pair.square().sum(-1)
        pair_distance = torch.where(active, squared.clamp_min(1e-30), torch.ones_like(squared)).sqrt()
        mu = torch.where(active, (distance[:, start:stop, None] - distance[:, None]) / pair_distance,
                         torch.zeros_like(pair_distance))
        adjustment = a_matrix[atoms[:, start:stop, None], atoms[:, None]]
        smooth = mu + adjustment * (1.0 - mu.square())
        for _ in range(iterations):
            smooth = 0.5 * smooth * (3.0 - smooth.square())
        factor = 1.0 - switch[:, None] * (0.5 * (1.0 + smooth))
        factor = torch.where(active, factor, torch.ones_like(factor))
        logs.append(factor.clamp_min(1e-30).log().sum(-1))
    return _normalized_parent(torch.cat(logs, dim=-1), switch)


@dataclass(frozen=True)
class ExponentialProfiles:
    """``log g_Z(r) = log_prefactor[Z] - r / length`` for every element."""

    length_bohr: float
    log_prefactor: dict[int, float]

    def log_profile(self, distance: torch.Tensor, numbers: torch.Tensor) -> torch.Tensor:
        table = torch.zeros(int(max(self.log_prefactor)) + 1, dtype=distance.dtype, device=distance.device)
        for number, value in self.log_prefactor.items():
            table[number] = value
        return table[numbers] - distance / self.length_bohr

    @classmethod
    def matched_to_becke(cls, length_bohr: float, a_oh: float, bond_bohr: float = 1.81) -> "ExponentialProfiles":
        """Place the O-H boundary of a ``bond_bohr`` bond where Becke does.

        Size-adjusted Becke crosses one half at ``nu = mu + a (1 - mu^2) = 0``
        with ``mu = (r_O - r_H) / R``; the exponential stockholder crosses at
        ``r_O - r_H = length * (log n_O - log n_H)``.
        """

        if abs(a_oh) < 1e-12:
            mu = 0.0
        else:
            mu = (1.0 - math.sqrt(1.0 + 4.0 * a_oh * a_oh)) / (2.0 * a_oh)
        return cls(length_bohr, {1: 0.0, 8: mu * bond_bohr / length_bohr})


def _m4(y: torch.Tensor) -> torch.Tensor:
    return -(2.0 * y).pow(0.6) * torch.log1p(-y)


def _m4_prime(y: torch.Tensor) -> torch.Tensor:
    return (2.0 ** 0.6) * (-0.6 * y.pow(-0.4) * torch.log1p(-y) + y.pow(0.6) / (1.0 - y))


def _m4_second(y: torch.Tensor) -> torch.Tensor:
    return (2.0 ** 0.6) * (0.24 * y.pow(-1.4) * torch.log1p(-y) + 1.2 * y.pow(-0.4) / (1.0 - y)
                           + y.pow(0.6) / (1.0 - y).square())


def m4_inverse(t: torch.Tensor) -> torch.Tensor:
    """``y`` with ``phi(y) = t`` and exact first and second derivatives.

    The root is bracketed by bisection without a tape; a second-order Taylor
    expansion of the inverse about that root then reattaches ``t``.  Its
    value is the root, and its first and second derivatives are the inverse
    function's, which is all a mixed (force-training) derivative needs.
    """

    # Beyond phi(1 - 1e-12) (~70 scale lengths) the density is negligible;
    # clamp so far or padded lanes can never produce a non-finite profile.
    t = t.clamp(max=float(_m4(torch.tensor(1.0 - 1e-12, dtype=torch.float64))))
    with torch.no_grad():
        low = torch.full_like(t, 1e-300)
        high = torch.full_like(t, 1.0 - 1e-16)
        for _ in range(110):
            middle = 0.5 * (low + high)
            above = _m4(middle) > t
            high = torch.where(above, middle, high)
            low = torch.where(above, low, middle)
        root = 0.5 * (low + high)
        first = _m4_prime(root)
        second = _m4_second(root)
        anchor = _m4(root)
    delta = t - anchor
    return root + delta / first - 0.5 * second * delta.square() / first.pow(3)


@dataclass(frozen=True)
class GridDensityProfiles:
    """Balance-heuristic profiles: each element's reference point density.

    ``elements`` maps the template's atomic numbers (pseudopotential valence
    charges in the periodic W16/W64 templates) to ``(scale_bohr, radial
    shells, angular directions)``; the scale is the parent chart's
    Treutler--Ahlrichs ``xi / ln 2`` for that same number.
    """

    elements: dict[int, tuple[float, int, int]]
    # Optional per-element log offsets (Becke-like size adjustment).
    log_offset: tuple[tuple[int, float], ...] = ()
    # Sharpening power q: scores n_Z(r)^q, so foreign weight near a nucleus
    # falls like r^(2q) instead of r^2.
    power: float = 1.0

    def matched_to_becke(self, heavy: int, a_oh: float, bond_bohr: float = 1.81) -> "GridDensityProfiles":
        """Offset the heavy element so the equilibrium O-H boundary sits where
        size-adjusted Becke places it (same crossing rule as the exponential
        stockholder)."""

        if abs(a_oh) < 1e-12:
            mu = 0.0
        else:
            mu = (1.0 - math.sqrt(1.0 + 4.0 * a_oh * a_oh)) / (2.0 * a_oh)
        r_heavy = torch.tensor([0.5 * (1.0 + mu) * bond_bohr], dtype=torch.float64)
        r_light = torch.tensor([bond_bohr], dtype=torch.float64) - r_heavy
        plain = GridDensityProfiles(self.elements)
        gap = (plain.log_profile(r_light, torch.tensor([1])) - plain.log_profile(r_heavy, torch.tensor([heavy])))
        return GridDensityProfiles(self.elements, ((heavy, float(gap)),), self.power)

    def sharpened(self, power: float) -> "GridDensityProfiles":
        return GridDensityProfiles(self.elements, self.log_offset, float(power))

    @classmethod
    def from_rule(cls, numbers, shells: dict[int, int], directions: dict[int, int]) -> "GridDensityProfiles":
        from pyscf.dft.radi import _treutler_ahlrichs_xi

        return cls({int(z): (float(_treutler_ahlrichs_xi[int(z)]) / math.log(2.0), int(shells[int(z)]),
                             int(directions[int(z)])) for z in sorted({int(v) for v in numbers})})

    def log_profile(self, distance: torch.Tensor, numbers: torch.Tensor) -> torch.Tensor:
        size = max(self.elements) + 1
        scale = torch.ones(size, dtype=distance.dtype, device=distance.device)
        count = torch.zeros(size, dtype=distance.dtype, device=distance.device)
        for number, (s, shells, directions) in self.elements.items():
            scale[number] = s
            count[number] = math.log(directions * (shells + 1) / math.pi) - math.log(4.0 * math.pi)
        for number, offset in self.log_offset:
            count[number] += offset
        s = scale[numbers]
        y = m4_inverse(distance / s)
        return self.power * (count[numbers] - 2.0 * torch.log(distance) - torch.log(s)
                             - torch.log(_m4_prime(y)) - 0.5 * torch.log(y * (1.0 - y)))


def stockholder_local_weights(points, centers, cell, domain, numbers, profiles, *, inner, outer):
    """Stockholder weight of each point's parent inside the switched domain."""

    _local, distance = _local_geometry(points, centers, cell, domain)
    switch = radial_switch(distance, inner, outer) * domain.mask
    log_score = profiles.log_profile(distance, numbers[domain.atoms])
    return _normalized_parent(log_score, switch)


def smooth_periodic_partition(points, centers, parent, cell, a_matrix, *, policy, numbers=None,
                              profiles=None, inner=DEFAULT_INNER_BOHR, outer=DEFAULT_OUTER_BOHR,
                              skin=DEFAULT_SKIN_BOHR, point_tile=256, candidate_block=8,
                              custom_mixed=True):
    """Parent partition weights for ``policy``; returns ``(weights, width, images)``."""

    validate_radii(inner, outer, skin)
    if policy not in BECKE_POLICIES and policy not in STOCKHOLDER_POLICIES and policy not in COMPACT_POLICIES:
        raise ValueError(f"unknown smooth partition policy {policy!r}")
    if policy in COMPACT_POLICIES and (numbers is None or not isinstance(profiles, CompactTapers)):
        raise ValueError("compact Becke needs atomic numbers and CompactTapers")
    if policy in STOCKHOLDER_POLICIES and (numbers is None or profiles is None):
        raise ValueError("stockholder partitions need atomic numbers and profiles")
    offsets = image_offsets(cell, outer + skin)
    parts, maximum = [], 0
    for start in range(0, len(points), point_tile):
        stop = min(start + point_tile, len(points))
        domain = radius_domain(points[start:stop], centers, parent[start:stop], cell, offsets,
                               inner=inner, outer=outer, skin=skin)
        maximum = max(maximum, domain.atoms.shape[1])
        if policy in BECKE_POLICIES:
            def value(p, c, lattice, adjustment, domain=domain):
                return becke_local_weights(p, c, lattice, adjustment, domain, inner=inner, outer=outer,
                                           candidate_block=candidate_block,
                                           iterations=BECKE_POLICIES[policy])
        elif policy in COMPACT_POLICIES:
            def value(p, c, lattice, adjustment, domain=domain):
                return becke_local_weights(p, c, lattice, adjustment, domain, inner=inner, outer=outer,
                                           candidate_block=candidate_block,
                                           iterations=COMPACT_POLICIES[policy],
                                           tapers=profiles, numbers=numbers)
        else:
            def value(p, c, lattice, adjustment, domain=domain):
                del adjustment
                return stockholder_local_weights(p, c, lattice, domain, numbers, profiles,
                                                 inner=inner, outer=outer)
        inputs = (points[start:stop], centers, cell, a_matrix)
        parts.append(bounded_mixed_checkpoint(value, *inputs) if custom_mixed else value(*inputs))
    return torch.cat(parts), maximum, len(offsets)


def install_partition_policy(functional, policy: str, *, numbers: torch.Tensor,
                             profiles: ExponentialProfiles | None = None) -> None:
    """Route ``functional``'s partition calls to ``policy``.

    The frozen physics module validates policy names at construction, so the
    functional is built with the accepted policy and switched here.  Calls
    carrying any other policy name are forwarded unchanged.
    """

    import model.pbe_operator.periodic_xc_grid as physics

    original = getattr(physics, "_original_periodic_becke_parent_weights", None)
    original_batch = getattr(physics, "_original_periodic_becke_parent_weights_batch", None)
    if original is None:
        original = physics.periodic_becke_parent_weights
        original_batch = physics.periodic_becke_parent_weights_batch
        physics._original_periodic_becke_parent_weights = original
        physics._original_periodic_becke_parent_weights_batch = original_batch
    routes = getattr(physics, "_partition_routes", {})
    physics._partition_routes = routes
    routes[policy] = (numbers, profiles)

    def single(points, centers, parent, cell, a_matrix, *, partition_policy="nearest-k",
               smooth_inner_bohr=DEFAULT_INNER_BOHR, smooth_outer_bohr=DEFAULT_OUTER_BOHR,
               smooth_skin_bohr=DEFAULT_SKIN_BOHR, point_tile=256, candidate_block=8,
               custom_mixed=False, native_first_order=False, **kwargs):
        if partition_policy not in routes:
            return original(points, centers, parent, cell, a_matrix, partition_policy=partition_policy,
                            smooth_inner_bohr=smooth_inner_bohr, smooth_outer_bohr=smooth_outer_bohr,
                            smooth_skin_bohr=smooth_skin_bohr, point_tile=point_tile,
                            candidate_block=candidate_block, custom_mixed=custom_mixed,
                            native_first_order=native_first_order, **kwargs)
        if kwargs.get("candidate_topology") is not None:
            raise ValueError("cached nearest-K topology cannot certify a smooth radius domain")
        route_numbers, route_profiles = routes[partition_policy]
        weights, width, images = smooth_periodic_partition(
            points, centers, parent, cell, a_matrix, policy=partition_policy,
            numbers=route_numbers.to(points.device), profiles=route_profiles,
            inner=smooth_inner_bohr, outer=smooth_outer_bohr, skin=smooth_skin_bohr,
            point_tile=point_tile, candidate_block=candidate_block,
            custom_mixed=custom_mixed or native_first_order)
        return weights, physics.PeriodicBeckeDiagnostics(width, images, weights.min(), weights.max(),
                                                         weights.mean())

    def batch(points, centers, parent, cell, a_matrix, *, partition_policy="nearest-k", **kwargs):
        if partition_policy not in routes:
            return original_batch(points, centers, parent, cell, a_matrix,
                                  partition_policy=partition_policy, **kwargs)
        kwargs.pop("checkpoint_tiles", None)
        kwargs.pop("candidate_count", None)
        kwargs.pop("image_extent", None)
        rows = [single(p, c, parent, cell, a_matrix, partition_policy=partition_policy,
                       custom_mixed=True, **kwargs) for p, c in zip(points, centers)]
        weights = torch.stack([row[0] for row in rows])
        diagnostics = rows[0][1]
        return weights, physics.PeriodicBeckeDiagnostics(
            max(row[1].candidate_count for row in rows), diagnostics.image_offset_count,
            weights.min(), weights.max(), weights.mean())

    physics.periodic_becke_parent_weights = single
    physics.periodic_becke_parent_weights_batch = batch
    functional.becke_partition_policy = policy
