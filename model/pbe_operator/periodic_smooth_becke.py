"""C3 local periodic Becke partition with complete, buffered radius domains.

For each image i, s_i is a radial switch equal to one inside the core and
zero outside the support radius. Define

    a_i = s_i prod_{j != i} [1 - s_j (1 - f_ij)],  p_i = a_i / sum_j a_j.

A departing image must disappear as BOTH a score row and a product column.
The old nearest-K partition omitted finite factors at rank exchanges. Here
all images inside the physical radius are included, without a capacity cap;
topology changes take place where the switch and its first three derivatives
vanish. The skin is computational padding, not a physical parameter.

This periodic-liquid policy requires an untapered center to cover every
point. An uncovered/vacuum domain is rejected, never normalized from zeros.
Use a larger declared core/support for a different physical coverage regime.
Only a tile's smooth tape is live in either reverse; no forward JVP is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import torch

from .bounded_mixed_reverse import bounded_mixed_checkpoint


POLICY = "smooth-radius-v1"
DEFAULT_INNER_BOHR = 10.0
DEFAULT_OUTER_BOHR = 6.0 / 0.529177210903
DEFAULT_SKIN_BOHR = 0.5


def validate_radii(inner: float, outer: float, skin: float) -> None:
    if not all(math.isfinite(v) for v in (inner, outer, skin)) or not (0 < inner < outer and skin >= 0):
        raise ValueError("smooth Becke requires finite 0 < inner < outer and skin >= 0 (bohr)")


def radial_switch(distance: torch.Tensor, inner: float, outer: float) -> torch.Tensor:
    """Stable complement of the seventh-degree smoothstep (C3 endpoints)."""
    t = ((distance - inner) / (outer - inner)).clamp(0.0, 1.0)
    return (1.0 - t).pow(4) * (1.0 + t * (4.0 + t * (10.0 + 20.0 * t)))


@dataclass(frozen=True)
class RadiusDomain:
    atoms: torch.Tensor
    shifts: torch.Tensor
    mask: torch.Tensor


def image_offsets(cell: torch.Tensor, radius: float) -> torch.Tensor:
    """Complete stencil around rounded fractional displacement, even skew cells.

    ||d|| <= radius implies |(d inv(cell))_i| <= radius ||inv(cell)[:,i]||.
    Rounding to the nearest fractional image adds at most one half per axis.
    The image offset is an integer, so floor of this bound is sufficient.
    A small outward tolerance protects floating-point/integer boundaries.
    """
    inverse = torch.linalg.inv(cell.detach())
    bounds = (radius * torch.linalg.vector_norm(inverse, dim=0) + 0.5 + 1e-12).floor().long()
    limits = [int(v) for v in bounds.cpu().tolist()]
    return torch.tensor(list(itertools.product(*(range(-n, n + 1) for n in limits))),
                        dtype=cell.dtype, device=cell.device)


@torch.no_grad()
def radius_domain(points, centers, parent, cell, offsets, *, inner, outer, skin, atom_block=8):
    """All images in the radius+skin, plus the explicitly requested parent.

    Ragged rows are padded with inert masked lanes. No top-K truncation and
    no minimum-image-only approximation are permitted.
    """
    if atom_block < 1:
        raise ValueError("atom block must be positive")
    inverse = torch.linalg.inv(cell)
    point_parts, atom_parts, shift_parts = [], [], []
    covered = ((points - centers[parent]).square().sum(-1) <= inner * inner)
    for start in range(0, len(centers), atom_block):
        current = centers[start:start + atom_block]
        nearest = torch.round((points[:, None] - current[None]) @ inverse)
        shifts = nearest[:, :, None] + offsets[None, None]
        local = current[None, :, None] + shifts @ cell
        distance2 = (points[:, None, None] - local).square().sum(-1)
        covered |= (distance2 <= inner * inner).flatten(1).any(-1)
        atoms = torch.arange(start, start + len(current), device=points.device)[None, :, None]
        primary = (atoms == parent[:, None, None]) & (shifts == 0).all(-1)
        valid = (distance2 < (outer + skin) ** 2) & ~primary
        point, column = torch.nonzero(valid.flatten(1), as_tuple=True)
        point_parts.append(point)
        atom_parts.append(start + column // len(offsets))
        shift_parts.append(shifts.flatten(1, 2)[point, column].long())
    if not bool(covered.all()):
        raise ValueError("smooth Becke has points outside every untapered core; enlarge the declared radii")
    point = torch.cat(point_parts)
    atoms = torch.cat(atom_parts)
    shifts = torch.cat(shift_parts)
    counts = torch.bincount(point, minlength=len(points))
    width = int(counts.max()) + 1
    order = torch.argsort(point, stable=True)
    point, atoms, shifts = point[order], atoms[order], shifts[order]
    offsets_by_point = counts.cumsum(0) - counts
    column = torch.arange(len(point), device=points.device) - offsets_by_point[point] + 1
    padded_atoms = parent[:, None].expand(-1, width).clone()
    padded_shifts = torch.zeros(len(points), width, 3, device=points.device, dtype=torch.long)
    mask = torch.zeros(len(points), width, device=points.device, dtype=torch.bool)
    mask[:, 0] = True
    padded_atoms[point, column] = atoms
    padded_shifts[point, column] = shifts
    mask[point, column] = True
    return RadiusDomain(padded_atoms, padded_shifts, mask)


def local_weights(points, centers, cell, a_matrix, domain, *, inner, outer, candidate_block):
    """Differentiable FP64/FP32 authority; return the requested parent weight."""
    atoms, mask = domain.atoms, domain.mask
    local = centers[atoms] + domain.shifts.to(cell) @ cell
    # Norms are regularized before sqrt, including masked/coincident lanes;
    # masking after an undefined norm Hessian would still yield 0*NaN.
    distance = (points[:, None] - local).square().sum(-1).clamp_min(1e-30).sqrt()
    switch = radial_switch(distance, inner, outer) * mask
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
        for _ in range(3):
            smooth = 0.5 * smooth * (3.0 - smooth.square())
        factor = 1.0 - switch[:, None] * (0.5 * (1.0 + smooth))
        factor = torch.where(active, factor, torch.ones_like(factor))
        logs.append(factor.clamp_min(1e-30).log().sum(-1))
    log_product = torch.cat(logs, dim=-1)
    positive = switch > 0
    shift = torch.where(positive, log_product, -torch.inf).max(-1, keepdim=True).values.detach()
    # Multiplying the switch outside the logarithm preserves exact zero and
    # C3 switch derivatives; even padded exponent arguments must stay finite.
    exponent = torch.where(positive, log_product - shift, torch.zeros_like(log_product))
    scores = switch * exponent.exp()
    return scores[:, 0] / scores.sum(-1)


def smooth_periodic_becke(points, centers, parent, cell, a_matrix, *,
                          inner=DEFAULT_INNER_BOHR, outer=DEFAULT_OUTER_BOHR,
                          skin=DEFAULT_SKIN_BOHR, point_tile=256, candidate_block=8,
                          custom_mixed=True):
    """Complete radius partition; returns values and actual padded dimensions.

    The supplied point/center/cell/adjustment tensors are explicit derivative
    inputs. Discrete image ownership is immutable for both reverses of one
    evaluation, and rebuilt on the next evaluation only in the zero shell.
    """
    validate_radii(inner, outer, skin)
    if not len(points) or not len(centers) or point_tile < 1 or candidate_block < 1:
        raise ValueError("smooth Becke requires nonempty points/centers and positive tile sizes")
    offsets = image_offsets(cell, outer + skin)
    parts, maximum = [], 0
    for start in range(0, len(points), point_tile):
        stop = min(start + point_tile, len(points))
        domain = radius_domain(points[start:stop], centers, parent[start:stop], cell, offsets,
                               inner=inner, outer=outer, skin=skin)
        maximum = max(maximum, domain.atoms.shape[1])

        def value(p, c, lattice, adjustment, domain=domain):
            return local_weights(p, c, lattice, adjustment, domain,
                                 inner=inner, outer=outer, candidate_block=candidate_block)

        inputs = (points[start:stop], centers, cell, a_matrix)
        parts.append(bounded_mixed_checkpoint(value, *inputs) if custom_mixed else value(*inputs))
    return torch.cat(parts), maximum, len(offsets)
