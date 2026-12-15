"""PySCF-convention real-spherical rotation matrices."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from pyscf import gto


@lru_cache(maxsize=None)
def _reference_polynomial_data(angular: int):
    generator = np.random.default_rng(719 + int(angular))
    count = max(24, 4 * (2 * angular + 1))
    points = generator.normal(size=(count, 3))
    powers = tuple(
        (lx, ly, angular - lx - ly)
        for lx in range(angular, -1, -1)
        for ly in range(angular - lx, -1, -1)
    )
    transform = np.asarray(gto.cart2sph(angular))
    cartesian = np.stack(
        [
            points[:, 0] ** lx
            * points[:, 1] ** ly
            * points[:, 2] ** lz
            for lx, ly, lz in powers
        ],
        axis=1,
    )
    spherical = cartesian @ transform
    return points, powers, transform, np.linalg.pinv(spherical)


@lru_cache(maxsize=None)
def _torch_reference_polynomial_data(
    angular: int,
    dtype: torch.dtype,
    device: torch.device,
):
    """Cache the immutable polynomial/rotation authority on each device."""

    points, powers, transform, inverse = _reference_polynomial_data(angular)
    return (
        torch.as_tensor(points, dtype=dtype, device=device),
        powers,
        torch.as_tensor(transform, dtype=dtype, device=device),
        torch.as_tensor(inverse, dtype=dtype, device=device),
    )


def _spherical_polynomial(
    angular: int, points: torch.Tensor
) -> torch.Tensor:
    _reference, powers, matrix, _inverse = _torch_reference_polynomial_data(
        angular, points.dtype, points.device
    )
    columns = [
        points[..., 0].pow(lx)
        * points[..., 1].pow(ly)
        * points[..., 2].pow(lz)
        for lx, ly, lz in powers
    ]
    cartesian = torch.stack(columns, dim=-1)
    return cartesian @ matrix


def real_spherical_harmonics(
    angular: int, direction: torch.Tensor
) -> torch.Tensor:
    """PySCF-ordered orthonormal real spherical harmonics on the unit sphere."""

    if direction.shape[-1] != 3:
        raise ValueError("directions must end in xyz")
    unit = direction / torch.linalg.vector_norm(
        direction, dim=-1, keepdim=True
    ).clamp_min(1.0e-30)
    return _spherical_polynomial(angular, unit)


def real_spherical_harmonic_components(
    angular: int,
    direction: torch.Tensor,
    start: int,
    stop: int,
) -> torch.Tensor:
    """Memory-bounded subset of PySCF-ordered real harmonics.

    This is algebraically identical to slicing :func:`real_spherical_harmonics`
    but accumulates Cartesian monomials directly into the requested output
    columns.  The stationary large-system Ewald force can therefore stream one
    ``m`` channel without materializing all ``2*l+1`` reciprocal meshes.
    """

    channels = 2 * int(angular) + 1
    if not 0 <= int(start) < int(stop) <= channels:
        raise ValueError("invalid real-spherical component slice")
    if direction.shape[-1] != 3:
        raise ValueError("directions must end in xyz")
    unit = direction / torch.linalg.vector_norm(
        direction, dim=-1, keepdim=True
    ).clamp_min(1.0e-30)
    _reference, powers, matrix, _inverse = _torch_reference_polynomial_data(
        angular, direction.dtype, direction.device
    )
    selected = matrix[:, int(start) : int(stop)]
    result = direction.new_zeros(direction.shape[:-1] + (int(stop) - int(start),))
    x, y, z = unit.unbind(-1)
    for power_index, (lx, ly, lz) in enumerate(powers):
        monomial = x.pow(lx) * y.pow(ly) * z.pow(lz)
        result.add_(monomial[..., None] * selected[power_index])
    return result


def real_spherical_harmonics_with_gradient(
    angular: int, direction: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Real harmonics and Cartesian derivatives with respect to direction."""

    if direction.shape[-1] != 3:
        raise ValueError("directions must end in xyz")
    radius = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    unit = direction / radius.clamp_min(1.0e-30)
    _reference, powers, matrix, _inverse = _torch_reference_polynomial_data(
        angular, direction.dtype, direction.device
    )
    monomials = []
    derivatives = []
    x, y, z = unit.unbind(-1)
    for lx, ly, lz in powers:
        monomials.append(x.pow(lx) * y.pow(ly) * z.pow(lz))
        derivatives.append(
            torch.stack(
                (
                    lx * x.pow(max(lx - 1, 0)) * y.pow(ly) * z.pow(lz)
                    if lx else torch.zeros_like(x),
                    ly * x.pow(lx) * y.pow(max(ly - 1, 0)) * z.pow(lz)
                    if ly else torch.zeros_like(x),
                    lz * x.pow(lx) * y.pow(ly) * z.pow(max(lz - 1, 0))
                    if lz else torch.zeros_like(x),
                ),
                dim=-1,
            )
        )
    values = torch.stack(monomials, dim=-1) @ matrix
    unit_gradient = torch.einsum(
        "...pc,pm->...mc", torch.stack(derivatives, dim=-2), matrix
    )
    projector = (
        torch.eye(3, dtype=direction.dtype, device=direction.device)
        - unit[..., :, None] * unit[..., None, :]
    ) / radius.clamp_min(1.0e-30)[..., None]
    gradient = torch.einsum("...mi,...ij->...mj", unit_gradient, projector)
    gradient = torch.where(radius[..., None] > 1.0e-14, gradient, 0.0)
    return values, gradient


def real_spherical_rotation(
    angular: int, rotation: torch.Tensor
) -> torch.Tensor:
    """Representation ``D`` satisfying ``Y(R x) = Y(x) D``."""

    if rotation.shape[-2:] != (3, 3):
        raise ValueError("rotation matrices must end in [3,3]")
    if angular == 0:
        return rotation.new_ones(*rotation.shape[:-2], 1, 1)
    sample, _powers, _transform, left = _torch_reference_polynomial_data(
        angular, rotation.dtype, rotation.device
    )
    rotated = torch.einsum("...ij,pj->...pi", rotation, sample)
    values = _spherical_polynomial(angular, rotated)
    return torch.einsum("qp,...pr->...qr", left, values)


def rotation_z_to_vector(vector: torch.Tensor) -> torch.Tensor:
    """Proper rotation taking the positive z axis to ``vector``."""

    if vector.shape[-1] != 3:
        raise ValueError("vectors must end in xyz")
    norm = torch.linalg.vector_norm(vector, dim=-1)
    unit = vector / norm.clamp_min(1.0e-30)[..., None]
    ux, uy, uz = unit.unbind(-1)
    # Rodrigues formula specialized to z -> u.  At the south pole use the
    # fixed pi rotation about x; at zero separation use identity.
    denominator = (1.0 + uz).clamp_min(1.0e-12)
    rotation = vector.new_empty(*vector.shape[:-1], 3, 3)
    rotation[..., 0, 0] = 1.0 - ux.square() / denominator
    rotation[..., 0, 1] = -ux * uy / denominator
    rotation[..., 0, 2] = ux
    rotation[..., 1, 0] = -ux * uy / denominator
    rotation[..., 1, 1] = 1.0 - uy.square() / denominator
    rotation[..., 1, 2] = uy
    rotation[..., 2, 0] = -ux
    rotation[..., 2, 1] = -uy
    rotation[..., 2, 2] = uz
    south = uz < -1.0 + 1.0e-8
    # Construct constants directly on the accelerator. ``new_tensor([...])``
    # performs a host-to-device copy, which is illegal during CUDA graph
    # capture even though the values are static.
    identity = torch.eye(3, dtype=vector.dtype, device=vector.device)
    south_sign = 2.0 * identity[0] - identity.sum(dim=0)
    south_rotation = identity * south_sign
    rotation = torch.where(
        south[..., None, None], south_rotation, rotation
    )
    return torch.where(
        (norm < 1.0e-14)[..., None, None], identity, rotation
    )


def contracted_spherical_rotation(
    angular: int,
    contractions: int,
    rotation: torch.Tensor,
) -> torch.Tensor:
    """Block-diagonal rotation for contraction-major spherical AOs."""

    base = real_spherical_rotation(angular, rotation)
    if contractions == 1:
        return base
    identity = torch.eye(
        contractions, dtype=rotation.dtype, device=rotation.device
    )
    return torch.einsum("ab,...ij->...aibj", identity, base).reshape(
        *rotation.shape[:-2],
        contractions * (2 * angular + 1),
        contractions * (2 * angular + 1),
    )
