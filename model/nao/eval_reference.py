"""Vectorized reference evaluator for compiled numerical orbitals.

This is the correctness implementation used before introducing a fused
CUDA/Triton kernel.  It contains no primitive Gaussian exponentials.
"""

from __future__ import annotations

import torch

from model.nao.radial_spline import evaluate_quintic


def _groups(compiled):
    from model.grids.ao import _shell_shape_groups

    return _shell_shape_groups(compiled.gaussian_basis)


def _packed_table(compiled, shell_indices: list[int]) -> torch.Tensor:
    key = tuple(shell_indices)
    try:
        position = compiled.group_indices.index(key)
    except (AttributeError, ValueError):
        # Compatibility with early serialized compiler artifacts.
        return torch.stack(
            [compiled.tables[index].coefficients for index in shell_indices]
        )
    return compiled.group_tables[position]


def _radial_group(
    compiled,
    shell_indices: list[int],
    radius: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a same-shape shell group at radii ``[shell,grid]``."""

    spacing = compiled.spacing
    intervals = compiled.tables[shell_indices[0]].coefficients.shape[0]
    scaled = radius / spacing
    index = torch.floor(scaled).to(torch.long).clamp(0, intervals - 1)
    local = (scaled - index).clamp(0.0, 1.0)
    table = _packed_table(compiled, shell_indices)
    shell = torch.arange(len(shell_indices), device=radius.device)[:, None]
    coefficients = table[shell, index]
    value, first, second = evaluate_quintic(
        coefficients,
        local[..., None],
        spacing,
    )
    outside = radius > compiled.maximum_radius
    value = value.masked_fill(outside[..., None], 0.0)
    first = first.masked_fill(outside[..., None], 0.0)
    second = second.masked_fill(outside[..., None], 0.0)
    return value, first, second


def _radial_group_batch(
    compiled,
    shell_indices: list[int],
    radius: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate radii shaped ``[batch,shell,grid]``."""

    spacing = compiled.spacing
    intervals = compiled.tables[shell_indices[0]].coefficients.shape[0]
    scaled = radius / spacing
    index = torch.floor(scaled).to(torch.long).clamp(0, intervals - 1)
    local = (scaled - index).clamp(0.0, 1.0)
    table = _packed_table(compiled, shell_indices)
    shell = torch.arange(len(shell_indices), device=radius.device)[None, :, None]
    coefficients = table[shell, index]
    value, first, second = evaluate_quintic(
        coefficients,
        local[..., None],
        spacing,
    )
    outside = radius > compiled.maximum_radius
    value = value.masked_fill(outside[..., None], 0.0)
    first = first.masked_fill(outside[..., None], 0.0)
    second = second.masked_fill(outside[..., None], 0.0)
    return value, first, second


def _assemble_group(
    shells,
    displacement: torch.Tensor,
    radial: torch.Tensor,
    radial_first: torch.Tensor,
    radial_second: torch.Tensor,
    *,
    want_hessian: bool,
):
    from model.grids.ao import _group_monomials_with_derivatives

    polynomial, polynomial_gradient, polynomial_hessian = (
        _group_monomials_with_derivatives(
            shells[0].cartesian_powers,
            displacement,
            want_hessian=want_hessian,
        )
    )
    transform = shells[0].cart_to_spherical
    radius = torch.linalg.vector_norm(displacement, dim=-1)
    inverse_radius = torch.where(
        radius > 1.0e-12, radius.reciprocal(), torch.zeros_like(radius)
    )
    unit = displacement * inverse_radius[..., None]
    first_over_radius = torch.where(
        radius[..., None] > 1.0e-8,
        radial_first * inverse_radius[..., None],
        radial_second,
    )
    values = []
    gradients = []
    hessians = []
    eye = torch.eye(3, dtype=displacement.dtype, device=displacement.device)
    for contraction in range(radial.shape[-1]):
        g = radial[..., contraction]
        gp = radial_first[..., contraction]
        gpp = radial_second[..., contraction]
        cartesian = g[..., None] * polynomial
        cartesian_gradient = (
            gp[:, None, :, None] * unit.permute(0, 2, 1)[..., None] * polynomial[:, None]
            + g[:, None, :, None] * polynomial_gradient
        )
        values.append(cartesian @ transform)
        gradients.append(
            torch.einsum("sxgk,kq->sxgq", cartesian_gradient, transform)
        )
        if not want_hessian:
            continue
        gp_r = first_over_radius[..., contraction]
        anisotropic = torch.where(
            radius > 1.0e-8,
            (gpp - gp_r) * inverse_radius.square(),
            torch.zeros_like(gpp),
        )
        x = displacement.permute(0, 2, 1)
        cartesian_hessian = (
            anisotropic[:, None, None, :, None]
            * x[:, :, None, :, None]
            * x[:, None, :, :, None]
            * polynomial[:, None, None]
            + gp_r[:, None, None, :, None]
            * eye[None, :, :, None, None]
            * polynomial[:, None, None]
            + gp[:, None, None, :, None]
            * (
                unit.permute(0, 2, 1)[:, :, None, :, None]
                * polynomial_gradient[:, None]
                + unit.permute(0, 2, 1)[:, None, :, :, None]
                * polynomial_gradient[:, :, None]
            )
            + g[:, None, None, :, None] * polynomial_hessian
        )
        hessians.append(
            torch.einsum("sxygk,kq->sxygq", cartesian_hessian, transform)
        )
    return (
        torch.stack(values, dim=2),
        torch.stack(gradients, dim=3),
        torch.stack(hessians, dim=4) if want_hessian else None,
    )


def eval_nao_grad_hessian(compiled, atom_coords, grid_coords):
    """Evaluate AO values, Cartesian gradients, and Hessians."""

    if compiled.compact_only:
        raise ValueError(
            "dense NAO evaluation requires compact_only=False at compilation"
        )
    shell_values = {}
    shell_gradients = {}
    shell_hessians = {}
    ng = grid_coords.shape[0]
    for group in _groups(compiled):
        indices = [index for index, _ in group]
        shells = [shell for _, shell in group]
        atoms = torch.as_tensor(
            [shell.ia for shell in shells],
            dtype=torch.long,
            device=atom_coords.device,
        )
        displacement = grid_coords[None] - atom_coords[atoms, None]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial = _radial_group(compiled, indices, radius)
        value, gradient, hessian = _assemble_group(
            shells, displacement, *radial, want_hessian=True
        )
        for local, shell_index in enumerate(indices):
            shell_values[shell_index] = value[local].reshape(ng, -1)
            shell_gradients[shell_index] = gradient[local].reshape(3, ng, -1)
            shell_hessians[shell_index] = hessian[local].reshape(3, 3, ng, -1)
    count = len(compiled.tables)
    return (
        torch.cat([shell_values[i] for i in range(count)], dim=1),
        torch.cat([shell_gradients[i] for i in range(count)], dim=2),
        torch.cat([shell_hessians[i] for i in range(count)], dim=3),
    )


def eval_nao_and_grad(compiled, atom_coords, grid_coords):
    """Evaluate AO values and gradients from numerical radial tables."""

    value, gradient, _ = eval_nao_grad_hessian(
        compiled, atom_coords, grid_coords
    )
    return value, gradient


def eval_nao_and_grad_batch(compiled, atom_coords, grid_coords):
    """Batched correctness path.

    The radial interpolation is vectorized within every frame and shell group;
    a fused homogeneous-batch kernel is the next performance milestone.
    """

    rows = [
        eval_nao_and_grad(compiled, atom_coords[i], grid_coords[i])
        for i in range(atom_coords.shape[0])
    ]
    return (
        torch.stack([row[0] for row in rows]),
        torch.stack([row[1] for row in rows]),
    )
