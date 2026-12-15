"""Torch spherical-Gaussian AO values, gradients, and Hessians.

Contracted spherical Gaussians evaluated analytically in torch, differentiable in
both AO centers and grid coordinates. Libcint's normalized radial contractions
are multiplied by Cartesian monomials and PySCF's real ``cart2sph`` transform.
This covers s/p/d/f (and higher angular momenta supported by ``cart2sph``) in
exact PySCF spherical order, including analytic first and second spatial
derivatives required by GGA forces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

__all__ = [
    "BasisData",
    "extract_basis",
    "eval_ao_values",
    "eval_ao_and_grad",
    "eval_ao_and_grad_batch_fused_vjp",
    "eval_ao_grad_hessian",
    "eval_ao_directional_derivatives",
]

@dataclass
class Shell:
    ia: int
    angular: int
    exps: torch.Tensor  # (nprim,)
    coeffs: torch.Tensor  # (nprim, nctr)
    cartesian_powers: tuple[tuple[int, int, int], ...]
    cart_to_spherical: torch.Tensor  # (ncart, 2*l+1)


@dataclass
class BasisData:
    shells: list[Shell]
    nao: int
    ao_atom: torch.Tensor
    screening_tolerance: float | None = None
    screening_width: float = 2.0


def extract_basis(mol, dtype=torch.float64, device="cpu") -> BasisData:
    """Per-shell (atom, l, exponents, coefficients) from libcint _env."""
    from pyscf import gto
    from pyscf.gto.mole import ANG_OF, ATOM_OF, NCTR_OF, NPRIM_OF, PTR_COEFF, PTR_EXP

    env = mol._env
    shells: list[Shell] = []
    ao_atom: list[int] = []
    nao = 0
    for ish in range(mol.nbas):
        bas = mol._bas[ish]
        ia, angular = int(bas[ATOM_OF]), int(bas[ANG_OF])
        nprim, nctr = int(bas[NPRIM_OF]), int(bas[NCTR_OF])
        exps = np.array(env[bas[PTR_EXP] : bas[PTR_EXP] + nprim], dtype=np.float64)
        coeffs = np.array(
            env[bas[PTR_COEFF] : bas[PTR_COEFF] + nprim * nctr], dtype=np.float64
        ).reshape(nctr, nprim).T  # (nprim, nctr)
        powers = tuple(
            (lx, ly, angular - lx - ly)
            for lx in range(angular, -1, -1)
            for ly in range(angular - lx, -1, -1)
        )
        shells.append(
            Shell(
                ia=ia,
                angular=angular,
                exps=torch.as_tensor(exps, dtype=dtype, device=device),
                coeffs=torch.as_tensor(coeffs, dtype=dtype, device=device),
                cartesian_powers=powers,
                cart_to_spherical=torch.as_tensor(
                    np.asarray(gto.cart2sph(angular)),
                    dtype=dtype,
                    device=device,
                ),
            )
        )
        shell_nao = (2 * angular + 1) * nctr
        ao_atom.extend([ia] * shell_nao)
        nao += shell_nao
    return BasisData(
        shells=shells,
        nao=nao,
        ao_atom=torch.as_tensor(ao_atom, dtype=torch.long, device=device),
    )


def _monomials_with_derivatives(shell: Shell, displacement, want_hessian):
    """Cartesian monomials and their first/second derivatives."""
    ng = displacement.shape[0]
    ncart = len(shell.cartesian_powers)
    values = displacement.new_empty(ng, ncart)
    gradients = displacement.new_zeros(3, ng, ncart)
    hessians = (
        displacement.new_zeros(3, 3, ng, ncart)
        if want_hessian
        else None
    )
    coordinates = displacement.unbind(-1)
    for column, powers in enumerate(shell.cartesian_powers):
        value = displacement.new_ones(ng)
        for axis, power in enumerate(powers):
            if power:
                value = value * coordinates[axis].pow(power)
        values[:, column] = value
        for axis, power in enumerate(powers):
            if power:
                derivative = displacement.new_full((ng,), float(power))
                for other_axis, other_power in enumerate(powers):
                    exponent = other_power - (other_axis == axis)
                    if exponent:
                        derivative = (
                            derivative
                            * coordinates[other_axis].pow(exponent)
                        )
                gradients[axis, :, column] = derivative
        if not want_hessian:
            continue
        for first in range(3):
            for second in range(3):
                prefactor = powers[first] * (
                    powers[second] - (first == second)
                )
                if prefactor == 0:
                    continue
                derivative = displacement.new_full(
                    (ng,), float(prefactor)
                )
                for axis, power in enumerate(powers):
                    exponent = (
                        power
                        - (axis == first)
                        - (axis == second)
                    )
                    if exponent:
                        derivative = derivative * coordinates[axis].pow(
                            exponent
                        )
                hessians[first, second, :, column] = derivative
    return values, gradients, hessians


def _monomial_values(shell: Shell, displacement):
    """Cartesian monomials without allocating derivative tensors."""
    values = displacement.new_empty(
        displacement.shape[0], len(shell.cartesian_powers)
    )
    coordinates = displacement.unbind(-1)
    for column, powers in enumerate(shell.cartesian_powers):
        value = displacement.new_ones(displacement.shape[0])
        for axis, power in enumerate(powers):
            if power:
                value = value * coordinates[axis].pow(power)
        values[:, column] = value
    return values


def eval_ao_values(
    basis: BasisData, atom_coords, grid_coords
) -> torch.Tensor:
    """Evaluate spherical AO values without gradient/Hessian intermediates.

    Coordinate autodiff through this routine still supplies all derivatives
    required by an energy/force loss. The distinction is that the forward graph
    contains only AO values, which is the appropriate hot path for an
    auxiliary-density functional.
    """
    if basis.shells:
        work_dtype = basis.shells[0].exps.dtype
        atom_coords = atom_coords.to(work_dtype)
        grid_coords = grid_coords.to(work_dtype)
    if (
        basis.shells
        and getattr(basis, "screening_tolerance", None) is None
    ):
        return _eval_ao_values_grouped(
            basis, atom_coords, grid_coords
        )
    ng = grid_coords.shape[0]
    values: list[torch.Tensor] = []
    for shell in basis.shells:
        displacement = grid_coords - atom_coords[shell.ia]
        radius2 = displacement.square().sum(-1)
        tolerance = getattr(basis, "screening_tolerance", None)
        if tolerance is not None:
            maximum_log_value = -shell.exps.min() * radius2.min()
            if bool(
                (
                    maximum_log_value <= float(np.log(tolerance))
                ).detach()
            ):
                nspherical = 2 * shell.angular + 1
                values.extend(
                    displacement.new_zeros(ng, nspherical)
                    for _ in range(shell.coeffs.shape[1])
                )
                continue
        log_value = (
            -shell.exps.unsqueeze(0) * radius2.unsqueeze(1)
        )
        exponential = torch.exp(log_value)
        if tolerance is None:
            screened = exponential
        else:
            threshold = float(np.log(tolerance))
            width = float(getattr(basis, "screening_width", 2.0))
            coordinate = (log_value - threshold) / width
            interior = coordinate.clamp(0.0, 1.0)
            mask = (
                6.0 * interior.pow(5)
                - 15.0 * interior.pow(4)
                + 10.0 * interior.pow(3)
            )
            screened = exponential * mask
        radial = screened @ shell.coeffs
        polynomial = _monomial_values(shell, displacement)
        transform = shell.cart_to_spherical
        for contraction in range(shell.coeffs.shape[1]):
            cartesian = (
                radial[:, contraction].unsqueeze(1) * polynomial
            )
            values.append(cartesian @ transform)
    return torch.cat(values, dim=1)


def _shell_shape_groups(
    basis: BasisData,
) -> tuple[tuple[tuple[int, Shell], ...], ...]:
    """Group shells that share tensor shapes for vectorized evaluation."""
    groups: dict[
        tuple[int, int, int],
        list[tuple[int, Shell]],
    ] = {}
    for index, shell in enumerate(basis.shells):
        key = (
            shell.angular,
            int(shell.exps.numel()),
            int(shell.coeffs.shape[1]),
        )
        groups.setdefault(key, []).append((index, shell))
    return tuple(tuple(group) for group in groups.values())


def _group_monomials_with_derivatives(
    powers: tuple[tuple[int, int, int], ...],
    displacement: torch.Tensor,
    *,
    want_hessian: bool,
):
    """Cartesian monomials for ``(shell, grid, xyz)`` displacements."""
    coordinates = displacement.unbind(-1)
    values = []
    gradient_columns = []
    hessian_columns = []
    for power in powers:
        value = displacement.new_ones(displacement.shape[:2])
        for axis, exponent in enumerate(power):
            if exponent:
                value = value * coordinates[axis].pow(exponent)
        values.append(value)
        gradients = []
        hessians = []
        for first in range(3):
            prefactor = power[first]
            derivative = displacement.new_zeros(
                displacement.shape[:2]
            )
            if prefactor:
                derivative = displacement.new_full(
                    displacement.shape[:2], float(prefactor)
                )
                for axis, exponent in enumerate(power):
                    reduced = exponent - int(axis == first)
                    if reduced:
                        derivative = (
                            derivative
                            * coordinates[axis].pow(reduced)
                        )
            gradients.append(derivative)
            if not want_hessian:
                continue
            axis_hessians = []
            for second in range(3):
                second_prefactor = prefactor * (
                    power[second] - int(first == second)
                )
                second_derivative = displacement.new_zeros(
                    displacement.shape[:2]
                )
                if second_prefactor:
                    second_derivative = displacement.new_full(
                        displacement.shape[:2],
                        float(second_prefactor),
                    )
                    for axis, exponent in enumerate(power):
                        reduced = (
                            exponent
                            - int(axis == first)
                            - int(axis == second)
                        )
                        if reduced:
                            second_derivative = (
                                second_derivative
                                * coordinates[axis].pow(reduced)
                            )
                axis_hessians.append(second_derivative)
            hessians.append(torch.stack(axis_hessians, dim=1))
        gradient_columns.append(torch.stack(gradients, dim=1))
        if want_hessian:
            hessian_columns.append(torch.stack(hessians, dim=1))
    return (
        torch.stack(values, dim=-1),
        torch.stack(gradient_columns, dim=-1),
        (
            torch.stack(hessian_columns, dim=-1)
            if want_hessian
            else None
        ),
    )


def _group_monomials_directional(
    powers: tuple[tuple[int, int, int], ...],
    displacement: torch.Tensor,
    velocity: torch.Tensor,
):
    """Monomials, gradients, and K directional gradient responses."""
    coordinates = displacement.unbind(-1)
    velocity_axes = velocity.unbind(-1)
    values = []
    gradients = []
    directional_values = []
    directional_gradients = []
    for power in powers:
        value = displacement.new_ones(displacement.shape[:2])
        for axis, exponent in enumerate(power):
            if exponent:
                value = value * coordinates[axis].pow(exponent)
        values.append(value)
        axis_gradients = []
        axis_directional_gradients = []
        directional_value = velocity.new_zeros(
            velocity.shape[:3]
        )
        for first in range(3):
            prefactor = power[first]
            derivative = displacement.new_zeros(
                displacement.shape[:2]
            )
            if prefactor:
                derivative = displacement.new_full(
                    displacement.shape[:2], float(prefactor)
                )
                for axis, exponent in enumerate(power):
                    reduced = exponent - int(axis == first)
                    if reduced:
                        derivative = (
                            derivative
                            * coordinates[axis].pow(reduced)
                        )
            axis_gradients.append(derivative)
            directional_value = (
                directional_value
                + velocity_axes[first] * derivative.unsqueeze(0)
            )
            directional_derivative = velocity.new_zeros(
                velocity.shape[:3]
            )
            for second in range(3):
                second_prefactor = prefactor * (
                    power[second] - int(first == second)
                )
                if second_prefactor == 0:
                    continue
                second_derivative = displacement.new_full(
                    displacement.shape[:2],
                    float(second_prefactor),
                )
                for axis, exponent in enumerate(power):
                    reduced = (
                        exponent
                        - int(axis == first)
                        - int(axis == second)
                    )
                    if reduced:
                        second_derivative = (
                            second_derivative
                            * coordinates[axis].pow(reduced)
                        )
                directional_derivative = (
                    directional_derivative
                    + velocity_axes[second]
                    * second_derivative.unsqueeze(0)
                )
            axis_directional_gradients.append(
                directional_derivative
            )
        gradients.append(torch.stack(axis_gradients, dim=1))
        directional_values.append(directional_value)
        directional_gradients.append(
            torch.stack(axis_directional_gradients, dim=2)
        )
    return (
        torch.stack(values, dim=-1),
        torch.stack(gradients, dim=-1),
        torch.stack(directional_values, dim=-1),
        torch.stack(directional_gradients, dim=-1),
    )


def _eval_ao_values_grouped(
    basis: BasisData,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
) -> torch.Tensor:
    """Value-only counterpart of the grouped force-path evaluator."""
    ng = grid_coords.shape[0]
    shell_values: dict[int, torch.Tensor] = {}
    for group in _shell_shape_groups(basis):
        indices = [index for index, _shell in group]
        shells = [shell for _index, shell in group]
        atom_indices = torch.as_tensor(
            [shell.ia for shell in shells],
            dtype=torch.long,
            device=atom_coords.device,
        )
        displacement = (
            grid_coords.unsqueeze(0)
            - atom_coords[atom_indices].unsqueeze(1)
        )
        radius2 = displacement.square().sum(-1)
        exponents = torch.stack(
            [shell.exps for shell in shells]
        )
        coefficients = torch.stack(
            [shell.coeffs for shell in shells]
        )
        radial = torch.einsum(
            "sgp,spc->sgc",
            torch.exp(
                -radius2.unsqueeze(-1)
                * exponents.unsqueeze(1)
            ),
            coefficients,
        )
        polynomial, _gradient, _hessian = (
            _group_monomials_with_derivatives(
                shells[0].cartesian_powers,
                displacement,
                want_hessian=False,
            )
        )
        transformed = (
            radial.unsqueeze(-1)
            * polynomial.unsqueeze(2)
        ) @ shells[0].cart_to_spherical
        for group_index, shell_index in enumerate(indices):
            shell_values[shell_index] = transformed[
                group_index
            ].reshape(ng, -1)
    return torch.cat(
        [shell_values[index] for index in range(len(basis.shells))],
        dim=1,
    )


def _eval_ao_grouped(
    basis: BasisData,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    *,
    want_hessian: bool,
):
    """Evaluate unscreened shells in launch-efficient shape groups."""
    ng = grid_coords.shape[0]
    shell_values: dict[int, torch.Tensor] = {}
    shell_gradients: dict[int, torch.Tensor] = {}
    shell_hessians: dict[int, torch.Tensor] = {}
    eye = torch.eye(
        3, dtype=grid_coords.dtype, device=grid_coords.device
    )
    for group in _shell_shape_groups(basis):
        indices = [index for index, _shell in group]
        shells = [shell for _index, shell in group]
        atom_indices = torch.as_tensor(
            [shell.ia for shell in shells],
            dtype=torch.long,
            device=atom_coords.device,
        )
        displacement = (
            grid_coords.unsqueeze(0)
            - atom_coords[atom_indices].unsqueeze(1)
        )
        radius2 = displacement.square().sum(-1)
        exponents = torch.stack(
            [shell.exps for shell in shells]
        )
        coefficients = torch.stack(
            [shell.coeffs for shell in shells]
        )
        exponential = torch.exp(
            -radius2.unsqueeze(-1)
            * exponents.unsqueeze(1)
        )
        radial = torch.einsum(
            "sgp,spc->sgc", exponential, coefficients
        )
        radial_p = torch.einsum(
            "sgp,spc->sgc",
            exponential * (-exponents).unsqueeze(1),
            coefficients,
        )
        radial_pp = torch.einsum(
            "sgp,spc->sgc",
            exponential * exponents.square().unsqueeze(1),
            coefficients,
        )
        polynomial, polynomial_grad, polynomial_hess = (
            _group_monomials_with_derivatives(
                shells[0].cartesian_powers,
                displacement,
                want_hessian=want_hessian,
            )
        )
        transform = shells[0].cart_to_spherical
        group_values = []
        group_gradients = []
        group_hessians = []
        displacement_axes = displacement.permute(0, 2, 1)
        for contraction in range(coefficients.shape[-1]):
            r = radial[..., contraction]
            rp = radial_p[..., contraction]
            cartesian_value = r.unsqueeze(-1) * polynomial
            cartesian_gradient = (
                2.0
                * rp.unsqueeze(1).unsqueeze(-1)
                * displacement_axes.unsqueeze(-1)
                * polynomial.unsqueeze(1)
                + r.unsqueeze(1).unsqueeze(-1)
                * polynomial_grad
            )
            group_values.append(cartesian_value @ transform)
            group_gradients.append(
                torch.einsum(
                    "bxgk,kq->bxgq",
                    cartesian_gradient,
                    transform,
                )
            )
            if not want_hessian:
                continue
            cartesian_hessian = (
                4.0
                * radial_pp[..., contraction].reshape(
                    len(shells), 1, 1, ng, 1
                )
                * displacement_axes.unsqueeze(2).unsqueeze(-1)
                * displacement_axes.unsqueeze(1).unsqueeze(-1)
                * polynomial.unsqueeze(1).unsqueeze(1)
                + 2.0
                * rp.reshape(len(shells), 1, 1, ng, 1)
                * eye.reshape(1, 3, 3, 1, 1)
                * polynomial.unsqueeze(1).unsqueeze(1)
                + 2.0
                * rp.reshape(len(shells), 1, 1, ng, 1)
                * (
                    displacement_axes.unsqueeze(2).unsqueeze(-1)
                    * polynomial_grad.unsqueeze(1)
                    + displacement_axes.unsqueeze(1).unsqueeze(-1)
                    * polynomial_grad.unsqueeze(2)
                )
                + r.reshape(len(shells), 1, 1, ng, 1)
                * polynomial_hess
            )
            group_hessians.append(
                torch.einsum(
                    "bxygk,kq->bxygq",
                    cartesian_hessian,
                    transform,
                )
            )
        values = torch.stack(group_values, dim=2)
        gradients = torch.stack(group_gradients, dim=3)
        hessians = (
            torch.stack(group_hessians, dim=4)
            if want_hessian
            else None
        )
        for group_index, shell_index in enumerate(indices):
            # Preserve shell-major, contraction-major PySCF AO order.
            shell_values[shell_index] = values[
                group_index
            ].reshape(ng, -1)
            shell_gradients[shell_index] = gradients[
                group_index
            ].reshape(3, ng, -1)
            if want_hessian:
                shell_hessians[shell_index] = hessians[
                    group_index
                ].reshape(3, 3, ng, -1)
    ao = torch.cat(
        [shell_values[index] for index in range(len(basis.shells))],
        dim=1,
    )
    ao_gradient = torch.cat(
        [
            shell_gradients[index]
            for index in range(len(basis.shells))
        ],
        dim=2,
    )
    if not want_hessian:
        return ao, ao_gradient
    return (
        ao,
        ao_gradient,
        torch.cat(
            [
                shell_hessians[index]
                for index in range(len(basis.shells))
            ],
            dim=3,
        ),
    )


def _group_monomials_with_derivatives_batch(
    powers: tuple[tuple[int, int, int], ...],
    displacement: torch.Tensor,
):
    """Value/gradient monomials for ``[batch,shell,grid,xyz]`` inputs."""

    coordinates = displacement.unbind(-1)
    values = []
    gradient_columns = []
    shape = displacement.shape[:-1]
    for power in powers:
        value = displacement.new_ones(shape)
        for axis, exponent in enumerate(power):
            if exponent:
                value = value * coordinates[axis].pow(exponent)
        values.append(value)
        gradients = []
        for first in range(3):
            prefactor = power[first]
            derivative = displacement.new_zeros(shape)
            if prefactor:
                derivative = displacement.new_full(shape, float(prefactor))
                for axis, exponent in enumerate(power):
                    reduced = exponent - int(axis == first)
                    if reduced:
                        derivative = (
                            derivative * coordinates[axis].pow(reduced)
                        )
            gradients.append(derivative)
        gradient_columns.append(torch.stack(gradients, dim=2))
    return (
        torch.stack(values, dim=-1),
        torch.stack(gradient_columns, dim=-1),
    )


def _eval_ao_grouped_batch(
    basis: BasisData,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
):
    """Launch-efficient AO values/gradients for homogeneous geometries."""

    if (
        atom_coords.ndim != 3
        or grid_coords.ndim != 3
        or atom_coords.shape[0] != grid_coords.shape[0]
        or atom_coords.shape[-1] != 3
        or grid_coords.shape[-1] != 3
    ):
        raise ValueError(
            "batched AO inputs need [batch,atoms,3] and [batch,grid,3]"
        )
    batch, ng, _ = grid_coords.shape
    shell_values: dict[int, torch.Tensor] = {}
    shell_gradients: dict[int, torch.Tensor] = {}
    for group in _shell_shape_groups(basis):
        indices = [index for index, _shell in group]
        shells = [shell for _index, shell in group]
        atom_indices = torch.as_tensor(
            [shell.ia for shell in shells],
            dtype=torch.long,
            device=atom_coords.device,
        )
        displacement = (
            grid_coords[:, None]
            - atom_coords[:, atom_indices, None]
        )
        radius2 = displacement.square().sum(-1)
        exponents = torch.stack([shell.exps for shell in shells])
        coefficients = torch.stack([shell.coeffs for shell in shells])
        exponential = torch.exp(
            -radius2.unsqueeze(-1)
            * exponents[None, :, None, :]
        )
        radial = torch.einsum(
            "bsgp,spc->bsgc", exponential, coefficients
        )
        radial_p = torch.einsum(
            "bsgp,spc->bsgc",
            exponential * (-exponents)[None, :, None, :],
            coefficients,
        )
        polynomial, polynomial_grad = (
            _group_monomials_with_derivatives_batch(
                shells[0].cartesian_powers,
                displacement,
            )
        )
        transform = shells[0].cart_to_spherical
        group_values = []
        group_gradients = []
        displacement_axes = displacement.permute(0, 1, 3, 2)
        for contraction in range(coefficients.shape[-1]):
            r = radial[..., contraction]
            rp = radial_p[..., contraction]
            cartesian_value = r.unsqueeze(-1) * polynomial
            cartesian_gradient = (
                2.0
                * rp.unsqueeze(2).unsqueeze(-1)
                * displacement_axes.unsqueeze(-1)
                * polynomial.unsqueeze(2)
                + r.unsqueeze(2).unsqueeze(-1) * polynomial_grad
            )
            group_values.append(cartesian_value @ transform)
            group_gradients.append(
                torch.einsum(
                    "bsxgk,kq->bsxgq",
                    cartesian_gradient,
                    transform,
                )
            )
        values = torch.stack(group_values, dim=3)
        gradients = torch.stack(group_gradients, dim=4)
        for group_index, shell_index in enumerate(indices):
            shell_values[shell_index] = values[
                :, group_index
            ].reshape(batch, ng, -1)
            shell_gradients[shell_index] = gradients[
                :, group_index
            ].reshape(batch, 3, ng, -1)
    return (
        torch.cat(
            [shell_values[index] for index in range(len(basis.shells))],
            dim=2,
        ),
        torch.cat(
            [shell_gradients[index] for index in range(len(basis.shells))],
            dim=3,
        ),
    )


def _eval_ao_grouped_directional(
    basis: BasisData,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    parent: torch.Tensor,
    directions: torch.Tensor,
):
    """Grouped AO evaluation with direct shell-local Hessian-vector products."""
    ng = grid_coords.shape[0]
    ndirection = directions.shape[0]
    shell_values: dict[int, torch.Tensor] = {}
    shell_gradients: dict[int, torch.Tensor] = {}
    shell_directional: dict[int, torch.Tensor] = {}
    shell_grad_directional: dict[int, torch.Tensor] = {}
    grid_velocity = directions[:, parent, :]
    for group in _shell_shape_groups(basis):
        indices = [index for index, _shell in group]
        shells = [shell for _index, shell in group]
        atom_indices = torch.as_tensor(
            [shell.ia for shell in shells],
            dtype=torch.long,
            device=atom_coords.device,
        )
        displacement = (
            grid_coords.unsqueeze(0)
            - atom_coords[atom_indices].unsqueeze(1)
        )
        velocity = (
            grid_velocity.unsqueeze(1)
            - directions[:, atom_indices, :].unsqueeze(2)
        )
        radius2 = displacement.square().sum(-1)
        radial_direction = 2.0 * torch.einsum(
            "sgx,ksgx->ksg", displacement, velocity
        )
        exponents = torch.stack(
            [shell.exps for shell in shells]
        )
        coefficients = torch.stack(
            [shell.coeffs for shell in shells]
        )
        exponential = torch.exp(
            -radius2.unsqueeze(-1) * exponents.unsqueeze(1)
        )
        radial = torch.einsum(
            "sgp,spc->sgc", exponential, coefficients
        )
        radial_p = torch.einsum(
            "sgp,spc->sgc",
            exponential * (-exponents).unsqueeze(1),
            coefficients,
        )
        radial_pp = torch.einsum(
            "sgp,spc->sgc",
            exponential * exponents.square().unsqueeze(1),
            coefficients,
        )
        (
            polynomial,
            polynomial_grad,
            polynomial_directional,
            polynomial_grad_directional,
        ) = _group_monomials_directional(
            shells[0].cartesian_powers,
            displacement,
            velocity,
        )
        transform = shells[0].cart_to_spherical
        group_values = []
        group_gradients = []
        group_directional = []
        group_grad_directional = []
        displacement_axes = displacement.permute(0, 2, 1)
        velocity_axes = velocity.permute(0, 1, 3, 2)
        for contraction in range(coefficients.shape[-1]):
            r = radial[..., contraction]
            rp = radial_p[..., contraction]
            rpp = radial_pp[..., contraction]
            dr = rp.unsqueeze(0) * radial_direction
            drp = rpp.unsqueeze(0) * radial_direction
            cartesian_value = r.unsqueeze(-1) * polynomial
            cartesian_gradient = (
                2.0
                * rp.unsqueeze(1).unsqueeze(-1)
                * displacement_axes.unsqueeze(-1)
                * polynomial.unsqueeze(1)
                + r.unsqueeze(1).unsqueeze(-1)
                * polynomial_grad
            )
            cartesian_directional = (
                dr.unsqueeze(-1) * polynomial.unsqueeze(0)
                + r.unsqueeze(0).unsqueeze(-1)
                * polynomial_directional
            )
            cartesian_grad_directional = 2.0 * (
                drp.unsqueeze(2).unsqueeze(-1)
                * displacement_axes.unsqueeze(0).unsqueeze(-1)
                * polynomial.unsqueeze(0).unsqueeze(2)
                + rp.unsqueeze(0).unsqueeze(2).unsqueeze(-1)
                * velocity_axes.unsqueeze(-1)
                * polynomial.unsqueeze(0).unsqueeze(2)
                + rp.unsqueeze(0).unsqueeze(2).unsqueeze(-1)
                * displacement_axes.unsqueeze(0).unsqueeze(-1)
                * polynomial_directional.unsqueeze(2)
            )
            cartesian_grad_directional = (
                cartesian_grad_directional
                + dr.unsqueeze(2).unsqueeze(-1)
                * polynomial_grad.unsqueeze(0)
                + r.unsqueeze(0).unsqueeze(2).unsqueeze(-1)
                * polynomial_grad_directional
            )
            group_values.append(cartesian_value @ transform)
            group_gradients.append(
                torch.einsum(
                    "sxgq,qo->sxgo",
                    cartesian_gradient,
                    transform,
                )
            )
            group_directional.append(
                torch.einsum(
                    "ksgq,qo->ksgo",
                    cartesian_directional,
                    transform,
                )
            )
            group_grad_directional.append(
                torch.einsum(
                    "ksxgq,qo->ksxgo",
                    cartesian_grad_directional,
                    transform,
                )
            )
        values = torch.stack(group_values, dim=2)
        gradients = torch.stack(group_gradients, dim=3)
        directional_values = torch.stack(
            group_directional, dim=3
        )
        directional_gradients = torch.stack(
            group_grad_directional, dim=4
        )
        for group_index, shell_index in enumerate(indices):
            shell_values[shell_index] = values[
                group_index
            ].reshape(ng, -1)
            shell_gradients[shell_index] = gradients[
                group_index
            ].reshape(3, ng, -1)
            shell_directional[shell_index] = directional_values[
                :, group_index
            ].reshape(ndirection, ng, -1)
            shell_grad_directional[shell_index] = (
                directional_gradients[:, group_index].reshape(
                    ndirection, 3, ng, -1
                )
            )
    return (
        torch.cat(
            [
                shell_values[index]
                for index in range(len(basis.shells))
            ],
            dim=1,
        ),
        torch.cat(
            [
                shell_gradients[index]
                for index in range(len(basis.shells))
            ],
            dim=2,
        ),
        torch.cat(
            [
                shell_directional[index]
                for index in range(len(basis.shells))
            ],
            dim=2,
        ),
        torch.cat(
            [
                shell_grad_directional[index]
                for index in range(len(basis.shells))
            ],
            dim=3,
        ),
    )


def _eval_ao(basis, atom_coords, grid_coords, *, want_hessian):
    if basis.shells:
        work_dtype = basis.shells[0].exps.dtype
        atom_coords = atom_coords.to(work_dtype)
        grid_coords = grid_coords.to(work_dtype)
    if (
        basis.shells
        and getattr(basis, "screening_tolerance", None) is None
    ):
        return _eval_ao_grouped(
            basis,
            atom_coords,
            grid_coords,
            want_hessian=want_hessian,
        )
    ng = grid_coords.shape[0]
    values: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    hessians: list[torch.Tensor] = []
    eye = torch.eye(
        3, dtype=grid_coords.dtype, device=grid_coords.device
    )
    for shell in basis.shells:
        displacement = grid_coords - atom_coords[shell.ia]
        radius2 = displacement.square().sum(-1)
        tolerance = getattr(
            basis, "screening_tolerance", None
        )
        if tolerance is not None:
            # The smooth mask below is identically zero once every primitive
            # lies outside its cutoff. Detect that block-shell case before
            # exponentials, monomials, and Hessians are constructed. This is
            # an exact shortcut for the selected smooth screened kernel.
            maximum_log_value = (
                -shell.exps.min() * radius2.min()
            )
            if bool(
                (
                    maximum_log_value
                    <= float(np.log(tolerance))
                ).detach()
            ):
                nspherical = 2 * shell.angular + 1
                for _ in range(shell.coeffs.shape[1]):
                    values.append(
                        displacement.new_zeros(ng, nspherical)
                    )
                    gradients.append(
                        displacement.new_zeros(
                            3, ng, nspherical
                        )
                    )
                    if want_hessian:
                        hessians.append(
                            displacement.new_zeros(
                                3, 3, ng, nspherical
                            )
                        )
                continue
        log_value = (
            -shell.exps.unsqueeze(0) * radius2.unsqueeze(1)
        )
        exponential = torch.exp(log_value)
        if tolerance is None:
            screened = exponential
            screened_p = (
                exponential * (-shell.exps).unsqueeze(0)
            )
            screened_pp = (
                exponential * shell.exps.square().unsqueeze(0)
            )
        else:
            threshold = float(np.log(tolerance))
            width = float(
                getattr(basis, "screening_width", 2.0)
            )
            coordinate = (log_value - threshold) / width
            interior = coordinate.clamp(0.0, 1.0)
            mask = (
                6.0 * interior.pow(5)
                - 15.0 * interior.pow(4)
                + 10.0 * interior.pow(3)
            )
            mask_p = (
                30.0 * interior.pow(4)
                - 60.0 * interior.pow(3)
                + 30.0 * interior.pow(2)
            ) / width
            mask_pp = (
                120.0 * interior.pow(3)
                - 180.0 * interior.pow(2)
                + 60.0 * interior
            ) / (width * width)
            screened = exponential * mask
            screened_p = (
                exponential
                * (-shell.exps).unsqueeze(0)
                * (mask + mask_p)
            )
            screened_pp = (
                exponential
                * shell.exps.square().unsqueeze(0)
                * (mask + 2.0 * mask_p + mask_pp)
            )
        radial = screened @ shell.coeffs
        radial_p = screened_p @ shell.coeffs
        radial_pp = screened_pp @ shell.coeffs
        polynomial, polynomial_grad, polynomial_hess = (
            _monomials_with_derivatives(
                shell, displacement, want_hessian
            )
        )
        transform = shell.cart_to_spherical
        for contraction in range(shell.coeffs.shape[1]):
            r = radial[:, contraction]
            rp = radial_p[:, contraction]
            cart_value = r.unsqueeze(1) * polynomial
            cart_gradient = (
                2.0
                * rp.reshape(1, -1, 1)
                * displacement.T.unsqueeze(-1)
                * polynomial.unsqueeze(0)
                + r.reshape(1, -1, 1) * polynomial_grad
            )
            values.append(cart_value @ transform)
            gradients.append(
                torch.einsum(
                    "xgk,ks->xgs", cart_gradient, transform
                )
            )
            if not want_hessian:
                continue
            cart_hessian = (
                4.0
                * radial_pp[:, contraction].reshape(1, 1, -1, 1)
                * displacement.T.unsqueeze(1).unsqueeze(-1)
                * displacement.T.unsqueeze(0).unsqueeze(-1)
                * polynomial.unsqueeze(0).unsqueeze(0)
                + 2.0
                * rp.reshape(1, 1, -1, 1)
                * eye.unsqueeze(-1).unsqueeze(-1)
                * polynomial.unsqueeze(0).unsqueeze(0)
                + 2.0
                * rp.reshape(1, 1, -1, 1)
                * (
                    displacement.T.unsqueeze(1).unsqueeze(-1)
                    * polynomial_grad.unsqueeze(0)
                    + displacement.T.unsqueeze(0).unsqueeze(-1)
                    * polynomial_grad.unsqueeze(1)
                )
                + r.reshape(1, 1, -1, 1) * polynomial_hess
            )
            hessians.append(
                torch.einsum(
                    "xygk,ks->xygs", cart_hessian, transform
                )
            )
    ao = torch.cat(values, dim=1)
    ao_grad = torch.cat(gradients, dim=2)
    if not want_hessian:
        return ao, ao_grad
    return ao, ao_grad, torch.cat(hessians, dim=3)


def eval_ao_and_grad(basis: BasisData, atom_coords, grid_coords):
    """Evaluate spherical AO values and spatial gradients."""
    return _eval_ao(
        basis, atom_coords, grid_coords, want_hessian=False
    )


def eval_ao_and_grad_batch(
    basis: BasisData,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
):
    """Evaluate homogeneous molecular batches without a geometry loop."""

    if basis.shells:
        work_dtype = basis.shells[0].exps.dtype
        atom_coords = atom_coords.to(work_dtype)
        grid_coords = grid_coords.to(work_dtype)
    if getattr(basis, "screening_tolerance", None) is not None:
        # Smooth screening contains data-dependent shell exits. Preserve its
        # exact behavior until a grouped screened kernel is available.
        rows = [
            eval_ao_and_grad(basis, atoms, points)
            for atoms, points in zip(
                atom_coords.unbind(), grid_coords.unbind(), strict=True
            )
        ]
        return (
            torch.stack([row[0] for row in rows]),
            torch.stack([row[1] for row in rows]),
        )
    return _eval_ao_grouped_batch(basis, atom_coords, grid_coords)


class _AOAndGradientFusedVJP(torch.autograd.Function):
    """Inference VJP for AO values and gradients without a retained AO graph.

    The forward computes and stores the exact spatial first and second
    derivatives.  The reverse contracts their cotangents directly into grid
    and AO-centre forces.  Production stationary-force inference needs only
    this first VJP; retaining the complete primitive/radial construction graph
    is substantially more expensive and creates many small CUDA kernels.
    """

    @staticmethod
    def forward(
        ctx,
        atom_coords: torch.Tensor,
        grid_coords: torch.Tensor,
        basis: BasisData,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.basis = basis
        rows = [
            eval_ao_grad_hessian(basis, atoms, points)
            for atoms, points in zip(
                atom_coords.unbind(),
                grid_coords.unbind(),
                strict=True,
            )
        ]
        ao = torch.stack([row[0] for row in rows])
        gradient = torch.stack([row[1] for row in rows])
        hessian = torch.stack([row[2] for row in rows])
        ctx.save_for_backward(gradient, hessian)
        return ao, gradient

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx,
        ao_bar: torch.Tensor,
        gradient_bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        gradient, hessian = ctx.saved_tensors
        # local[b,y,g,m] is dL / d(r_g,y - R_AO(m),y).
        local = (
            ao_bar.unsqueeze(1) * gradient
            + torch.einsum(
                "bxgm,bxygm->bygm",
                gradient_bar,
                hessian,
            )
        )
        grid_bar = local.sum(dim=-1).transpose(1, 2)
        atom_bar = gradient.new_zeros(
            gradient.shape[0],
            int(ctx.basis.ao_atom.max()) + 1,
            3,
        )
        atom_bar.index_add_(
            1,
            ctx.basis.ao_atom.to(device=gradient.device),
            -local.sum(dim=2).transpose(1, 2),
        )
        return atom_bar, grid_bar, None


def eval_ao_and_grad_batch_fused_vjp(
    basis: BasisData,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AO values/gradients with an exact inference-only fused nuclear VJP."""

    if atom_coords.ndim != 3 or grid_coords.ndim != 3:
        raise ValueError(
            "fused AO VJP expects batched atom and grid coordinates"
        )
    return _AOAndGradientFusedVJP.apply(
        atom_coords,
        grid_coords,
        basis,
    )


def eval_ao_grad_hessian(basis: BasisData, atom_coords, grid_coords):
    """Evaluate AO values, spatial gradients, and spatial Hessians.

    Returns ``ao (g,m)``, ``grad (x,g,m)``, and ``hess (x,y,g,m)``. The Hessian
    supplies the explicit derivative of the GGA density gradient under AO-center
    and atom-centered-grid motion. The generic Cartesian-polynomial formulas
    cover real-spherical s/p/d/f shells (and higher PySCF-supported angular
    momenta) and match derivatives of :func:`eval_ao_and_grad`.
    """
    return _eval_ao(
        basis, atom_coords, grid_coords, want_hessian=True
    )


def eval_ao_directional_derivatives(
    basis: BasisData,
    atom_coords,
    grid_coords,
    parent,
    directions,
):
    """AO values/gradients and native co-moving directional responses.

    ``directions`` is ``(ndirection, natom, 3)`` (or ``(natom, 3)``).
    Grid points move with ``parent`` while each AO moves with its center.
    Returns ``ao``, ``ao_grad``, ``directional_ao`` and
    ``directional_ao_grad`` with the latter two shaped ``(k,g,m)`` and
    ``(k,3,g,m)``. The public interface never constructs a
    ``(natom,3,...)`` nuclear-response tensor.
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
    directions = directions.to(
        dtype=atom_coords.dtype, device=atom_coords.device
    )

    if basis.shells:
        work_dtype = basis.shells[0].exps.dtype
        atom_coords = atom_coords.to(work_dtype)
        grid_coords = grid_coords.to(work_dtype)
        directions = directions.to(work_dtype)
    if (
        basis.shells
        and getattr(basis, "screening_tolerance", None) is None
    ):
        return _eval_ao_grouped_directional(
            basis,
            atom_coords,
            grid_coords,
            parent,
            directions,
        )

    # Screened reference fallback: contract the existing smooth-shell Hessian.
    ao, ao_grad, ao_hess = eval_ao_grad_hessian(
        basis, atom_coords, grid_coords
    )
    grid_velocity = directions[:, parent, :]
    center_velocity = directions[:, basis.ao_atom, :]
    relative_velocity = (
        grid_velocity.unsqueeze(2) - center_velocity.unsqueeze(1)
    ).to(ao.dtype)
    directional_ao = torch.einsum(
        "kgmx,xgm->kgm", relative_velocity, ao_grad
    )
    directional_ao_grad = torch.einsum(
        "kgmy,xygm->kxgm", relative_velocity, ao_hess
    )
    return ao, ao_grad, directional_ao, directional_ao_grad
