from __future__ import annotations

import numpy as np
import pytest
import torch

from model.nao.basis_manifest import basis_manifest
from model.nao.compile_gaussian_basis import compile_gaussian_basis
from model.nao.eval_reference import eval_nao_and_grad, eval_nao_grad_hessian
from model.nao.radial_spline import (
    evaluate_quintic,
    quintic_coefficients,
)


def test_quintic_hermite_reproduces_endpoint_2jet():
    dtype = torch.float64
    h = 0.13
    data = [torch.randn(4, dtype=dtype) for _ in range(6)]
    coefficients = quintic_coefficients(*data, h)
    for t, expected in ((0.0, data[:3]), (1.0, data[3:])):
        value, first, second = evaluate_quintic(
            coefficients, torch.tensor(t, dtype=dtype), h
        )
        for actual, target in zip((value, first, second), expected, strict=True):
            # Endpoint recovery involves cancellation among quintic
            # coefficients; this is the FP64 arithmetic floor rather than an
            # interpolation error.
            torch.testing.assert_close(actual, target, atol=5.0e-12, rtol=2.0e-10)


@pytest.fixture(scope="module")
def water_basis():
    pytest.importorskip("pyscf")
    from pyscf import gto
    from model.grids.ao import extract_basis

    molecule = gto.M(
        atom="O 0 0 0; H 0 0 1.4; H 0 1.2 -0.3",
        basis="def2-svp",
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    basis = extract_basis(molecule, dtype=torch.float64)
    compiled = compile_gaussian_basis(
        basis,
        spacing=0.001,
        maximum_radius=18.0,
        manifest=basis_manifest(molecule),
    )
    return molecule, basis, compiled


def test_nao_manifest_is_reproducible(water_basis):
    molecule, _basis, compiled = water_basis
    assert compiled.manifest == basis_manifest(molecule)
    assert compiled.manifest.nao == molecule.nao_nr()
    assert compiled.manifest.spherical


def test_compiled_nao_matches_gaussian_values_gradients_hessians(water_basis):
    molecule, basis, compiled = water_basis
    from model.grids.ao import eval_ao_grad_hessian

    generator = torch.Generator().manual_seed(20260729)
    points = torch.randn(96, 3, generator=generator, dtype=torch.float64) * 2.5
    atoms = torch.as_tensor(molecule.atom_coords(), dtype=torch.float64)
    gaussian = eval_ao_grad_hessian(basis, atoms, points)
    numerical = eval_nao_grad_hessian(compiled, atoms, points)
    tolerances = ((2.0e-12, 2.0e-11), (2.0e-11, 2.0e-10), (2.0e-9, 2.0e-9))
    for reference, actual, (atol, rtol) in zip(
        gaussian, numerical, tolerances, strict=True
    ):
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)


def test_compiled_nao_matches_libcint_order_and_sign(water_basis):
    molecule, _basis, compiled = water_basis
    generator = torch.Generator().manual_seed(17)
    points = torch.randn(64, 3, generator=generator, dtype=torch.float64)
    atoms = torch.as_tensor(molecule.atom_coords(), dtype=torch.float64)
    numerical, _gradient = eval_nao_and_grad(compiled, atoms, points)
    libcint = molecule.eval_gto("GTOval_sph", points.detach().numpy())
    np.testing.assert_allclose(
        numerical.detach().numpy(), libcint, atol=2.0e-12, rtol=2.0e-11
    )


def test_nao_returned_gradient_matches_coordinate_autograd(water_basis):
    molecule, _basis, compiled = water_basis
    atoms = torch.as_tensor(molecule.atom_coords(), dtype=torch.float64)
    points = torch.tensor(
        [[0.317, -0.281, 0.419], [1.123, 0.731, -0.191]],
        dtype=torch.float64,
        requires_grad=True,
    )
    values, gradient = eval_nao_and_grad(compiled, atoms, points)
    cotangent = torch.randn_like(values)
    derivative = torch.autograd.grad((values * cotangent).sum(), points)[0]
    expected = torch.einsum("gm,xgm->gx", cotangent, gradient)
    torch.testing.assert_close(derivative, expected, atol=5.0e-10, rtol=5.0e-10)
