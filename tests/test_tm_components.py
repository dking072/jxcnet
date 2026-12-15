"""Transition-metal model plumbing: functional selection, grid-rule elements, d-shell J0 sources."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch


def test_functional_spec_selects_integrand_and_exchange(monkeypatch):
    from model import functional_spec
    from model.xc.b3lyp5_torch import B3LYP5LocalFunctional, B3LYP5SpinLocalFunctional
    from model.xc.wb97xd_torch import WB97XDLocalFunctional, WB97XDSpinLocalFunctional
    monkeypatch.delenv("MLES_FUNCTIONAL", raising=False)
    assert isinstance(functional_spec.semilocal_functional(), WB97XDLocalFunctional)
    assert functional_spec.current().exchange_full == 0.222036
    monkeypatch.setenv("MLES_FUNCTIONAL", "b3lyp5")
    spec = functional_spec.current()
    assert (spec.exchange_full, spec.exchange_long_range, spec.dispersion) == (0.2, 0.0, "d3bj")
    restricted = functional_spec.semilocal_functional(evaluation_dtype=torch.float64)
    assert isinstance(restricted, B3LYP5LocalFunctional) and functional_spec.is_semilocal_functional(restricted)
    assert isinstance(functional_spec.spin_functional_for(restricted), B3LYP5SpinLocalFunctional)
    assert isinstance(functional_spec.spin_functional_for(WB97XDLocalFunctional()), WB97XDSpinLocalFunctional)
    assert not functional_spec.is_semilocal_functional(B3LYP5SpinLocalFunctional())
    monkeypatch.setenv("MLES_FUNCTIONAL", "b3lyp")
    with pytest.raises(ValueError, match="MLES_FUNCTIONAL"):
        functional_spec.current()


def test_thc_kernel_coefficients_follow_the_spec(monkeypatch):
    from scripts.qm9_cs_thc_kernel import _analytic_blocks
    torch.manual_seed(0)
    coords = torch.randn(2, 5, 3, dtype=torch.float64) * 2
    weights = torch.rand(2, 5, dtype=torch.float64) + 0.1
    pairs = torch.tensor([[0, 0, 1], [0, 1, 1]])
    monkeypatch.setenv("MLES_FUNCTIONAL", "b3lyp5")
    b3 = _analytic_blocks(coords, weights, pairs, 1.0)
    monkeypatch.setenv("MLES_FUNCTIONAL", "wb97xd")
    wb = _analytic_blocks(coords, weights, pairs, 1.0)
    from model.hybrid.analytic_grid_exchange import finite_cell_coulomb
    width = weights.pow(1 / 3)
    disp = coords[pairs[0]][:, :, None] - coords[pairs[1]][:, None]
    full = finite_cell_coulomb(disp, width[pairs[0]], width[pairs[1]])
    torch.testing.assert_close(b3, 0.2 * full)
    assert not torch.allclose(wb, 0.2 * full)


def test_grid_rule_extra_elements_keep_old_hashes():
    from model.pbe_operator.classical_grid_rules import CanonicalGridRule, ElementGridRule
    h, x = ElementGridRule(5, 146), ElementGridRule(12, 146)
    plain = CanonicalGridRule("r", h, x, x, nitrogen=x, fluorine=x)
    explicit_none = CanonicalGridRule("r", h, x, x, nitrogen=x, fluorine=x, extra_elements=None)
    assert plain.rule_hash() == explicit_none.rule_hash()
    tm = CanonicalGridRule("r", h, x, x, nitrogen=x, fluorine=x, extra_elements=(("Fe", ElementGridRule(24, 146)),))
    assert tm.atom_grid()["Fe"] == (24, 146) and tm.rule_hash() != plain.rule_hash()
    with pytest.raises(ValueError, match="twice"):
        CanonicalGridRule("r", h, x, x, nitrogen=x, fluorine=x,
                          extra_elements=(("C", ElementGridRule(24, 146)),)).atom_grid()


def test_d_shell_gaussian_source_charges_and_potential():
    pytest.importorskip("pyscf")
    from scripts.atomic_gaussian_hartree_reference import SphericalGaussianSource
    source = SphericalGaussianSource(np.array([0.7, 3.1]), np.array([4, 4]), np.array([0.3, -0.05]))
    exponents, charges = source.gaussian_charges()
    # the five-point stencil charges cancel (|q| ~ 1e4-1e5 x the net charge): exact up to FP64 roundoff
    assert abs(charges.sum() - source.charge) < 1e-10 * abs(source.charge)
    # potential of the signed Gaussian charges vs direct radial quadrature of the r^4 density
    from scipy.integrate import quad
    from scipy.special import erf
    for radius in (0.4, 1.3, 4.0):
        approx = float(np.sum(charges * erf(np.sqrt(exponents) * radius) / radius))
        inner = quad(lambda r: 4 * math.pi * r * r * source.density(r), 0, radius, epsabs=1e-14)[0] / radius
        outer = quad(lambda r: 4 * math.pi * r * source.density(r), radius, np.inf, epsabs=1e-14)[0]
        assert abs(approx - (inner + outer)) < 1e-7 * abs(inner + outer)   # O(h^4) exponent stencil, h = 0.005 a
