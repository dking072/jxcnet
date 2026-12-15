"""Restricted and collinear-spin PBE exchange-correlation in pure Torch.

Implements the PBE energy density per unit volume e(rho, sigma) as a smooth torch
expression (sigma = |grad rho|^2). Everything the decoder needs is E_xc =
integral e dr; the Kohn-Sham XC potential enters the Fock matrix as d E_xc/d P by
autograd, so no hand-coded GGA potential projection is
required. For validation (Gate A) all derivatives -- vrho, vsigma, and the second
derivatives v2rho2, v2rhosigma, v2sigma2 -- are obtained by autograd and compared
to LibXC.

References: Perdew-Burke-Ernzerhof, PRL 77, 3865 (1996). Correlation uses the
PW92 uniform-gas piece (Perdew-Wang, PRB 45, 13244 (1992)).
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "pbe_energy_density",
    "revpbe_energy_density",
    "revpbe_energy_density_and_first_derivatives",
    "pbe_energy_density_and_first_derivatives",
    "pbe_spin_energy_density",
    "pbe_exc",
    "pbe_spin_exc",
    "pbe_derivatives",
    "revpbe_derivatives",
    "pbe_spin_derivatives",
    "pbe_functional",
    "RHO_FLOOR",
]

RHO_FLOOR = 1e-12
POLARIZATION_FLOOR = 1e-12

# Exchange
_CX = 0.75 * (3.0 / math.pi) ** (1.0 / 3.0)  # e_x^LDA(vol) = -CX rho^{4/3}
_KAPPA = 0.804
_REVPBE_KAPPA = 1.245
_MU = 0.2195149727645171  # = beta_x * pi^2 / 3, beta_x = 0.066725 (PBE)

# Correlation (PBE gradient piece)
_GAMMA = 0.0310906908696548950  # (1 - ln 2) / pi^2
_BETA = 0.06672455060314922

# PW92 uniform-gas correlation (unpolarized branch). PBE uses the *modified* PW92
# (LibXC LDA_C_PW_MOD): A = 0.0310907, not the original 0.031091.
_PW = dict(A=0.0310907, alpha1=0.21370, beta1=7.5957, beta2=3.5876, beta3=1.6382, beta4=0.49294)
_PW_POLARIZED = dict(
    A=0.01554535,
    alpha1=0.20548,
    beta1=14.1189,
    beta2=6.1977,
    beta3=3.3662,
    beta4=0.62517,
)
_PW_SPIN_STIFFNESS = dict(
    A=0.0168869,
    alpha1=0.11125,
    beta1=10.357,
    beta2=3.6231,
    beta3=0.88026,
    beta4=0.49671,
)


def _pw92_g(rs, parameters):
    """PW92 logarithmic interpolation function for one parameter branch."""
    p = parameters
    sqrt_rs = rs.sqrt()
    Q0 = -2.0 * p["A"] * (1.0 + p["alpha1"] * rs)
    Q1 = 2.0 * p["A"] * (
        p["beta1"] * sqrt_rs + p["beta2"] * rs + p["beta3"] * rs * sqrt_rs + p["beta4"] * rs * rs
    )
    return Q0 * torch.log(1.0 + 1.0 / Q1)


def _pw92_eps_c(rho):
    """PW92 uniform-gas correlation energy per particle (unpolarized)."""
    rs = (3.0 / (4.0 * math.pi * rho)) ** (1.0 / 3.0)
    return _pw92_g(rs, _PW)


def _pbe_exchange_density(rho, sigma, *, kappa: float = _KAPPA):
    """Unpolarized PBE exchange energy per volume."""
    n = rho.clamp_min(RHO_FLOOR)
    sig = sigma.clamp_min(0.0)
    kF = (3.0 * math.pi**2 * n) ** (1.0 / 3.0)
    s2 = sig / (4.0 * kF.square() * n.square())
    Fx = 1.0 + kappa - kappa / (
        1.0 + _MU * s2 / kappa
    )
    return -_CX * n ** (4.0 / 3.0) * Fx


def pbe_energy_density(rho, sigma):
    """PBE exchange-correlation energy density per unit volume, e(rho, sigma).

    E_xc = integral e(rho, sigma) dr. Smooth everywhere; a density floor guards
    divisions in the vanishing-density limit (contributions there are negligible
    and carry zero gradient, which is the desired vacuum behaviour).
    """
    n = rho.clamp_min(RHO_FLOOR)
    # --- Exchange ---
    ex = _pbe_exchange_density(n, sigma)

    # --- Correlation ---
    sig = sigma.clamp_min(0.0)
    kF = (3.0 * math.pi**2 * n) ** (1.0 / 3.0)
    eps_c = _pw92_eps_c(n)  # per particle
    ks = torch.sqrt(4.0 * kF / math.pi)
    # Form the squared reduced gradient directly.  Computing ``sqrt(sig)``
    # first is algebraically equivalent away from zero, but its autograd
    # derivative is singular at exactly zero.  Exact shell screening can
    # legitimately produce vacuum grid blocks with sig == 0, where the PBE
    # derivative has the finite limiting value represented by this expression.
    t2 = sig / (4.0 * ks.square() * n.square())
    # A = (beta/gamma) / (exp(-eps_c/gamma) - 1)
    expo = torch.exp(-eps_c / _GAMMA) - 1.0
    Abig = (_BETA / _GAMMA) / expo
    num = 1.0 + Abig * t2
    den = 1.0 + Abig * t2 + Abig * Abig * t2 * t2
    H = _GAMMA * torch.log(1.0 + (_BETA / _GAMMA) * t2 * num / den)
    ec = n * (eps_c + H)  # energy per volume

    return ex + ec


def revpbe_energy_density(rho, sigma):
    """Restricted revPBE exchange plus PBE correlation per unit volume.

    This is the explicit dataset functional ``GGA_X_PBE_R,GGA_C_PBE``.
    revPBE changes only the PBE exchange enhancement-factor parameter from
    ``kappa=0.804`` to ``kappa=1.245``; the PBE correlation branch is shared.
    The difference form avoids duplicating the cancellation-sensitive PW92
    correlation algebra and retains ordinary Torch higher derivatives.
    """

    pbe = pbe_energy_density(rho, sigma)
    pbe_exchange = _pbe_exchange_density(rho, sigma, kappa=_KAPPA)
    revpbe_exchange = _pbe_exchange_density(
        rho, sigma, kappa=_REVPBE_KAPPA
    )
    return pbe + revpbe_exchange - pbe_exchange


def _pbe_exchange_density_and_first_derivatives(
    rho,
    sigma,
    *,
    kappa: float,
):
    """Exchange energy and exact point derivatives for one PBE ``kappa``."""

    n = rho.clamp_min(RHO_FLOOR)
    sig = sigma.clamp_min(0.0)
    density_active = (rho >= RHO_FLOOR).to(n.dtype)
    sigma_active = (sigma >= 0.0).to(sig.dtype)
    kf = (3.0 * math.pi**2 * n) ** (1.0 / 3.0)
    reduced = sig / (4.0 * kf.square() * n.square())
    denominator = 1.0 + _MU * reduced / float(kappa)
    enhancement = 1.0 + float(kappa) - float(kappa) / denominator
    enhancement_derivative = _MU / denominator.square()
    n_four_thirds = n ** (4.0 / 3.0)
    energy = -_CX * n_four_thirds * enhancement
    reduced_density_derivative = -(8.0 / 3.0) * reduced / n
    reduced_sigma_derivative = 1.0 / (
        4.0 * kf.square() * n.square()
    )
    density_derivative = density_active * -_CX * (
        (4.0 / 3.0) * n ** (1.0 / 3.0) * enhancement
        + n_four_thirds
        * enhancement_derivative
        * reduced_density_derivative
    )
    sigma_derivative = sigma_active * (
        -_CX
        * n_four_thirds
        * enhancement_derivative
        * reduced_sigma_derivative
    )
    return energy, density_derivative, sigma_derivative


def revpbe_energy_density_and_first_derivatives(rho, sigma):
    """revPBE energy and analytic first derivatives in one point pass.

    This is algebraically identical to :func:`revpbe_energy_density` followed
    by an autograd VJP, but avoids constructing and reversing a nested point
    functional on every SCF Fock build.  The returned expressions retain an
    ordinary Torch graph, so force-loss second derivatives remain available.
    """

    pbe, v_density, v_sigma = pbe_energy_density_and_first_derivatives(
        rho, sigma
    )
    pbe_exchange = _pbe_exchange_density_and_first_derivatives(
        rho, sigma, kappa=_KAPPA
    )
    revpbe_exchange = _pbe_exchange_density_and_first_derivatives(
        rho, sigma, kappa=_REVPBE_KAPPA
    )
    return (
        pbe + revpbe_exchange[0] - pbe_exchange[0],
        v_density + revpbe_exchange[1] - pbe_exchange[1],
        v_sigma + revpbe_exchange[2] - pbe_exchange[2],
    )


def pbe_energy_density_and_first_derivatives(rho, sigma):
    """Restricted PBE energy, ``dE/drho``, and ``dE/dsigma`` analytically.

    The production explicit-force kernel needs pointwise first derivatives
    and then differentiates them once more during force-loss training.
    Building the first derivatives with an inner ``autograd.grad`` creates a
    nested graph for every grid block.  These algebraic expressions retain an
    ordinary Torch graph, so their second derivatives remain available while
    avoiding that nested reverse-mode pass.
    """
    n = rho.clamp_min(RHO_FLOOR)
    sig = sigma.clamp_min(0.0)
    density_active = (rho >= RHO_FLOOR).to(n.dtype)
    sigma_active = (sigma >= 0.0).to(sig.dtype)

    # Exchange.
    kf = (3.0 * math.pi**2 * n) ** (1.0 / 3.0)
    reduced = sig / (4.0 * kf.square() * n.square())
    exchange_denominator = 1.0 + _MU * reduced / _KAPPA
    enhancement = (
        1.0
        + _KAPPA
        - _KAPPA / exchange_denominator
    )
    enhancement_derivative = (
        _MU / exchange_denominator.square()
    )
    n_four_thirds = n ** (4.0 / 3.0)
    exchange = -_CX * n_four_thirds * enhancement
    reduced_density_derivative = (
        -(8.0 / 3.0) * reduced / n
    )
    reduced_sigma_derivative = (
        1.0 / (4.0 * kf.square() * n.square())
    )
    exchange_density_derivative = -_CX * (
        (4.0 / 3.0)
        * n ** (1.0 / 3.0)
        * enhancement
        + n_four_thirds
        * enhancement_derivative
        * reduced_density_derivative
    )
    exchange_sigma_derivative = (
        -_CX
        * n_four_thirds
        * enhancement_derivative
        * reduced_sigma_derivative
    )

    # PW92 correlation and its density derivative.
    rs = (3.0 / (4.0 * math.pi * n)) ** (1.0 / 3.0)
    sqrt_rs = rs.sqrt()
    parameters = _PW
    q0 = -2.0 * parameters["A"] * (
        1.0 + parameters["alpha1"] * rs
    )
    q1 = 2.0 * parameters["A"] * (
        parameters["beta1"] * sqrt_rs
        + parameters["beta2"] * rs
        + parameters["beta3"] * rs * sqrt_rs
        + parameters["beta4"] * rs.square()
    )
    logarithm = torch.log(1.0 + 1.0 / q1)
    epsilon = q0 * logarithm
    q0_derivative = (
        -2.0 * parameters["A"] * parameters["alpha1"]
    )
    q1_derivative = 2.0 * parameters["A"] * (
        0.5 * parameters["beta1"] / sqrt_rs
        + parameters["beta2"]
        + 1.5 * parameters["beta3"] * sqrt_rs
        + 2.0 * parameters["beta4"] * rs
    )
    logarithm_derivative = -1.0 / (q1 * (q1 + 1.0))
    epsilon_rs_derivative = (
        q0_derivative * logarithm
        + q0 * logarithm_derivative * q1_derivative
    )
    epsilon_density_derivative = (
        epsilon_rs_derivative * (-rs / (3.0 * n))
    )

    ks_squared = 4.0 * kf / math.pi
    t_squared = sig / (
        4.0 * ks_squared * n.square()
    )
    t_density_derivative = (
        -(7.0 / 3.0) * t_squared / n
    )
    t_sigma_derivative = (
        1.0 / (4.0 * ks_squared * n.square())
    )
    epsilon_exponential = torch.exp(-epsilon / _GAMMA)
    a_denominator = epsilon_exponential - 1.0
    a_big = (_BETA / _GAMMA) / a_denominator
    a_epsilon_derivative = (
        (_BETA / _GAMMA)
        * epsilon_exponential
        / (_GAMMA * a_denominator.square())
    )
    a_density_derivative = (
        a_epsilon_derivative * epsilon_density_derivative
    )

    at = a_big * t_squared
    numerator = 1.0 + at
    denominator = 1.0 + at + at.square()
    ratio = t_squared * numerator / denominator
    ratio_factor_derivative = (
        -at * (2.0 + at) / denominator.square()
    )
    ratio_t_derivative = (
        numerator / denominator
        + t_squared * ratio_factor_derivative * a_big
    )
    ratio_a_derivative = (
        t_squared.square() * ratio_factor_derivative
    )
    h_denominator = 1.0 + (_BETA / _GAMMA) * ratio
    h = _GAMMA * torch.log(h_denominator)
    h_ratio_derivative = _BETA / h_denominator
    h_t_derivative = (
        h_ratio_derivative * ratio_t_derivative
    )
    h_a_derivative = (
        h_ratio_derivative * ratio_a_derivative
    )
    h_density_derivative = (
        h_t_derivative * t_density_derivative
        + h_a_derivative * a_density_derivative
    )
    h_sigma_derivative = (
        h_t_derivative * t_sigma_derivative
    )
    correlation = n * (epsilon + h)
    correlation_density_derivative = (
        epsilon
        + h
        + n
        * (
            epsilon_density_derivative
            + h_density_derivative
        )
    )
    correlation_sigma_derivative = (
        n * h_sigma_derivative
    )
    energy = exchange + correlation
    v_density = density_active * (
        exchange_density_derivative
        + correlation_density_derivative
    )
    v_sigma = sigma_active * (
        exchange_sigma_derivative
        + correlation_sigma_derivative
    )
    return energy, v_density, v_sigma


def _pw92_spin_interpolation(n, polarization):
    """Spin-polarized PW92 uniform-gas correlation energy per particle."""
    rs = (3.0 / (4.0 * math.pi * n)) ** (1.0 / 3.0)
    eps_unpolarized = _pw92_g(rs, _PW)
    eps_polarized = _pw92_g(rs, _PW_POLARIZED)
    # The PW92 spin-stiffness branch is parameterized with the opposite sign.
    spin_stiffness = -_pw92_g(rs, _PW_SPIN_STIFFNESS)
    zeta = polarization
    interpolation = (
        (1.0 + zeta) ** (4.0 / 3.0)
        + (1.0 - zeta) ** (4.0 / 3.0)
        - 2.0
    ) / (2.0 ** (4.0 / 3.0) - 2.0)
    interpolation_second_zero = 4.0 / (
        9.0 * (2.0 ** (1.0 / 3.0) - 1.0)
    )
    return (
        eps_unpolarized
        + spin_stiffness
        * interpolation
        / interpolation_second_zero
        * (1.0 - zeta**4)
        + (eps_polarized - eps_unpolarized)
        * interpolation
        * zeta**4
    )


def pbe_spin_energy_density(
    rho_alpha,
    rho_beta,
    sigma_aa,
    sigma_ab,
    sigma_bb,
):
    """Collinear spin-PBE energy density per unit volume.

    ``sigma_aa``, ``sigma_ab``, and ``sigma_bb`` are respectively
    ``|grad n_alpha|^2``, ``grad n_alpha . grad n_beta``, and
    ``|grad n_beta|^2``.  The formula matches LibXC's spin-polarized PBE
    convention and reduces to :func:`pbe_energy_density` in the unpolarized
    limit.
    """
    na = rho_alpha.clamp_min(0.0)
    nb = rho_beta.clamp_min(0.0)
    n = (na + nb).clamp_min(RHO_FLOOR)
    zeta = ((na - nb) / n).clamp(
        min=-1.0 + POLARIZATION_FLOOR,
        max=1.0 - POLARIZATION_FLOOR,
    )

    # Exact exchange spin scaling.  The factor 1/2 converts the unpolarized
    # functional evaluated at twice one spin density back to that spin channel.
    exchange = 0.5 * _pbe_exchange_density(
        2.0 * na, 4.0 * sigma_aa
    ) + 0.5 * _pbe_exchange_density(
        2.0 * nb, 4.0 * sigma_bb
    )

    eps_c = _pw92_spin_interpolation(n, zeta)
    phi = 0.5 * (
        (1.0 + zeta) ** (2.0 / 3.0)
        + (1.0 - zeta) ** (2.0 / 3.0)
    )
    kF = (3.0 * math.pi**2 * n) ** (1.0 / 3.0)
    ks = torch.sqrt(4.0 * kF / math.pi)
    sigma_total = (
        sigma_aa + 2.0 * sigma_ab + sigma_bb
    ).clamp_min(0.0)
    t2 = sigma_total / (
        4.0 * phi.square() * ks.square() * n.square()
    )
    phi3 = phi**3
    Abig = (_BETA / _GAMMA) / (
        torch.exp(-eps_c / (_GAMMA * phi3)) - 1.0
    )
    numerator = 1.0 + Abig * t2
    denominator = (
        1.0 + Abig * t2 + Abig.square() * t2.square()
    )
    gradient_correlation = (
        _GAMMA
        * phi3
        * torch.log(
            1.0
            + (_BETA / _GAMMA)
            * t2
            * numerator
            / denominator
        )
    )
    correlation = n * (eps_c + gradient_correlation)
    return exchange + correlation


def pbe_exc(rho, sigma):
    """PBE energy PER PARTICLE, exc = e / rho (matches LibXC 'exc')."""
    return pbe_energy_density(rho, sigma) / rho.clamp_min(RHO_FLOOR)


def pbe_spin_exc(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb):
    """Spin-PBE energy per particle (total density normalization)."""
    total = (rho_alpha + rho_beta).clamp_min(RHO_FLOOR)
    return pbe_spin_energy_density(
        rho_alpha,
        rho_beta,
        sigma_aa,
        sigma_ab,
        sigma_bb,
    ) / total


def _restricted_gga_derivatives(energy_density, rho, sigma, second: bool):
    """Evaluate detached restricted-GGA coefficient fields once.

    This helper is intentionally a setup operation.  Consumers cache the
    returned first- and second-derivative fields and apply the resulting local
    linear map without retaining or revisiting this autograd graph.
    """

    r = rho.detach().clone().requires_grad_(True)
    s = sigma.detach().clone().requires_grad_(True)
    e = energy_density(r, s)
    vrho, vsigma = torch.autograd.grad(e.sum(), (r, s), create_graph=second)
    out = {
        "exc": (e / r.clamp_min(RHO_FLOOR)).detach(),
        "vrho": vrho.detach(),
        "vsigma": vsigma.detach(),
    }
    if second:
        (v2rho2,) = torch.autograd.grad(
            vrho.sum(), r, retain_graph=True, create_graph=True
        )
        (v2rhosigma,) = torch.autograd.grad(
            vrho.sum(), s, retain_graph=True
        )
        (v2sigma2,) = torch.autograd.grad(vsigma.sum(), s)
        out.update(
            v2rho2=v2rho2.detach(),
            v2rhosigma=v2rhosigma.detach(),
            v2sigma2=v2sigma2.detach(),
        )
    return out


def pbe_derivatives(rho, sigma, second: bool = True):
    """All PBE derivatives by autograd, for LibXC comparison (Gate A).

    Returns a dict with exc, vrho, vsigma, and (if second) v2rho2, v2rhosigma,
    v2sigma2 -- the same quantities LibXC's eval_xc returns for a GGA.
    """
    return _restricted_gga_derivatives(
        pbe_energy_density, rho, sigma, second
    )


def revpbe_derivatives(rho, sigma, second: bool = True):
    """Detached revPBE coefficient fields for frozen response kernels."""

    return _restricted_gga_derivatives(
        revpbe_energy_density, rho, sigma, second
    )


def pbe_spin_derivatives(
    rho_alpha,
    rho_beta,
    sigma_aa,
    sigma_ab,
    sigma_bb,
):
    """Spin-PBE energy and its five first derivatives.

    Returned derivative names follow LibXC's polarized GGA ordering.
    """
    inputs = [
        value.detach().clone().requires_grad_(True)
        for value in (
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
        )
    ]
    energy = pbe_spin_energy_density(*inputs)
    derivatives = torch.autograd.grad(energy.sum(), inputs)
    total = (inputs[0] + inputs[1]).clamp_min(RHO_FLOOR)
    return {
        "exc": (energy / total).detach(),
        "vrho_alpha": derivatives[0].detach(),
        "vrho_beta": derivatives[1].detach(),
        "vsigma_aa": derivatives[2].detach(),
        "vsigma_ab": derivatives[3].detach(),
        "vsigma_bb": derivatives[4].detach(),
    }


def pbe_functional(rho, sigma):
    """(e, v_rho, v_sigma) interface compatible with ks.xc_energy_potential.

    v_rho/v_sigma are computed by autograd on a detached local graph (used only
    where an EXPLICIT V_xc matrix is wanted; the decoder instead differentiates
    the total energy w.r.t. the density matrix)."""
    r = rho.detach().clone().requires_grad_(True)
    s = sigma.detach().clone().requires_grad_(True)
    e = pbe_energy_density(r, s)
    v_rho, v_sigma = torch.autograd.grad(e.sum(), (r, s))
    return e.detach(), v_rho.detach(), v_sigma.detach()
