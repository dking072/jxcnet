"""Pure-Torch semilocal part of the original wB97X-D functional.

This module implements LibXC ``HYB_GGA_XC_WB97X_D`` (functional 471) with
the nonlocal Hartree--Fock exchange omitted, exactly as LibXC does when its
GGA energy density is evaluated.  The returned quantity is the energy per
unit volume, not ``exc`` per electron.

The original API is the restricted (spin-unpolarized) specialization of the
MPL-2.0 LibXC 6.2.2 Maple definition ``hyb_gga_xc_wb97.mpl``. An explicit
spin-resolved API below follows the LibXC 7.0.0 spin/PW92/Stoll definitions
without changing that restricted API. Keeping ordinary Torch algebra is
important here: grid-controller training needs
mixed second derivatives of the scalar energy with respect to the density,
grid geometry, and controller parameters.

Reference:
    J.-D. Chai and M. Head-Gordon, PCCP 10, 6615 (2008).
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "WB97XDLocalFunctional",
    "WB97XDSpinLocalFunctional",
    "wb97xd_energy_density",
    "wb97xd_exc",
    "wb97xd_spin_energy_density",
]


# LibXC functional 471 parameters.  c_x multiplies the short-range LDA
# exchange attenuation; c_ss/c_ab multiply the Stoll same/opposite-spin PW92
# correlation pieces.
_C_X = (0.777964, 0.661160, 0.574541, -5.25671, 11.6386)
_C_SS = (1.0, -6.90539, 31.3343, -51.0533, 26.4423)
_C_AB = (1.0, 1.79413, -12.0477, 14.0847, -8.50809)
_OMEGA = 0.2
_DENSITY_THRESHOLD = 1.0e-14
_ZETA_THRESHOLD = 2.220446049250313e-16


def _poly(coefficients: tuple[float, ...], u: torch.Tensor) -> torch.Tensor:
    """Evaluate the B97 enhancement polynomial with Horner's rule."""

    result = torch.full_like(u, coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        result = result * u + coefficient
    return result


def _sr_lda_exchange_attenuation(a: torch.Tensor) -> torch.Tensor:
    """Short-range LDA exchange attenuation used by wB97X-D.

    LibXC switches to the large-``a`` inverse-power expansion at 1.35.  Both
    branches are evaluated on numerically safe arguments so ``torch.where``
    retains finite higher derivatives.
    """

    exact_a = a.clamp(min=torch.finfo(a.dtype).tiny, max=1.35)
    inverse = exact_a.reciprocal()
    exp_term = torch.exp(-0.25 * inverse.square())
    helper = (
        2.0
        * exact_a
        * (
            exp_term
            - 1.5
            - 2.0 * exact_a.square() * (exp_term - 1.0)
        )
        + math.sqrt(math.pi) * torch.erf(0.5 * inverse)
    )
    exact = 1.0 - (8.0 / 3.0) * exact_a * helper

    series_a = a.clamp_min(1.35)
    a2 = series_a.square()
    a4 = a2.square()
    a6 = a4 * a2
    a8 = a4.square()
    a10 = a8 * a2
    a12 = a8 * a4
    a14 = a12 * a2
    a16 = a8.square()
    asymptotic = (
        1.0 / (36.0 * a2)
        - 1.0 / (960.0 * a4)
        + 1.0 / (26880.0 * a6)
        - 1.0 / (829440.0 * a8)
        + 1.0 / (28385280.0 * a10)
        - 1.0 / (1073479680.0 * a12)
        + 1.0 / (44590694400.0 * a14)
        - 1.0 / (2021444812800.0 * a16)
    )
    return torch.where(a >= 1.35, asymptotic, exact)


def wb97xd_exc(rho: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Return restricted wB97X-D semilocal ``exc`` per electron.

    Args:
        rho: Spin-summed electron density.
        sigma: ``|grad rho|^2``.
    """

    # LibXC's unpolarized kernel screens each rho/2 spin density.  Clamping
    # keeps the inactive branch finite while the final where restores the
    # exact zero contribution below the threshold.
    active = 0.5 * rho > _DENSITY_THRESHOLD
    n = rho.clamp_min(2.0 * _DENSITY_THRESHOLD)
    sig = sigma.clamp_min(0.0)

    cbrt2 = 2.0 ** (1.0 / 3.0)
    cbrt3 = 3.0 ** (1.0 / 3.0)
    cbrt4 = 4.0 ** (1.0 / 3.0)
    inv_pi_cbrt = (1.0 / math.pi) ** (1.0 / 3.0)
    n_cbrt = n ** (1.0 / 3.0)
    n_two_thirds = n_cbrt.square()
    n2 = n.square()

    # The restricted specialization of LibXC's spin-scaled exchange branch.
    exchange_prefactor = cbrt3 * inv_pi_cbrt * cbrt4**2 * cbrt2
    a = (
        (9.0 ** (2.0 / 3.0))
        * (1.0 / math.pi) ** (2.0 / 3.0)
        * _OMEGA
        * cbrt3
        / (18.0 * n_cbrt)
    )
    attenuation = _sr_lda_exchange_attenuation(a)

    reduced = cbrt2**2 * sig / (n_two_thirds * n2)
    ux = 0.004 * reduced / (1.0 + 0.004 * reduced)
    exchange_enhancement = _poly(_C_X, ux)
    exchange = (
        -3.0
        / 16.0
        * exchange_prefactor
        * cbrt2
        * n_cbrt
        * attenuation
        * exchange_enhancement
    )

    # PW92 uniform-gas correlation, written in the same algebraic form as the
    # LibXC Maple kernel.  These are per-particle Stoll parallel/perpendicular
    # components before the B97 enhancement factors are applied.
    total_rs = cbrt3 * inv_pi_cbrt * cbrt4**2 / n_cbrt
    same_spin_rs = cbrt2 * total_rs
    same_spin_sqrt_rs = torch.sqrt(same_spin_rs)
    same_spin_rs_three_halves = same_spin_rs * same_spin_sqrt_rs
    same_spin_rs_squared = (
        cbrt3**2
        * (1.0 / math.pi) ** (2.0 / 3.0)
        * cbrt4
        * cbrt2**2
        / n_two_thirds
    )
    total_sqrt_rs = torch.sqrt(total_rs)
    total_rs_three_halves = total_rs * total_sqrt_rs
    total_rs_squared = (
        cbrt3**2
        * (1.0 / math.pi) ** (2.0 / 3.0)
        * cbrt4
        / n_two_thirds
    )

    same_spin_log_unpolarized = torch.log(
        1.0
        + 16.081824322151104822
        / (
            3.79785 * same_spin_sqrt_rs
            + 0.8969 * same_spin_rs
            + 0.204775 * same_spin_rs_three_halves
            + 0.123235 * same_spin_rs_squared
        )
    )
    same_spin_log_polarized = torch.log(
        1.0
        + 32.164683177870697974
        / (
            7.05945 * same_spin_sqrt_rs
            + 1.549425 * same_spin_rs
            + 0.420775 * same_spin_rs_three_halves
            + 0.1562925 * same_spin_rs_squared
        )
    )
    same_spin_log_stiffness = torch.log(
        1.0
        + 29.608574643216675549
        / (
            5.1785 * same_spin_sqrt_rs
            + 0.905775 * same_spin_rs
            + 0.1100325 * same_spin_rs_three_halves
            + 0.1241775 * same_spin_rs_squared
        )
    )
    total_log_unpolarized = torch.log(
        1.0
        + 16.081824322151104822
        / (
            3.79785 * total_sqrt_rs
            + 0.8969 * total_rs
            + 0.204775 * total_rs_three_halves
            + 0.123235 * total_rs_squared
        )
    )
    total_log_stiffness = torch.log(
        1.0
        + 29.608574643216675549
        / (
            5.1785 * total_sqrt_rs
            + 0.905775 * total_rs
            + 0.1100325 * total_rs_three_halves
            + 0.1241775 * total_rs_squared
        )
    )

    # Retain LibXC's tiny zeta regularization term.  It is negligible in the
    # energy but makes agreement at the derivative level deterministic.
    zeta_four_thirds = _ZETA_THRESHOLD ** (4.0 / 3.0)
    spin_interpolation = (
        2.0 * cbrt2 + zeta_four_thirds - 2.0
    ) / (2.0 * cbrt2 - 2.0)
    pw_unpolarized = (
        0.062182
        * (1.0 + 0.053425 * same_spin_rs)
        * same_spin_log_unpolarized
    )
    pw_polarized = (
        0.03109
        * (1.0 + 0.05137 * same_spin_rs)
        * same_spin_log_polarized
    )
    pw_stiffness = (
        0.019751789702565206229
        * (1.0 + 0.0278125 * same_spin_rs)
        * same_spin_log_stiffness
    )
    same_spin_base = 0.5 * (
        -pw_unpolarized
        + spin_interpolation
        * (-pw_polarized + pw_unpolarized - pw_stiffness)
        + spin_interpolation * pw_stiffness
    )

    # The perpendicular Stoll component uses the zeta=0 PW92 total minus the
    # two same-spin pieces.  This is the direct simplification of t284 in the
    # generated LibXC kernel.
    opposite_spin_base = (
        -0.062182
        * (1.0 + 0.053425 * total_rs)
        * total_log_unpolarized
        - 2.0 * same_spin_base
    )

    uss = 0.2 * reduced / (1.0 + 0.2 * reduced)
    uab = 0.006 * reduced / (1.0 + 0.006 * reduced)
    correlation = (
        2.0 * same_spin_base * _poly(_C_SS, uss)
        + opposite_spin_base * _poly(_C_AB, uab)
    )

    exc = exchange + correlation
    return torch.where(active, exc, torch.zeros_like(exc))


def wb97xd_energy_density(
    rho: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """Return the restricted wB97X-D semilocal energy per unit volume."""

    return rho * wb97xd_exc(rho, sigma)


# Spin extension of the MPL-2.0 LibXC 7.0.0 Maple definitions (original
# Copyright (C) 2017 M.A.L. Marques). This Source Code Form is subject to
# the Mozilla Public License, v. 2.0, https://mozilla.org/MPL/2.0/.
# Authoritative definitions, including the Stoll and spin conventions:
# https://gitlab.com/libxc/libxc/-/blob/7.0.0/maple/gga_exc/hyb_gga_xc_wb97.mpl
# https://gitlab.com/libxc/libxc/-/blob/7.0.0/maple/b97.mpl
# https://gitlab.com/libxc/libxc/-/blob/7.0.0/maple/lda_exc/lda_c_pw.mpl
# https://gitlab.com/libxc/libxc/-/blob/7.0.0/maple/util.mpl


def _pw92_correlation(rs: torch.Tensor, zeta: torch.Tensor) -> torch.Tensor:
    """PW92 per electron with the original (not modified PW) parameters."""
    root = torch.sqrt(rs)
    parameters = (
        (.031091, .21370, 7.5957, 3.5876, 1.6382, .49294),
        (.015545, .20548, 14.1189, 6.1977, 3.3662, .62517),
        (.016887, .11125, 10.357, 3.6231, .88026, .49671),
    )
    values = []
    for a, alpha, b1, b2, b3, b4 in parameters:
        denominator = b1 * root + b2 * rs + b3 * rs * root + b4 * rs.square()
        values.append(-2 * a * (1 + alpha * rs) * torch.log1p(1 / (2 * a * denominator)))
    unpolarized, polarized, negative_stiffness = values
    interpolation = (
        (1 + zeta).clamp_min(_ZETA_THRESHOLD).pow(4 / 3)
        + (1 - zeta).clamp_min(_ZETA_THRESHOLD).pow(4 / 3)
        - 2
    ) / (2 ** (4 / 3) - 2)
    return (
        unpolarized
        + zeta.pow(4) * interpolation
        * (polarized - unpolarized + negative_stiffness / 1.709921)
        - interpolation * negative_stiffness / 1.709921
    )


def wb97xd_spin_energy_density(
    rho: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """Spin-resolved wB97X-D semilocal energy per volume, without HF/D.

    ``rho`` has shape ``(2, ...)`` and ``sigma`` shape ``(3, ...)`` in
    LibXC order aa, ab, bb. B97 uses the two same-spin reduced gradients;
    the cross-gradient invariant does not enter its scalar. All electronic
    derivatives, including the spin-antisymmetric Hessian, follow from this
    energy. This is an explicit opt-in extension: the legacy restricted
    function/adapter and accepted checkpoint behavior are unchanged.

    Vacuum and absent-spin branches are evaluated on safe arguments before
    masking. Screening boundaries themselves are not differentiability
    claims; derivative qualification uses strictly active densities.
    """
    if rho.ndim < 1 or rho.shape[0] != 2 or sigma.shape != (3, *rho.shape[1:]):
        raise ValueError("expected rho (2, ...) and sigma (3, ...) in aa, ab, bb order")
    nonnegative = rho.clamp_min(0)
    total = nonnegative.sum(dim=0)
    n = total.clamp_min(2 * _DENSITY_THRESHOLD)
    spins = nonnegative.clamp_min(_DENSITY_THRESHOLD)
    active_spin = nonnegative > _DENSITY_THRESHOLD
    rs_factor = (3 / (4 * math.pi)) ** (1 / 3)
    rs_spin = rs_factor / spins.pow(1 / 3)
    rs = rs_factor / n.pow(1 / 3)
    zeta = (nonnegative[0] - nonnegative[1]) / n
    # Work directly with squared gradients: no sqrt(0) in the Hessian.
    # Avoid a CPU-created advanced-index tensor in fixed-geometry CUDA replay.
    x2 = torch.stack((sigma[0], sigma[2])).clamp_min(0) / spins.pow(8 / 3)

    def enhancement(coefficients, gamma, reduced):
        gx = gamma * reduced
        return _poly(coefficients, gx / (1 + gx))

    a = _OMEGA / (2 * (6 * math.pi**2 * spins).pow(1 / 3))
    exchange = (
        -.75 * (6 / math.pi) ** (1 / 3) * spins.pow(4 / 3)
        * _sr_lda_exchange_attenuation(a) * enhancement(_C_X, .004, x2)
    )
    exchange = torch.where(active_spin, exchange, torch.zeros_like(exchange)).sum(dim=0)
    same = spins * _pw92_correlation(rs_spin, torch.ones_like(spins))
    same = torch.where(active_spin, same, torch.zeros_like(same))
    opposite = n * _pw92_correlation(rs, zeta) - same.sum(dim=0)
    correlation = (
        (same * enhancement(_C_SS, .2, x2)).sum(dim=0)
        + opposite * enhancement(_C_AB, .006, x2.mean(dim=0))
    )
    energy = exchange + correlation
    return torch.where(total > 2 * _DENSITY_THRESHOLD, energy, torch.zeros_like(energy))


class WB97XDLocalFunctional(torch.nn.Module):
    """Feature-dict adapter for the analytic local wB97X-D formula.

    It intentionally has no trainable functional parameters.  The surrounding
    adaptive quadrature owns all trainable state; this module merely evaluates
    the known GGA expression at its points.

    This adapter is restricted: it depends on the spin sum only.  It must
    not be used as an unrestricted B97 or triplet-response authority.  A
    spin-resolved extension requires its own LibXC derivative certificate.
    """

    spin_polarization_supported = False

    features = [
        "density",
        "kin",
        "grad",
        "grid_coords",
        "grid_weights",
        "atomic_grid_weights",
        "atomic_grid_sizes",
        "coarse_0_atomic_coords",
        "atomic_grid_size_bound_shape",
    ]

    def __init__(self, *, evaluation_dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.register_buffer(
            "evaluation_dtype_marker",
            torch.empty(0, dtype=evaluation_dtype),
        )

    def get_exc_density(
        self, features: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        density = features["density"].to(self.evaluation_dtype_marker.dtype)
        gradient = features["grad"].to(self.evaluation_dtype_marker.dtype)
        rho = density.sum(dim=0)
        total_gradient = gradient.sum(dim=0)
        sigma = total_gradient.square().sum(dim=0)
        return wb97xd_energy_density(rho, sigma)

    def get_exc(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        density = self.get_exc_density(features)
        weights = features["grid_weights"].to(density)
        return torch.dot(density.reshape(-1), weights.reshape(-1))


class WB97XDSpinLocalFunctional(WB97XDLocalFunctional):
    """Explicit spin-resolved adapter; no parameters or runtime LibXC calls.

    A two-spin API alone is not a certificate for SCF/TDA or charged states;
    those still require qualification of the complete learned composition.
    """

    spin_polarization_supported = True

    def get_exc_density(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        rho = features["density"].to(self.evaluation_dtype_marker.dtype)
        grad = features["grad"].to(self.evaluation_dtype_marker.dtype)
        if grad.shape != (2, 3, *rho.shape[1:]):
            raise ValueError("expected spin gradients of shape (2, 3, ...)")
        sigma = torch.stack((
            grad[0].square().sum(dim=0),
            (grad[0] * grad[1]).sum(dim=0),
            grad[1].square().sum(dim=0),
        ))
        return wb97xd_spin_energy_density(rho, sigma)
