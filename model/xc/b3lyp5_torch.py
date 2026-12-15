"""Pure-Torch semilocal part of B3LYP5 (LibXC ``HYB_GGA_XC_B3LYP5``).

    E_xc^sl = 0.08 LDA_X + 0.72 GGA_X_B88 + 0.19 LDA_C_VWN (VWN5) + 0.81 GGA_C_LYP

and 0.2 full-range Hartree--Fock exchange, which is *not* part of this module (the
runtime's exchange components carry it), exactly as LibXC evaluates the GGA part of
a hybrid.  This is the transition-metal teacher's functional (PySCF ``xc="b3lyp5"``;
plain ``b3lyp`` may select VWN3 (VWN_RPA) and must not be used).

The returned quantity is the energy per unit volume, not ``exc`` per electron, with
the same calling conventions as :mod:`model.xc.wb97xd_torch`:

* restricted: ``b3lyp5_energy_density(rho, sigma)`` with the spin-summed density and
  ``sigma = |grad rho|^2``;
* spin-resolved: ``b3lyp5_spin_energy_density(rho, sigma)`` with ``rho`` of shape
  ``(2, ...)`` and ``sigma`` of shape ``(3, ...)`` in LibXC order aa, ab, bb.

Only ordinary Torch algebra is used, so all density, geometry and parameter
derivatives (including the second derivatives of the TDA kernel) come from autograd.
Every non-smooth point (sqrt of sigma in B88, zero spin densities) is evaluated on a
safe argument before masking, so higher derivatives stay finite.

References: A. D. Becke, PRA 38, 3098 (1988); C. Lee, W. Yang, R. G. Parr, PRB 37,
785 (1988) in the Miehlich--Savin--Stoll--Preuss form (CPL 157, 200 (1989));
S. H. Vosko, L. Wilk, M. Nusair, CJP 58, 1200 (1980) (functional V, "VWN5");
P. J. Stephens et al., JPC 98, 11623 (1994).
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "B3LYP5_HF_FRACTION",
    "B3LYP5LocalFunctional",
    "B3LYP5SpinLocalFunctional",
    "b3lyp5_energy_density",
    "b3lyp5_exc",
    "b3lyp5_spin_energy_density",
]

B3LYP5_HF_FRACTION = 0.2
_A_SLATER, _A_B88, _A_VWN, _A_LYP = 0.08, 0.72, 0.19, 0.81
_DENSITY_THRESHOLD = 1.0e-14
_ZETA_THRESHOLD = 2.220446049250313e-16       # LibXC's default: 1 +- zeta never reaches 0 exactly
_X_FACTOR = 0.75 * (6.0 / math.pi) ** (1.0 / 3.0)        # spin-resolved Slater constant (= Becke's C_x)
_B88_BETA, _B88_GAMMA = 0.0042, 6.0
_LYP_A, _LYP_B, _LYP_C, _LYP_D = 0.04918, 0.132, 0.2533, 0.349
_C_F = 0.3 * (3.0 * math.pi**2) ** (2.0 / 3.0)
# VWN5 parameters (paramagnetic, ferromagnetic, spin stiffness), LibXC vwn.mpl
_VWN = (
    (0.0310907, 3.72744, 12.9352, -0.10498),
    (0.01554535, 7.06042, 18.0578, -0.32500),
    (-1.0 / (6.0 * math.pi**2), 1.13107, 13.0045, -0.0047584),
)
_FPP = 4.0 / (9.0 * (2.0 ** (1.0 / 3.0) - 1.0))


def _x_asinh_x(s: torch.Tensor) -> torch.Tensor:
    """x * asinh(x) as a function of s = x^2 (even and analytic in x, so smooth in s).

    The series branch keeps the derivatives at s = 0 finite (the direct form has
    d sqrt(s)/ds = inf there)."""
    small = s < 1.0e-6
    s_big = torch.where(small, torch.ones_like(s), s)
    x = s_big.sqrt()
    exact = x * torch.asinh(x)
    s_small = torch.where(small, s, torch.zeros_like(s))
    series = s_small * (1.0 - s_small / 6.0 + 3.0 * s_small.square() / 40.0)
    return torch.where(small, series, exact)


def _b88_spin(rho_s: torch.Tensor, sigma_ss: torch.Tensor) -> torch.Tensor:
    """B88 exchange of one spin channel per volume (full B88: Slater + gradient correction)."""
    rho43 = rho_s.pow(4.0 / 3.0)
    x2 = sigma_ss / rho43.square()
    correction = _B88_BETA * x2 / (1.0 + _B88_GAMMA * _B88_BETA * _x_asinh_x(x2))
    return -rho43 * (_X_FACTOR + correction)


def _vwn_aux(a: float, b: float, c: float, x0: float, rs: torch.Tensor) -> torch.Tensor:
    q = math.sqrt(4.0 * c - b * b)
    f1 = 2.0 * b / q
    f2 = b * x0 / (x0 * x0 + b * x0 + c)
    f3 = 2.0 * (2.0 * x0 + b) / q
    x = rs.sqrt()
    fx = rs + b * x + c
    return a * (torch.log(rs / fx) + (f1 - f2 * f3) * torch.atan(q / (2.0 * x + b))
                - f2 * torch.log((x - x0).square() / fx))


def _vwn5_per_electron(rs: torch.Tensor, zeta: torch.Tensor) -> torch.Tensor:
    paramagnetic = _vwn_aux(*_VWN[0], rs)
    ferromagnetic = _vwn_aux(*_VWN[1], rs)
    stiffness = _vwn_aux(*_VWN[2], rs)
    z4 = zeta.pow(4)
    f_zeta = ((1.0 + zeta).clamp_min(_ZETA_THRESHOLD).pow(4.0 / 3.0)
              + (1.0 - zeta).clamp_min(_ZETA_THRESHOLD).pow(4.0 / 3.0) - 2.0) / (2.0 ** (4.0 / 3.0) - 2.0)
    return (paramagnetic + stiffness * f_zeta * (1.0 - z4) / _FPP
            + (ferromagnetic - paramagnetic) * f_zeta * z4)


def _lyp(rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, total):
    """LYP correlation per volume (Miehlich-Savin-Stoll-Preuss form, as LibXC GGA_C_LYP)."""
    cbrt = total.pow(-1.0 / 3.0)
    denominator = 1.0 + _LYP_D * cbrt
    omega = torch.exp(-_LYP_C * cbrt) / denominator * total.pow(-11.0 / 3.0)
    delta = _LYP_C * cbrt + _LYP_D * cbrt / denominator
    grad2 = sigma_aa + 2.0 * sigma_ab + sigma_bb
    ab = rho_a * rho_b
    bracket = (
        ab * (2.0 ** (11.0 / 3.0) * _C_F * (rho_a.pow(8.0 / 3.0) + rho_b.pow(8.0 / 3.0))
              + (47.0 / 18.0 - 7.0 * delta / 18.0) * grad2
              - (2.5 - delta / 18.0) * (sigma_aa + sigma_bb)
              - (delta - 11.0) / 9.0 * (rho_a / total * sigma_aa + rho_b / total * sigma_bb))
        - (2.0 / 3.0) * total.square() * grad2
        + ((2.0 / 3.0) * total.square() - rho_a.square()) * sigma_bb
        + ((2.0 / 3.0) * total.square() - rho_b.square()) * sigma_aa
    )
    return -_LYP_A * 4.0 / denominator * ab / total - _LYP_A * _LYP_B * omega * bracket


def b3lyp5_spin_energy_density(rho: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Spin-resolved B3LYP5 semilocal energy per volume (no HF exchange, no dispersion).

    ``rho`` (2, ...) and ``sigma`` (3, ...) in aa, ab, bb order.  Absent-spin and vacuum
    branches are evaluated on safe arguments and masked."""
    if rho.ndim < 1 or rho.shape[0] != 2 or sigma.shape != (3, *rho.shape[1:]):
        raise ValueError("expected rho (2, ...) and sigma (3, ...) in aa, ab, bb order")
    nonnegative = rho.clamp_min(0)
    total_raw = nonnegative.sum(dim=0)
    active = total_raw > 2 * _DENSITY_THRESHOLD
    total = total_raw.clamp_min(2 * _DENSITY_THRESHOLD)
    active_spin = nonnegative > _DENSITY_THRESHOLD
    spins = nonnegative.clamp_min(_DENSITY_THRESHOLD)
    sig_aa = sigma[0].clamp_min(0)
    sig_bb = sigma[2].clamp_min(0)
    # |sigma_ab| <= sqrt(sigma_aa sigma_bb) holds for real gradients; no clamp, so the
    # derivative in sigma_ab is the physical one.
    sig_ab = sigma[1]
    same = torch.stack((sig_aa, sig_bb))

    slater = -_X_FACTOR * spins.pow(4.0 / 3.0)
    b88 = _b88_spin(spins, same)
    exchange = torch.where(active_spin, _A_SLATER * slater + _A_B88 * b88, torch.zeros_like(slater)).sum(dim=0)

    rs = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0) * total.pow(-1.0 / 3.0)
    zeta = ((nonnegative[0] - nonnegative[1]) / total).clamp(-1.0, 1.0)
    vwn = total * _vwn5_per_electron(rs, zeta)
    # LYP with an absent spin: rho_s -> 0 terms vanish smoothly; masked spins enter as exact zeros.
    rho_a = torch.where(active_spin[0], spins[0], torch.zeros_like(spins[0]))
    rho_b = torch.where(active_spin[1], spins[1], torch.zeros_like(spins[1]))
    lyp = _lyp(rho_a, rho_b, torch.where(active_spin[0], sig_aa, torch.zeros_like(sig_aa)),
               torch.where(active_spin[0] & active_spin[1], sig_ab, torch.zeros_like(sig_ab)),
               torch.where(active_spin[1], sig_bb, torch.zeros_like(sig_bb)), total)
    energy = exchange + _A_VWN * vwn + _A_LYP * lyp
    return torch.where(active, energy, torch.zeros_like(energy))


def b3lyp5_energy_density(rho: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Restricted B3LYP5 semilocal energy per volume (spin-summed ``rho``, ``sigma = |grad rho|^2``)."""
    half = 0.5 * rho
    quarter = 0.25 * sigma
    return b3lyp5_spin_energy_density(torch.stack((half, half)), torch.stack((quarter, quarter, quarter)))


def b3lyp5_exc(rho: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Restricted B3LYP5 semilocal ``exc`` per electron (zero where the density is screened)."""
    energy = b3lyp5_energy_density(rho, sigma)
    return torch.where(rho > 2 * _DENSITY_THRESHOLD, energy / rho.clamp_min(2 * _DENSITY_THRESHOLD),
                       torch.zeros_like(energy))


class B3LYP5LocalFunctional(torch.nn.Module):
    """Feature-dict restricted adapter (spin sum only), as ``WB97XDLocalFunctional``."""

    spin_polarization_supported = False
    hf_fraction = B3LYP5_HF_FRACTION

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
        self.register_buffer("evaluation_dtype_marker", torch.empty(0, dtype=evaluation_dtype))

    def get_exc_density(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        density = features["density"].to(self.evaluation_dtype_marker.dtype)
        gradient = features["grad"].to(self.evaluation_dtype_marker.dtype)
        rho = density.sum(dim=0)
        sigma = gradient.sum(dim=0).square().sum(dim=0)
        return b3lyp5_energy_density(rho, sigma)

    def get_exc(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        density = self.get_exc_density(features)
        weights = features["grid_weights"].to(density)
        return torch.dot(density.reshape(-1), weights.reshape(-1))


class B3LYP5SpinLocalFunctional(B3LYP5LocalFunctional):
    """Explicit spin-resolved adapter (UKS / spin-flip kernels)."""

    spin_polarization_supported = True

    def get_exc_density(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        rho = features["density"].to(self.evaluation_dtype_marker.dtype)
        grad = features["grad"].to(self.evaluation_dtype_marker.dtype)
        if grad.shape != (2, 3, *rho.shape[1:]):
            raise ValueError("expected spin gradients of shape (2, 3, ...)")
        sigma = torch.stack((grad[0].square().sum(dim=0), (grad[0] * grad[1]).sum(dim=0),
                             grad[1].square().sum(dim=0)))
        return b3lyp5_spin_energy_density(rho, sigma)
