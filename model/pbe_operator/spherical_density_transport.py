"""Learned anisotropic angular transport for hub-and-spoke quadrature.

The accepted controller places a rigid, frame-rotated Lebedev rule on every
atom and learns only radial deformations along each spoke.  This module adds
an angular stage that moves the directions themselves.  Every atom predicts a
complete positive density on the unit sphere,

    rho_A(s; r) = 1 + sum_{l=1}^{L} sum_m c_{A,lm}(r) Y_lm(s),

and the parent Lebedev rule is transported onto that density by Moser's flow.
Points concentrate where ``rho`` is large; their quadrature weights are
divided by ``rho`` at the moved direction.  This is an exact change of
variables of the continuous flow:

    T_# (dOmega) = rho dOmega,   |det DT(s)| = 1 / rho(T(s)).

With ``rho_t = 1 + t (rho - 1)`` and ``Delta psi = 1 - rho`` the velocity is
``v_t = grad_S psi / rho_t``.  On the sphere the Poisson problem is diagonal
in spherical harmonics, ``psi = sum c_lm Y_lm / (l (l + 1))``, so the field,
its potential and the velocity are all closed form.  The ODE is integrated
with a fixed number of projected RK4 steps; the discrete map's Jacobian agrees
with ``1 / rho`` to fourth order (see
``tests/test_spherical_density_transport.py``).  An optional step-doubling
audit reports the discretization error of every evaluation.

Two positive density parametrizations are provided.

``bounded-linear``
    ``c`` is an equivariant readout scaled by a smooth Cauchy--Schwarz
    majorant so that ``|rho - 1| < amplitude``.  Simple, but the majorant is
    conservative: multi-lobed densities saturate near a 2x contrast.

``sum-of-squares`` (default)
    ``rho = eps + (1 - eps) sum_k q_k^2 / sum_k <q_k^2>`` with each ``q_k`` a
    degree-``L/2`` harmonic polynomial.  Positivity (``rho >= eps``) holds by
    construction, so no majorant limits the contrast.  ``q_k^2`` is expanded
    exactly into degree-``L`` harmonics by fixed product (Gaunt) maps
    identified once in float64.

The coefficients are equivariant: degree-``l`` hub features are contracted
with scalar weights generated from the atom context, exactly like
:class:`DirectCDFSpokeHead`.  The flow is defined intrinsically by ``rho``,
so ``T`` commutes with rotations and the composite grid stays covariant.
The last generator layers start at zero, so a promoted controller reproduces
its parent grid exactly until the new head is trained.

Radial coupling.  The angular density may depend on the *physical* radius
``r`` of each point through a smooth partition of unity in ``log r``.  The
grid map is then the composition

    (q, s) -> (r = R(q; s), s) -> (r, T(s; r)),

of the existing star-shaped radial chart and an angular map at fixed
physical radius.  The second map is block triangular, so the complete
Jacobian is the existing radial weight times ``1 / rho(T(s; r); r)``.
Radial mixing is a convex combination of positive densities, so it never
breaks positivity.  With one radial basis function the transport is shared
by every shell of a spoke and is evaluated once per spoke.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from model.pbe_operator.e3nn_compat import _spherical_harmonics
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from model.pbe_operator.hub_spoke_grid import (
    HubSpokeGridController,
    _element_indices,
)

__all__ = [
    "SphericalTransportConfig",
    "SphericalHarmonicField",
    "SphericalDensityHead",
    "SphericalTransportHubSpokeGridController",
    "bound_density_coefficients",
    "moser_sphere_transport",
    "promote_to_spherical_transport",
    "sum_of_squares_coefficients",
]

PARAMETRIZATIONS = ("bounded-linear", "sum-of-squares")


@dataclass(frozen=True)
class SphericalTransportConfig:
    """Configuration of the learned angular density and its transport."""

    # Highest harmonic degree of the angular density (and of the flow).  For
    # the sum-of-squares density it must be even; each square has degree
    # l_max / 2.  It cannot exceed the hub's equivariant feature degree.
    l_max: int = 4
    parametrization: str = "sum-of-squares"
    # bounded-linear: upper bound on |rho - 1| through a smooth majorant.
    amplitude: float = 0.9
    # sum-of-squares: number of squares and the guaranteed density floor.
    squares: int = 4
    density_floor: float = 0.15
    # Fixed number of projected RK4 steps of the Moser flow.  It is part of
    # the model and must never be adapted per geometry.
    steps: int = 4
    # One basis function: one shared transport per spoke.  More functions
    # make the density depend on the physical point radius.
    radial_basis: int = 1
    radial_basis_min_bohr: float = 0.25
    radial_basis_max_bohr: float = 6.0
    # Optional smooth taper r^2 / (r^2 + r_c^2) that makes the innermost
    # shells isotropic.  Zero disables it.  Any nonzero value forces the
    # point-resolved path because the field then depends on radius.
    core_taper_bohr: float = 0.0
    hidden_channels: int = 128
    element_embedding_channels: int = 16
    # Same role as ``HubSpokeGridConfig.spoke_field_scale``: keeps the first
    # sign-normalized Adam updates of the zero-initialized head small.
    coefficient_scale: float = 0.05
    normalize_equivariant_features: bool = True
    # Smooth floor sqrt(rms^2 + floor^2) of the per-degree feature scale, so
    # the normalization has no kink even if a degree's features vanish.
    normalization_floor: float = 1.0e-6
    # Seed of the new head's initializer.  Construction forks the CPU RNG so
    # promoting a restored controller never perturbs the trainer's RNG.
    seed: int = 20261006
    # Rematerialize each RK step during backward.  Useful for the
    # point-resolved path on large cells.
    checkpoint_steps: bool = False

    def __post_init__(self) -> None:
        if self.l_max < 1:
            raise ValueError("the angular density needs at least degree one")
        if self.parametrization not in PARAMETRIZATIONS:
            raise ValueError(f"density parametrization must be one of {PARAMETRIZATIONS}")
        if self.parametrization == "sum-of-squares" and self.l_max % 2:
            raise ValueError("a sum-of-squares density needs an even degree")
        if not 0.0 < self.amplitude < 1.0:
            raise ValueError("the density amplitude bound must lie in (0, 1)")
        if self.squares < 1:
            raise ValueError("the sum-of-squares density needs at least one square")
        if not 0.0 < self.density_floor < 1.0:
            raise ValueError("the density floor must lie in (0, 1)")
        if self.steps < 1:
            raise ValueError("the transport needs at least one RK4 step")
        if self.radial_basis < 1:
            raise ValueError("the radial basis needs at least one function")
        if not 0.0 < self.radial_basis_min_bohr < self.radial_basis_max_bohr:
            raise ValueError("radial basis bounds must satisfy 0 < min < max")
        if self.core_taper_bohr < 0.0:
            raise ValueError("the core taper radius cannot be negative")
        if min(self.hidden_channels, self.element_embedding_channels) < 1:
            raise ValueError("density-head widths must be positive")
        if self.coefficient_scale <= 0.0:
            raise ValueError("the coefficient scale must be positive")
        if self.normalization_floor <= 0.0:
            raise ValueError("the feature normalization floor must be positive")

    @property
    def coefficient_count(self) -> int:
        return (self.l_max + 1) ** 2 - 1

    @property
    def square_l_max(self) -> int:
        return self.l_max // 2

    @property
    def feature_l_max(self) -> int:
        """Highest hub degree the head reads."""

        return self.square_l_max if self.parametrization == "sum-of-squares" else self.l_max

    @property
    def point_resolved(self) -> bool:
        return self.radial_basis > 1 or self.core_taper_bohr > 0.0


def _harmonics(l_max: int, points: torch.Tensor) -> torch.Tensor:
    return _spherical_harmonics(l_max, points[..., 0], points[..., 1], points[..., 2])


class SphericalHarmonicField(nn.Module):
    """Component-normalized real harmonics and their exact ambient gradients.

    e3nn's generated harmonics are homogeneous harmonic polynomials.  The
    ambient gradient of a degree-``l`` harmonic polynomial is a harmonic
    polynomial of degree ``l - 1``, hence an exact linear combination of the
    degree ``l - 1`` harmonics.  Those fixed maps are identified once in
    float64 at construction; at run time a gradient is a matrix product with
    lower-degree values and is differentiable to every order.
    """

    def __init__(self, l_max: int) -> None:
        super().__init__()
        if l_max < 1:
            raise ValueError("harmonic field degree must be positive")
        self.l_max = int(l_max)
        count = (self.l_max + 1) ** 2 - 1
        low = self.l_max**2
        degrees = torch.cat(
            [torch.full((2 * l + 1,), l, dtype=torch.long) for l in range(1, self.l_max + 1)]
        )
        self.register_buffer("degrees", degrees, persistent=False)
        self.register_buffer(
            "inverse_laplacian",
            1.0 / (degrees * (degrees + 1)).to(torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "gradient_map",
            self._fit_gradient_map(self.l_max).reshape(3, count, low),
            persistent=False,
        )

    @staticmethod
    def _fit_gradient_map(l_max: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(20261006)
        samples = 8 * (l_max + 1) ** 2
        points = torch.randn(samples, 3, dtype=torch.float64, generator=generator)
        points = points.requires_grad_(True)
        values = _harmonics(l_max, points)
        count = (l_max + 1) ** 2 - 1
        low = l_max**2
        gradients = torch.stack(
            [
                torch.autograd.grad(values[:, 1 + index].sum(), points, retain_graph=True)[0]
                for index in range(count)
            ],
            dim=1,
        ).detach()
        values = values.detach()
        result = torch.zeros(3, count, low, dtype=torch.float64)
        row = 0
        for degree in range(1, l_max + 1):
            width = 2 * degree + 1
            lower = values[:, (degree - 1) ** 2 : degree**2]
            for axis in range(3):
                target = gradients[:, row : row + width, axis]
                solution = torch.linalg.lstsq(lower, target).solution
                residual = (lower @ solution - target).abs().max()
                if float(residual) > 1.0e-9 * float(target.abs().max().clamp_min(1.0)):
                    raise RuntimeError(f"harmonic gradient fit failed at l={degree}")
                result[axis, row : row + width, (degree - 1) ** 2 : degree**2] = solution.mT
            row += width
        return result

    def values(self, directions: torch.Tensor) -> torch.Tensor:
        """All degrees ``0..l_max``; ``directions`` must be unit vectors."""

        return _harmonics(self.l_max, directions)

    def potential_gradient_map(self, coefficients: torch.Tensor) -> torch.Tensor:
        """Map density coefficients to ``grad psi`` coefficients on degrees < L.

        ``psi = sum c / (l(l+1)) Y`` and ``grad psi = G_c @ Y_{<L}`` with the
        returned ``G_c`` of shape ``[..., 3, L^2]``.  It is constant along a
        flow line, so it is formed once per transported direction.
        """

        scaled = coefficients * self.inverse_laplacian.to(coefficients)
        return torch.einsum("...n,ank->...ak", scaled, self.gradient_map.to(coefficients))


def _fit_product_map(square_l_max: int) -> torch.Tensor:
    """Exact ``Y_a Y_b = sum_n P_abn Y_n`` for degrees ``a, b <= L_q``.

    On the unit sphere a product of two harmonics of degrees ``<= L_q`` is a
    polynomial of degree ``<= 2 L_q``, hence a finite harmonic expansion.  The
    fit is exact to round-off and is checked.
    """

    full = 2 * square_l_max
    generator = torch.Generator().manual_seed(20261007)
    points = torch.nn.functional.normalize(
        torch.randn(12 * (full + 1) ** 2, 3, dtype=torch.float64, generator=generator), dim=-1
    )
    low = _harmonics(square_l_max, points)
    high = _harmonics(full, points)
    products = (low[:, :, None] * low[:, None, :]).reshape(len(points), -1)
    solution = torch.linalg.lstsq(high, products).solution
    residual = (high @ solution - products).abs().max()
    if float(residual) > 1.0e-10:
        raise RuntimeError("harmonic product fit failed")
    # Selection rules make most Gaunt entries exactly zero; remove the
    # least-squares round-off so constant squares give exactly rho = 1.
    solution = torch.where(solution.abs() < 1.0e-12, torch.zeros_like(solution), solution)
    width = low.shape[-1]
    return solution.mT.reshape(width, width, -1).contiguous()


def bound_density_coefficients(
    coefficients: torch.Tensor, degrees: torch.Tensor, amplitude: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smoothly scale coefficients so that ``|rho - 1| < amplitude`` everywhere.

    With component normalization ``|sum_m c_lm Y_lm| <= sqrt(2l+1) |c_l|``.
    Cauchy--Schwarz over the ``D`` degrees gives the smooth majorant
    ``|rho - 1|^2 <= D sum_l (2l+1) |c_l|^2 = A``.  Scaling by
    ``(1 + A / a^2)^(-1/2)`` maps the bound to ``a sqrt(u / (1 + u)) < a`` and
    is the identity to first order at zero.  Returns the scaled coefficients
    and the scaled majorant (the guaranteed bound on ``|rho - 1|``).
    """

    degree_weights = (2 * degrees + 1).to(coefficients)
    distinct = int(degrees.max()) if degrees.numel() else 0
    majorant = distinct * (degree_weights * coefficients.square()).sum(dim=-1)
    ratio = majorant / (amplitude * amplitude)
    factor = torch.rsqrt(1.0 + ratio)
    bounded = coefficients * factor[..., None]
    return bounded, amplitude * torch.sqrt(ratio / (1.0 + ratio))


def sum_of_squares_coefficients(
    squares: torch.Tensor, product_map: torch.Tensor, floor: float
) -> torch.Tensor:
    """Degree ``>= 1`` coefficients of ``eps + (1-eps) sum q_k^2 / sum <q_k^2>``.

    ``squares`` has shape ``[..., K, (L_q+1)^2]`` and holds each ``q_k``'s full
    harmonic coefficients including degree zero.  With component
    normalization ``<q_k^2> = |q_k|^2`` and the degree-zero coefficient of
    ``sum q_k^2`` equals that sum, so the returned density has mean one and
    is bounded below by ``floor`` everywhere.
    """

    expansion = torch.einsum("...ka,...kb,abn->...n", squares, squares, product_map.to(squares))
    norm = squares.square().sum(dim=(-2, -1))
    return (1.0 - floor) * expansion[..., 1:] / norm[..., None]


def _unit(vector: torch.Tensor) -> torch.Tensor:
    return vector / torch.linalg.vector_norm(vector, dim=-1, keepdim=True)


def _moser_velocity(
    field: SphericalHarmonicField,
    directions: torch.Tensor,
    coefficients: torch.Tensor,
    gradient_map: torch.Tensor,
    time: float,
) -> torch.Tensor:
    values = field.values(directions)
    rho = 1.0 + (coefficients * values[..., 1:]).sum(dim=-1)
    ambient = torch.einsum("...ak,...k->...a", gradient_map, values[..., : field.l_max**2])
    tangent = ambient - (ambient * directions).sum(dim=-1, keepdim=True) * directions
    return tangent / (1.0 + time * (rho - 1.0))[..., None]


def _rk4_step(
    field: SphericalHarmonicField,
    directions: torch.Tensor,
    coefficients: torch.Tensor,
    gradient_map: torch.Tensor,
    time: float,
    step: float,
) -> torch.Tensor:
    k1 = _moser_velocity(field, directions, coefficients, gradient_map, time)
    k2 = _moser_velocity(
        field, _unit(directions + 0.5 * step * k1), coefficients, gradient_map, time + 0.5 * step
    )
    k3 = _moser_velocity(
        field, _unit(directions + 0.5 * step * k2), coefficients, gradient_map, time + 0.5 * step
    )
    k4 = _moser_velocity(
        field, _unit(directions + step * k3), coefficients, gradient_map, time + step
    )
    return _unit(directions + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))


def moser_sphere_transport(
    field: SphericalHarmonicField,
    directions: torch.Tensor,
    coefficients: torch.Tensor,
    *,
    steps: int,
    checkpoint_steps: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transport unit ``directions`` from the uniform measure to ``rho``.

    ``coefficients`` must describe a positive density and broadcast against
    ``directions[..., 0]``.  Returns the moved directions and the angular
    Jacobian ``1 / rho(T(s))`` that multiplies each quadrature weight.
    """

    coefficients = coefficients.to(directions)
    coefficients = coefficients.expand(*directions.shape[:-1], coefficients.shape[-1])
    gradient_map = field.potential_gradient_map(coefficients)
    current = directions
    step = 1.0 / float(steps)
    for index in range(steps):
        time = index * step
        if checkpoint_steps and torch.is_grad_enabled():
            current = activation_checkpoint(
                _rk4_step,
                field,
                current,
                coefficients,
                gradient_map,
                time,
                step,
                use_reentrant=False,
            )
        else:
            current = _rk4_step(field, current, coefficients, gradient_map, time, step)
    rho = 1.0 + (coefficients * field.values(current)[..., 1:]).sum(dim=-1)
    return current, 1.0 / rho


class SphericalDensityHead(nn.Module):
    """Equivariant per-atom parameters of the angular density.

    For degree ``l`` and radial basis function ``b`` the generic contraction
    is ``x_{A,b,lm} = sum_k W_{b,k}(context_A) h_{A,l,k,m} / sqrt(C_l)``, with
    scalar weights generated from the normalized invariant features and an
    element embedding.

    ``bounded-linear`` returns density coefficients ``[..., atoms, basis, n]``
    for degrees ``1..L``.  ``sum-of-squares`` returns the squares
    ``[..., atoms, basis, K, (L/2+1)^2]`` including their degree-zero entries
    ``1/sqrt(K) + a_k``, where ``a_k`` is a scalar MLP output.  Every final
    generator layer is zero, so the initial density is exactly uniform; the
    nonzero constant squares keep every square's gradient alive at identity.
    """

    def __init__(
        self,
        *,
        feature_widths: tuple[int, ...],
        atomic_numbers: torch.Tensor,
        elements: tuple[int, ...],
        config: SphericalTransportConfig,
    ) -> None:
        super().__init__()
        if config.feature_l_max >= len(feature_widths):
            raise ValueError(
                f"angular density head needs hub degree {config.feature_l_max}, "
                f"but the hub has {len(feature_widths) - 1}"
            )
        self.config = config
        self.feature_widths = tuple(int(value) for value in feature_widths)
        self.read_l_max = int(config.feature_l_max)
        self.basis = int(config.radial_basis)
        self.channels = config.squares if config.parametrization == "sum-of-squares" else 1
        self.register_buffer(
            "atom_elements", _element_indices(atomic_numbers, tuple(elements)), persistent=False
        )
        self.element_embedding = nn.Parameter(
            0.1 * torch.randn(len(elements), config.element_embedding_channels)
        )
        self.scalar_norm = nn.LayerNorm(self.feature_widths[0])
        context = self.feature_widths[0] + config.element_embedding_channels
        outputs = {
            str(degree): self.basis * self.channels * self.feature_widths[degree]
            for degree in range(1, self.read_l_max + 1)
        }
        if config.parametrization == "sum-of-squares":
            outputs["0"] = self.basis * self.channels
        self.generators = nn.ModuleDict(
            {
                key: nn.Sequential(
                    nn.Linear(context, config.hidden_channels),
                    nn.SiLU(),
                    nn.Linear(config.hidden_channels, width),
                )
                for key, width in outputs.items()
            }
        )
        for generator in self.generators.values():
            nn.init.zeros_(generator[-1].weight)
            nn.init.zeros_(generator[-1].bias)

    def forward(
        self, features: list[torch.Tensor], dtype: torch.dtype = torch.float64
    ) -> torch.Tensor:
        """Context MLPs run in the head's dtype; contractions in ``dtype``."""

        scalar = features[0].squeeze(-1)
        mlp_dtype = self.scalar_norm.weight.dtype
        scalar = self.scalar_norm(scalar.to(mlp_dtype))
        element = self.element_embedding[self.atom_elements]
        if scalar.ndim == 3:
            element = element.unsqueeze(0).expand(scalar.shape[0], -1, -1)
        context = torch.cat((scalar, element), dim=-1)
        rows = []
        for degree in range(1, self.read_l_max + 1):
            equivariant = features[degree].to(dtype)
            if self.config.normalize_equivariant_features:
                scale = torch.sqrt(
                    equivariant.square().mean(dim=(-2, -1), keepdim=True)
                    + self.config.normalization_floor**2
                )
                equivariant = equivariant / scale
            width = self.feature_widths[degree]
            weights = self.generators[str(degree)](context).to(dtype)
            weights = weights.reshape(*weights.shape[:-1], self.basis, self.channels, width)
            rows.append(
                torch.einsum("...bck,...km->...bcm", weights, equivariant) / math.sqrt(width)
            )
        scale = self.config.coefficient_scale
        if self.config.parametrization == "bounded-linear":
            return scale * torch.cat(rows, dim=-1)[..., 0, :]
        constant = self.generators["0"](context).to(dtype)
        constant = constant.reshape(*constant.shape[:-1], self.basis, self.channels, 1)
        constant = scale * constant + 1.0 / math.sqrt(self.channels)
        return torch.cat((constant, scale * torch.cat(rows, dim=-1)), dim=-1)


def _radial_partition(
    radius: torch.Tensor, config: SphericalTransportConfig
) -> torch.Tensor:
    """Smooth partition of unity in ``log r``; shape ``[..., basis]``."""

    if config.radial_basis == 1:
        return torch.ones_like(radius)[..., None]
    centers = torch.linspace(
        math.log(config.radial_basis_min_bohr),
        math.log(config.radial_basis_max_bohr),
        config.radial_basis,
        dtype=radius.dtype,
        device=radius.device,
    )
    width = float(centers[1] - centers[0])
    logits = -0.5 * ((torch.log(radius.clamp_min(1.0e-8))[..., None] - centers) / width).square()
    return torch.softmax(logits, dim=-1)


class SphericalTransportHubSpokeGridController(HubSpokeGridController):
    """Hub-and-spoke controller with a learned anisotropic angular stage.

    The parent controller is evaluated unchanged and produces radii along its
    frame-rotated Lebedev directions.  This class then transports each
    direction on its sphere and multiplies the raw weight by the angular
    Jacobian.  Use :func:`promote_to_spherical_transport` to upgrade an
    existing (possibly checkpoint-loaded) controller in place.
    """

    spherical_transport_config: SphericalTransportConfig

    def __init__(
        self,
        template: Any,
        config: Any = None,
        *,
        transport_config: SphericalTransportConfig | None = None,
        backbone: nn.Module | None = None,
        frame_id_reference_positions: torch.Tensor | None = None,
    ) -> None:
        super().__init__(
            template,
            config,
            backbone=backbone,
            frame_id_reference_positions=frame_id_reference_positions,
        )
        self._install_spherical_transport(template, transport_config or SphericalTransportConfig())

    def _install_spherical_transport(
        self, template: Any, transport_config: SphericalTransportConfig
    ) -> None:
        if self.direct_spoke_field is not None:
            raise ValueError("angular transport needs geometry-dependent hub features")
        if self.measure_head is not None or self.residual_energy_head is not None:
            raise ValueError(
                "angular transport is not composed with XC measure or residual-energy heads"
            )
        if transport_config.feature_l_max > self.config.l_max:
            raise ValueError(
                f"angular density head needs hub degree {transport_config.feature_l_max}, "
                f"above the controller hub degree {self.config.l_max}"
            )
        reference = next(self.parameters())
        self.spherical_transport_config = transport_config
        self.spherical_field = SphericalHarmonicField(transport_config.l_max).to(
            device=reference.device
        )
        if transport_config.parametrization == "sum-of-squares":
            self.register_buffer(
                "_transport_product_map",
                _fit_product_map(transport_config.square_l_max).to(reference.device),
                persistent=False,
            )
        else:
            self._transport_product_map = None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(transport_config.seed)
            head = SphericalDensityHead(
                feature_widths=self.config.feature_widths,
                atomic_numbers=template.atomic_numbers.cpu(),
                elements=self.config.elements,
                config=transport_config,
            )
        self.spherical_density_head = head.to(device=reference.device)
        canonical = (
            template.point_directions
            if hasattr(template, "point_directions")
            else template.offsets / torch.linalg.vector_norm(template.offsets, dim=-1, keepdim=True)
        )
        # Points with the same parent atom and canonical Lebedev direction
        # share a physical direction after any per-atom frame rotation.
        quantized = torch.round(canonical.detach().to(torch.float64) * 2.0**24).to(torch.long)
        keys = torch.cat((template.parent_atoms.to(torch.long)[:, None], quantized), dim=-1)
        unique, point_to_spoke = torch.unique(keys, dim=0, return_inverse=True)
        point_index = torch.arange(len(point_to_spoke), device=point_to_spoke.device)
        representative = torch.full(
            (len(unique),), len(point_to_spoke), dtype=torch.long, device=point_to_spoke.device
        ).scatter_reduce(0, point_to_spoke, point_index, reduce="amin")
        self.register_buffer(
            "_transport_point_to_spoke", point_to_spoke.to(reference.device), persistent=False
        )
        self.register_buffer(
            "_transport_spoke_points", representative.to(reference.device), persistent=False
        )
        self.register_buffer(
            "_transport_spoke_atoms",
            template.parent_atoms.to(torch.long)[representative].to(reference.device),
            persistent=False,
        )
        self._transport_features: list[torch.Tensor] | None = None
        self._audit_step_doubling = False
        self.last_transport_summary: dict[str, torch.Tensor] | None = None

    def set_step_doubling_audit(self, enabled: bool = True) -> None:
        """Also integrate with ``2 N`` steps (no gradient) and report the
        Richardson estimate of the discretization error in the summary."""

        self._audit_step_doubling = bool(enabled)

    def transport_parameters(self) -> list[nn.Parameter]:
        return list(self.spherical_density_head.parameters())

    # The parent computes hub features internally.  Its direction hooks
    # receive them, so they are captured there for the post-processing
    # stage of the same call rather than evaluating the backbone twice.
    def _rotated_directions(self, features, positions, template, fallback_direction):
        self._transport_features = features
        return super()._rotated_directions(features, positions, template, fallback_direction)

    def _rotated_directions_batch(
        self, features, positions, template, batch_size, fallback_direction
    ):
        self._transport_features = features
        return super()._rotated_directions_batch(
            features, positions, template, batch_size, fallback_direction
        )

    def forward(self, positions, template, *, parent_offsets=None, cell=None):
        if positions.ndim == 3:
            return self.forward_batch(
                positions, template, parent_offsets=parent_offsets, cell=cell
            )
        coordinates, raw_weights, diagnostics = super().forward(
            positions, template, parent_offsets=parent_offsets, cell=cell
        )
        return self._transport_angular(positions, template, coordinates, raw_weights, diagnostics)

    def forward_batch(
        self,
        positions,
        template,
        *,
        parent_offsets=None,
        precomputed_features=None,
        cell=None,
    ):
        coordinates, raw_weights, diagnostics = super().forward_batch(
            positions,
            template,
            parent_offsets=parent_offsets,
            precomputed_features=precomputed_features,
            cell=cell,
        )
        return self._transport_angular(positions, template, coordinates, raw_weights, diagnostics)

    def _density_coefficients(self, head_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-basis density coefficients and a lower bound on ``rho``."""

        config = self.spherical_transport_config
        if config.parametrization == "sum-of-squares":
            coefficients = sum_of_squares_coefficients(
                head_output, self._transport_product_map, config.density_floor
            )
            return coefficients, torch.full_like(coefficients[..., 0], config.density_floor)
        coefficients, bound = bound_density_coefficients(
            head_output, self.spherical_field.degrees, config.amplitude
        )
        return coefficients, 1.0 - bound

    def _transport_angular(self, positions, template, coordinates, raw_weights, diagnostics):
        features, self._transport_features = self._transport_features, None
        if features is None:
            raise RuntimeError("hub features were not captured for the angular transport")
        config = self.spherical_transport_config
        field = self.spherical_field
        base = diagnostics["_rotated_point_directions"]
        parents = template.parent_atoms
        centers = positions[..., parents, :]
        # The parent places every point at center + radius * unit direction.
        radius = ((coordinates - centers) * base).sum(dim=-1)
        head_output = self.spherical_density_head(features, base.dtype)
        # [..., atoms, basis, n]: positive densities per radial basis function.
        atom_coefficients, floor = self._density_coefficients(head_output)
        if config.point_resolved:
            partition = _radial_partition(radius, config)
            # A convex combination of positive densities stays positive.
            coefficients = (partition[..., None] * atom_coefficients[..., parents, :, :]).sum(
                dim=-2
            )
            if config.core_taper_bohr > 0.0:
                taper = radius.square() / (radius.square() + config.core_taper_bohr**2)
                coefficients = coefficients * taper[..., None]
            sources = base
        else:
            coefficients = atom_coefficients[..., self._transport_spoke_atoms, 0, :]
            sources = base[..., self._transport_spoke_points, :]
        moved_sources, source_jacobian = moser_sphere_transport(
            field,
            sources,
            coefficients,
            steps=config.steps,
            checkpoint_steps=config.checkpoint_steps,
        )
        if config.point_resolved:
            direction, jacobian = moved_sources, source_jacobian
        else:
            gather = self._transport_point_to_spoke
            direction = moved_sources[..., gather, :]
            jacobian = source_jacobian[..., gather]
        moved = centers + radius[..., None] * direction
        weights = raw_weights * jacobian
        with torch.no_grad():
            cosine = (direction * base).sum(dim=-1).clamp(-1.0, 1.0)
            displacement = torch.arccos(cosine).max()
            summary = {
                "minimum_angular_jacobian": jacobian.min(),
                "maximum_angular_jacobian": jacobian.max(),
                "maximum_angular_displacement_radians": displacement,
                "guaranteed_minimum_density": floor.min(),
                "coefficient_rms_by_degree": torch.stack(
                    [
                        atom_coefficients[..., l * l - 1 : (l + 1) ** 2 - 1].square().mean().sqrt()
                        for l in range(1, config.l_max + 1)
                    ]
                ),
            }
            if self._audit_step_doubling:
                fine, fine_jacobian = moser_sphere_transport(
                    field, sources, coefficients.detach(), steps=2 * config.steps
                )
                angle = torch.arccos((fine * moved_sources).sum(dim=-1).clamp(-1.0, 1.0))
                relative = (source_jacobian / fine_jacobian - 1.0).abs()
                # RK4 Richardson factor 2^4 / (2^4 - 1).
                summary["step_doubling_angle_radians"] = (16.0 / 15.0) * angle.max()
                summary["step_doubling_weight_relative"] = (16.0 / 15.0) * relative.max()
        self.last_transport_summary = summary
        return (
            moved,
            weights,
            diagnostics
            | {
                "angular_jacobian": jacobian,
                "maximum_angular_displacement": displacement,
                "_transported_point_directions": direction,
                "spherical_transport_summary": summary,
            },
        )

    def checkpoint(self) -> dict[str, Any]:
        payload = super().checkpoint()
        payload["architecture"] = "hub-and-spoke-grid+spherical-density-transport"
        payload["spherical_transport_config"] = asdict(self.spherical_transport_config)
        return payload


def promote_to_spherical_transport(
    controller: HubSpokeGridController,
    template: Any,
    transport_config: SphericalTransportConfig | None = None,
) -> SphericalTransportHubSpokeGridController:
    """Upgrade a constructed or checkpoint-loaded controller in place.

    Every existing parameter, buffer and state-dict key is retained; only
    ``spherical_density_head.*`` is added.  Because that head starts at zero
    the promoted controller reproduces the parent grid exactly.  Any module
    holding the controller (e.g. the periodic XC functional) sees the
    promotion because the object identity is unchanged.
    """

    if isinstance(controller, SphericalTransportHubSpokeGridController):
        raise ValueError("controller already carries an angular transport")
    if type(controller) is not HubSpokeGridController:
        raise TypeError("only plain HubSpokeGridController instances can be promoted")
    controller.__class__ = SphericalTransportHubSpokeGridController
    controller._install_spherical_transport(template, transport_config or SphericalTransportConfig())
    return controller  # type: ignore[return-value]
