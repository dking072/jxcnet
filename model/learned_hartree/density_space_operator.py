"""Geometry-conditioned low-rank Hartree operator in density-feature space.

At fixed geometry the complete map is

``density -> pooled l<=L features -> symmetric kernel -> grid potential``.

The geometry network predicts only the feature basis and kernel.  Density
enters linearly, which makes the resulting Hartree energy quadratic and its
potential linear and self-adjoint by construction.
"""

from __future__ import annotations

import copy
import itertools
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from e3nn import o3
from e3nn.io import CartesianTensor
from torch import nn

from model.learned_hartree.erf_multipole_energy import (
    ErfMultipoleEnergy,
    ErfMultipoleEnergyConfig,
)
from model.learned_hartree.fourier_multipole_energy import (
    FourierMultipoleEnergy,
    FourierMultipoleEnergyConfig,
)
from model.learned_hartree.multipole_heads import AtomicMultipoles
from model.learned_hartree.multipole_tensors import (
    spherical_to_cartesian_stf,
)
from model.learned_hartree.nequip_density_model import (
    DensityNequIP,
    DensityNequIPConfig,
)
from model.nao.compact_coulomb_tables import (
    CompactCoulombPairTable,
    evaluate_compact_coulomb_pair_table,
    generate_adaptive_body_frame_pair_table,
    generate_ewald_short_range_pair_table,
)
from model.nao.aims_hartree import (
    FreeAtomReferenceBank,
    PromolecularHartreePairTable,
)
from model.nao.multipole_auxiliary import (
    compile_compact_multipole_shell,
)
from model.nao.solid_harmonics import real_spherical_harmonics
from model.pbe_operator.adaptive_quadrature_v3 import PreparedGridBatch
from model.pbe_operator.segmented_ops import contiguous_segment_sum
from model.pbe_operator.smooth_pair_features import compact_c2_absolute

__all__ = [
    "AnalyticErfcFieldSelfEnergy",
    "AnalyticErfcGaussianPairInteraction",
    "DensitySpaceHartreeConfig",
    "DensitySpaceHartreeEvaluation",
    "DensitySpaceLearnedHartree",
    "IrrepResolvedPairDensityEnergy",
    "LinearDensityTransportEnergy",
    "DensityMessagePassingEnergy",
    "EquivariantDensityMessageEnergy",
    "DensityIrrepPool",
    "GaussianAuxiliaryRadialBasis",
    "RadialMomentBasis",
    "ShellAugmentedRadialBasis",
]


def _c2_pair_cutoff(distance: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Unit plateau followed by a C2 switch over the outer 20% of support."""

    onset = 0.8 * float(cutoff)
    coordinate = ((distance - onset) / (float(cutoff) - onset)).clamp(0.0, 1.0)
    smoothstep = coordinate**3 * (10.0 + coordinate * (-15.0 + 6.0 * coordinate))
    return torch.where(distance < float(cutoff), 1.0 - smoothstep, torch.zeros_like(distance))


def _soft_bound_irrep(feature: torch.Tensor, bound: float) -> torch.Tensor:
    """Smoothly bound each atom's complete radial/angular multiplet.

    This is used only for learned local features.  The unmodified physical
    moments remain available to the analytic long-range electrostatics.
    The eighth-power onset leaves ordinary small features nearly unchanged.
    """

    squared_norm = feature.square().sum(dim=(-1, -2), keepdim=True)
    ratio = (squared_norm / (float(bound) ** 2)).square().square()
    return feature * (1.0 + ratio).pow(-0.125)


def _soft_bound_irrep_adjoint(
    feature: torch.Tensor,
    bounded_adjoint: torch.Tensor,
    bound: float,
) -> torch.Tensor:
    """Transpose Jacobian of ``_soft_bound_irrep`` for the analytic V path."""

    squared_norm = feature.square().sum(dim=(-1, -2), keepdim=True)
    ratio = (squared_norm / (float(bound) ** 2)).square().square()
    factor = (1.0 + ratio).pow(-0.125)
    projection = (feature * bounded_adjoint).sum(dim=(-1, -2), keepdim=True)
    coefficient = (
        factor * ratio / ((1.0 + ratio) * squared_norm.clamp_min(1.0e-30))
    )
    return factor * bounded_adjoint - coefficient * feature * projection


@dataclass(frozen=True)
class DensitySpaceHartreeConfig:
    radial_channels: int = 8
    shell_cardinal_channels: int = 0
    density_lmax: int = 2
    # Optional smooth cap on learned l>=3 local density moments.  Physical
    # multipoles and their analytic long-range energy are not capped.
    local_high_degree_soft_bound: float = 0.0
    local_rank: int = 32
    radial_scale_bohr: float = 5.0
    local_kernel_scale: float = 0.02
    isotropic_kernel_scale: float = 0.02
    point_diagonal_kernel_scale: float = 0.0
    charge_field_kernel_scale: float = 0.0
    global_charge_kernel_scale: float = 0.0
    force_isotropic_kernel_scale: float = 0.0
    force_anisotropic_kernel_scale: float = 0.0
    force_rank: int = 32
    force_pair_kernel_scale: float = 0.0
    force_pair_cutoff_bohr: float = 20.0
    force_pair_radial_channels: int = 16
    independent_force_backbone: bool = False
    # Optional EG-XC-like branch.  Unlike the geometry-conditioned quadratic
    # kernels above, this branch communicates the pooled density irreps
    # themselves before an invariant scalar-energy readout.  A zero scale
    # keeps historical checkpoints and inference paths bitwise unchanged.
    density_message_scale: float = 0.0
    # When the sampled input is a neutral deformation density, remove the
    # value and first electronic derivative of the message functional at
    # zero deformation.  This makes the branch a genuine deformation
    # quadratic (E[0] = dE/dn|0 = 0) while retaining nonlinear, nonlocal
    # communication away from the spherical-atom reference.
    density_message_reference_centered: bool = False
    # Feed the density-message branch the physical pooled moments before the
    # atom/channel conditioning used by the older quadratic ML-J heads.  This
    # gives independently trained scalar branches a stable electronic
    # coordinate system and permits exact composition with a host checkpoint
    # whose local-feature calibration differs.
    density_message_raw_pooled: bool = False
    # Add element/pair-type gates without changing the shared message tensor
    # shapes.  Unit initialization makes this a function-preserving extension
    # of an existing density-message checkpoint.
    density_message_species_conditioned: bool = False
    density_message_layers: int = 2
    density_message_channels: int = 12
    density_message_radial_channels: int = 16
    density_message_cutoff_bohr: float = 15.117808996
    # Directional counterpart of ``density_message_*``.  The inexpensive
    # scalar-distance branch above can only communicate equal-l tensors in a
    # common laboratory frame.  This branch couples the density irreps to
    # bond spherical harmonics through the already-qualified ML-J
    # ``DensityNequIP`` core, permitting angular-channel transfer while
    # retaining an atom-scaling graph.  It is always evaluated as the exact
    # Bregman remainder about zero deformation, so it cannot introduce a
    # geometry-only energy or force.
    density_equivariant_message_scale: float = 0.0
    density_equivariant_message_layers: int = 2
    density_equivariant_message_scalar_channels: int = 16
    density_equivariant_message_tensor_channels: int = 8
    density_equivariant_message_element_channels: int = 8
    density_equivariant_message_radial_channels: int = 8
    density_equivariant_message_radial_hidden_channels: int = 32
    density_equivariant_message_cutoff_bohr: float = 15.117808996
    # Optional Q2 branch: geometry-dependent transport remains exactly linear
    # in the signed density moments and is followed by a quadratic scalar
    # readout.  Unlike ``density_message_*`` this preserves exact quadratic
    # density dependence and therefore a density-independent electronic HVP.
    density_transport_scale: float = 0.0
    density_transport_layers: int = 2
    density_transport_radial_channels: int = 16
    density_transport_cutoff_bohr: float = 15.117808996
    # C3/Q2 experiment: transport the signed density and kinetic-density
    # moments in one joint electronic chart.  Concatenating the two linear
    # one-electron fields before the quadratic readout retains the n--tau
    # cross terms that an additive kinetic branch cannot express, while the
    # resulting scalar remains exactly quadratic in the deformation matrix.
    density_kinetic_transport_scale: float = 0.0
    # Full H2 pair kernel for a quadratic density functional.  Q2 above
    # transports equal-l laboratory-frame multiplets with scalar radial
    # matrices.  A general rotationally invariant two-centre kernel also
    # contains (d_A^l1 x d_B^l2)^L . Y_L(R_AB) couplings.  This branch adds
    # precisely those missing bond-direction terms without introducing any
    # nonlinear dependence on the electronic deformation.
    density_pair_irrep_scale: float = 0.0
    density_pair_irrep_radial_channels: int = 12
    density_pair_irrep_cutoff_bohr: float = 15.117808996
    # C2/H2 experiment: apply the same inexpensive pair-irrep kernel to the
    # signed kinetic-density deformation.  Tau is a one-electron grid field,
    # so this remains ERI-free while exposing orbital-gradient information
    # unavailable in the scalar density alone.
    kinetic_pair_irrep_scale: float = 0.0
    kinetic_pair_irrep_radial_channels: int = 12
    kinetic_pair_irrep_cutoff_bohr: float = 15.117808996
    pair_kernel_scale: float = 0.02
    pair_cutoff_bohr: float = 10.0
    pair_kernel_envelope: str = "screened-erfc"
    pair_screening_sigma_bohr: float = 2.0
    pair_screening_floor: float = 0.0
    pair_tail_tolerance: float = 1.0e-6
    native_edge_pair_features: bool = False
    pair_radial_channels: int = 16
    field_initial_scale: float = 0.05
    multipole_residual_scale: float = 0.05
    analytic_self_scale: float = 0.0
    analytic_self_channels: int = 6
    analytic_self_lmax: int = 4
    analytic_self_min_exponent_bohr2: float = 0.015
    analytic_self_max_exponent_bohr2: float = 96.0
    analytic_self_omega_bohr_inverse: float = 2.0**-0.5
    analytic_pair_l0_scale: float = 0.0
    analytic_pair_scale: float = 0.0
    analytic_penetration_scale: float = 0.0
    analytic_reconstruction_scale: float = 0.0
    analytic_reconstruction_metric: str = "overlap"
    analytic_pair_lmax: int = 6
    analytic_pair_cutoff_bohr: float = 10.0
    analytic_pair_table_spacing_bohr: float = 0.1
    neutral_atom_reference: bool = False
    external_neutral_atom_reference: bool = False
    periodic_joint_neutral_reference: bool = False
    periodic_reference_couple_to_multipoles: bool = False
    neutral_atom_angular_points: int = 48
    neutral_atom_pair_block: int = 16
    # The density-space kernel is also useful as a generic signed quadratic
    # functional (for example, the short/intermediate-range exchange residual
    # left after an external analytic LR-K term).  In that use the fixed
    # Coulomb multipole baseline must be absent rather than silently added to
    # the learned target.  Keep the historical Hartree behavior as the default.
    long_range_energy_scale: float = 1.0
    long_range: ErfMultipoleEnergyConfig = ErfMultipoleEnergyConfig()
    periodic_long_range: FourierMultipoleEnergyConfig | None = None

    def __post_init__(self) -> None:
        if self.radial_channels < 4:
            raise ValueError("density-space Hartree needs at least four radial channels")
        if self.shell_cardinal_channels < 0:
            raise ValueError("shell-cardinal radial channel count cannot be negative")
        if (
            self.shell_cardinal_channels
            and self.radial_channels != self.shell_cardinal_channels + 3
        ):
            raise ValueError(
                "shell-cardinal mode requires radial_channels=shell_cardinal_channels+3"
            )
        if self.density_lmax < 2:
            raise ValueError("density-space Hartree needs density channels through l=2")
        if self.local_rank < 1:
            raise ValueError("local Hartree rank must be positive")
        if self.force_rank < 1:
            raise ValueError("force-residual Hartree rank must be positive")
        if (
            self.radial_scale_bohr <= 0
            or self.local_kernel_scale <= 0
            or not math.isfinite(self.local_high_degree_soft_bound)
            or self.local_high_degree_soft_bound < 0
            or self.isotropic_kernel_scale < 0
            or self.point_diagonal_kernel_scale < 0
            or self.charge_field_kernel_scale < 0
            or self.global_charge_kernel_scale < 0
            or self.force_isotropic_kernel_scale < 0
            or self.force_anisotropic_kernel_scale < 0
            or self.force_pair_kernel_scale < 0
            or self.force_pair_cutoff_bohr <= 0
            or self.density_message_scale < 0
            or self.density_message_layers < 1
            or self.density_message_channels < 1
            or self.density_message_radial_channels < 1
            or self.density_message_cutoff_bohr <= 0
            or self.density_equivariant_message_scale < 0
            or self.density_equivariant_message_layers < 1
            or self.density_equivariant_message_scalar_channels < 1
            or self.density_equivariant_message_tensor_channels < 1
            or self.density_equivariant_message_element_channels < 1
            or self.density_equivariant_message_radial_channels < 1
            or self.density_equivariant_message_radial_hidden_channels < 1
            or self.density_equivariant_message_cutoff_bohr <= 0
            or self.density_transport_scale < 0
            or self.density_transport_layers < 1
            or self.density_transport_radial_channels < 1
            or self.density_transport_cutoff_bohr <= 0
            or self.density_kinetic_transport_scale < 0
            or self.density_pair_irrep_scale < 0
            or self.density_pair_irrep_radial_channels < 1
            or self.density_pair_irrep_cutoff_bohr <= 0
            or self.kinetic_pair_irrep_scale < 0
            or self.kinetic_pair_irrep_radial_channels < 1
            or self.kinetic_pair_irrep_cutoff_bohr <= 0
            or self.pair_kernel_scale < 0
            or self.pair_cutoff_bohr <= 0
            or self.pair_kernel_envelope not in {
                "screened-erfc",
                "c2-only",
                "legacy-cosine",
            }
            or self.pair_screening_sigma_bohr <= 0
            or not 0.0 <= self.pair_screening_floor <= 1.0
            or not 0 < self.pair_tail_tolerance < 1
            # These analytic Gaussian-field terms are also used as fixed
            # exchange control variates.  Exchange has the opposite
            # quadratic sign from Hartree, so their external scales must be
            # signed even though all radial metrics remain positive.
            or not math.isfinite(self.analytic_self_scale)
            or self.analytic_self_min_exponent_bohr2 <= 0
            or self.analytic_self_max_exponent_bohr2 <= self.analytic_self_min_exponent_bohr2
            or self.analytic_self_omega_bohr_inverse <= 0
            or not math.isfinite(self.analytic_pair_l0_scale)
            or not math.isfinite(self.analytic_pair_scale)
            or not math.isfinite(self.analytic_penetration_scale)
            or self.analytic_reconstruction_scale < 0
            or self.analytic_pair_cutoff_bohr <= 0
            or self.analytic_pair_table_spacing_bohr <= 0
            or not math.isfinite(self.long_range_energy_scale)
        ):
            raise ValueError("Hartree radial/kernel scales must be positive")
        if self.neutral_atom_angular_points < 2 or self.neutral_atom_pair_block < 1:
            raise ValueError("neutral-atom quadrature and pair block must be positive")
        if self.external_neutral_atom_reference and not self.neutral_atom_reference:
            raise ValueError("external neutral-atom mode requires a neutral-atom reference")
        if self.periodic_joint_neutral_reference and (
            not self.external_neutral_atom_reference
            or self.periodic_long_range is None
        ):
            raise ValueError(
                "joint periodic neutral reference requires external reference "
                "mode and a periodic long-range operator"
            )
        if self.pair_radial_channels < 1:
            raise ValueError("pair radial channel count must be positive")
        if (
            self.pair_kernel_envelope == "screened-erfc"
            and math.erfc(
                0.8 * self.pair_cutoff_bohr / self.pair_screening_sigma_bohr
            )
            > self.pair_tail_tolerance
        ):
            raise ValueError(
                "pair cutoff begins before the requested erfc tail tolerance"
            )
        if self.force_pair_radial_channels < 1:
            raise ValueError("force-pair radial channel count must be positive")
        if self.analytic_self_channels < 1:
            raise ValueError("analytic self basis must have at least one channel")
        if self.analytic_self_lmax < 0:
            raise ValueError("analytic self angular rank cannot be negative")
        if self.analytic_pair_lmax < 0:
            raise ValueError("analytic pair angular rank cannot be negative")
        if self.long_range.maximum_degree > self.density_lmax:
            raise ValueError(
                "long-range multipole rank cannot exceed retained density rank"
            )
        if (
            self.periodic_long_range is not None
            and self.periodic_long_range.maximum_degree
            != self.long_range.maximum_degree
        ):
            raise ValueError(
                "finite and periodic long-range multipole ranks must agree"
            )
        if (
            self.analytic_self_scale != 0
            or self.analytic_pair_l0_scale != 0
            or self.analytic_pair_scale != 0
            or self.analytic_penetration_scale != 0
        ) and self.analytic_self_lmax > self.density_lmax:
            raise ValueError("analytic self rank cannot exceed the retained density rank")
        if (
            self.analytic_pair_scale != 0 or self.analytic_penetration_scale != 0
        ) and self.analytic_pair_lmax > min(self.analytic_self_lmax, self.density_lmax):
            raise ValueError("analytic pair rank cannot exceed the Gaussian or density rank")
        if self.analytic_pair_scale != 0 and self.analytic_penetration_scale != 0:
            raise ValueError("short-range and penetration pair baselines are mutually exclusive")
        if self.analytic_reconstruction_metric not in ("overlap", "coulomb"):
            raise ValueError("analytic reconstruction metric must be 'overlap' or 'coulomb'")


@dataclass(frozen=True)
class DensitySpaceHartreeEvaluation:
    energy: torch.Tensor
    local_energy: torch.Tensor
    charge_field_energy: torch.Tensor
    global_charge_energy: torch.Tensor
    force_residual_energy: torch.Tensor
    long_range_energy: torch.Tensor
    analytic_self_energy: torch.Tensor
    analytic_pair_energy: torch.Tensor
    potential: torch.Tensor
    kinetic_potential: torch.Tensor | None
    density: torch.Tensor
    pooled_density: tuple[torch.Tensor, ...]
    multipoles: AtomicMultipoles
    reference_energy: torch.Tensor
    reference_cross_energy: torch.Tensor
    reference_density: torch.Tensor
    deformation_density: torch.Tensor
    j_ov: torch.Tensor | None = None
    j_valence_vv: torch.Tensor | None = None


class RadialMomentBasis(nn.Module):
    """Regular solid-harmonic radial factors ``R_kl=r^l f_k``.

    ``f_0=1`` exactly, so channel zero is the physical monopole, dipole or
    quadrupole radial moment for ``l=0,1,2``.  The remaining channels are
    fixed overlapping Gaussians in the bounded coordinate
    ``s_Z(r)=r/(r+r0_Z)``.  Factoring out ``r^l`` makes every angular field
    regular at its atomic centre.
    """

    def __init__(self, channels: int = 8, scale_bohr: float = 5.0) -> None:
        super().__init__()
        if channels < 2:
            raise ValueError("radial moment basis needs at least two channels")
        self.channels = int(channels)
        self.scale_bohr = float(scale_bohr)
        generic = channels - 1
        centers = torch.linspace(0.1, 0.9, generic, dtype=torch.float64)
        width = 0.8 / max(generic - 1, 1)
        self.register_buffer("centers", centers)
        self.register_buffer(
            "inverse_width",
            torch.as_tensor((torch.log(torch.tensor(2.0)).sqrt() / width).item()),
        )
        element_scales = torch.full((119,), self.scale_bohr, dtype=torch.float64)
        # Fixed, conservative atom-size scales used only to distribute the
        # nonphysical RBFs over the bounded coordinate.  Channel zero and all
        # physical moment normalizations are independent of these values.
        for atomic_number, value in {
            1: 1.0,
            6: 1.5,
            7: 1.4,
            8: 1.3,
            9: 1.2,
        }.items():
            element_scales[atomic_number] = value
        self.register_buffer("element_scales_bohr", element_scales)

    def forward(
        self,
        radius_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if atomic_numbers is None:
            scale = torch.full_like(radius_bohr, self.scale_bohr)
        else:
            scale = self.element_scales_bohr[
                atomic_numbers.to(device=radius_bohr.device, dtype=torch.long)
            ].to(radius_bohr)
        scaled = radius_bohr / (radius_bohr + scale)
        generic = torch.exp(
            -(
                (scaled[..., None] - self.centers.to(scaled)) * self.inverse_width.to(scaled)
            ).square()
        )
        return torch.cat((torch.ones_like(radius_bohr)[..., None], generic), dim=-1)

    @staticmethod
    def physical_channel(degree: int) -> int:
        del degree
        return 0

    @staticmethod
    def physical_moment_scale(degree: int) -> float:
        del degree
        return 1.0


class ShellAugmentedRadialBasis(nn.Module):
    """Physical ``1,r,r^2`` moments plus exact radial-shell indicators.

    The learned quantile grid has fixed atom-major topology.  A point never
    changes its radial-shell identity as geometry changes, so these cardinal
    channels are differentiable constants on that topology.  They remove the
    severe conditioning and rank loss caused by fitting narrow inner shells
    with a small bank of broad Gaussian RBFs.
    """

    def __init__(
        self,
        shell_channels: int,
        scale_bohr: float = 5.0,
        angular_points: int = 50,
    ) -> None:
        super().__init__()
        if shell_channels < 1:
            raise ValueError("shell-cardinal radial basis needs a positive rank")
        if scale_bohr <= 0 or angular_points < 1:
            raise ValueError("invalid shell-cardinal radial basis configuration")
        self.shell_channels = int(shell_channels)
        self.channels = self.shell_channels + 3
        self.scale_bohr = float(scale_bohr)
        self.angular_points = int(angular_points)

    def forward(
        self,
        radius_bohr: torch.Tensor,
        shell_index: torch.Tensor,
    ) -> torch.Tensor:
        if radius_bohr.shape != shell_index.shape:
            raise ValueError("radius and shell-index shapes do not match")
        scaled = radius_bohr / self.scale_bohr
        cardinal = torch.nn.functional.one_hot(
            shell_index,
            num_classes=self.shell_channels,
        ).to(scaled)
        return torch.cat(
            (
                torch.ones_like(scaled)[..., None],
                scaled[..., None],
                scaled.square()[..., None],
                cardinal,
            ),
            dim=-1,
        )

    @staticmethod
    def physical_channel(degree: int) -> int:
        return int(degree)

    def physical_moment_scale(self, degree: int) -> float:
        return self.scale_bohr**degree


class GaussianAuxiliaryRadialBasis(nn.Module):
    """Normalized Gaussian solid-harmonic density probes.

    Channel ``k`` at angular degree ``l`` is

    ``N_kl r^l exp(-alpha_k r^2) Y_lm``.

    These are localized auxiliary *density* functions, unlike the physical
    ``1,r,r^2`` moment probes in :class:`RadialMomentBasis`.  Their overlap
    and short-range Coulomb metrics are evaluated analytically in FP64.
    """

    def __init__(
        self,
        channels: int,
        maximum_degree: int,
        *,
        minimum_exponent_bohr2: float,
        maximum_exponent_bohr2: float,
        omega_bohr_inverse: float,
    ) -> None:
        super().__init__()
        if channels < 1 or maximum_degree < 0:
            raise ValueError("invalid Gaussian auxiliary basis dimensions")
        if (
            minimum_exponent_bohr2 <= 0
            or maximum_exponent_bohr2 <= minimum_exponent_bohr2
            or omega_bohr_inverse <= 0
        ):
            raise ValueError("invalid Gaussian auxiliary radial scales")
        self.channels = int(channels)
        self.maximum_degree = int(maximum_degree)
        self.register_buffer(
            "omega_bohr_inverse",
            torch.as_tensor(omega_bohr_inverse, dtype=torch.float64),
        )
        exponents = torch.logspace(
            torch.log10(torch.as_tensor(minimum_exponent_bohr2)).item(),
            torch.log10(torch.as_tensor(maximum_exponent_bohr2)).item(),
            self.channels,
            dtype=torch.float64,
        )
        self.register_buffer("exponents_bohr2", exponents)
        self._normalization_names: list[str] = []
        self._overlap_names: list[str] = []
        self._coulomb_names: list[str] = []
        self._projected_names: list[str] = []
        self._constrained_map_names: list[str] = []
        self._moment_map_names: list[str] = []
        self._physical_moment_names: list[str] = []
        self._inverse_overlap_names: list[str] = []
        self._coulomb_constrained_map_names: list[str] = []
        self._coulomb_moment_map_names: list[str] = []
        self._inverse_coulomb_names: list[str] = []
        for degree in range(self.maximum_degree + 1):
            overlap, coulomb, normalization = self._analytic_metrics(
                exponents,
                degree,
                omega_bohr_inverse,
            )
            inverse_overlap = torch.linalg.inv(overlap)
            inverse_coulomb = torch.linalg.inv(coulomb)
            projected = inverse_overlap @ coulomb @ inverse_overlap
            projected = 0.5 * (projected + projected.T)
            pi = torch.as_tensor(torch.pi, dtype=exponents.dtype)
            angular_norm = 4.0 * pi / float(2 * degree + 1)
            degree_tensor = torch.as_tensor(float(degree), dtype=exponents.dtype)
            physical_moment = (
                normalization
                * 0.5
                * angular_norm
                * torch.exp(torch.lgamma(degree_tensor + 1.5))
                / exponents.pow(degree + 1.5)
            )
            overlap_moment = inverse_overlap @ physical_moment
            moment_norm = torch.dot(physical_moment, overlap_moment)
            constrained_map = (
                inverse_overlap - torch.outer(overlap_moment, overlap_moment) / moment_norm
            )
            moment_map = overlap_moment / moment_norm
            coulomb_moment = inverse_coulomb @ physical_moment
            coulomb_moment_norm = torch.dot(physical_moment, coulomb_moment)
            coulomb_constrained_map = (
                inverse_coulomb - torch.outer(coulomb_moment, coulomb_moment) / coulomb_moment_norm
            )
            coulomb_moment_map = coulomb_moment / coulomb_moment_norm
            # Enforce p^T A=0 and p^T b=1 explicitly on the best-conditioned
            # coefficient row.  The diffuse high-l moment vector spans many
            # orders of magnitude, so the algebraically exact projector above
            # otherwise loses avoidable FP64 digits during assembly.
            anchor = int(torch.argmax(torch.abs(physical_moment)))
            for _ in range(2):
                constrained_map[anchor] = (
                    constrained_map[anchor]
                    - (physical_moment @ constrained_map) / physical_moment[anchor]
                )
                moment_map[anchor] = (
                    moment_map[anchor]
                    + (1.0 - torch.dot(physical_moment, moment_map)) / physical_moment[anchor]
                )
                coulomb_constrained_map[anchor] = (
                    coulomb_constrained_map[anchor]
                    - (physical_moment @ coulomb_constrained_map) / physical_moment[anchor]
                )
                coulomb_moment_map[anchor] = (
                    coulomb_moment_map[anchor]
                    + (1.0 - torch.dot(physical_moment, coulomb_moment_map))
                    / physical_moment[anchor]
                )
            names = (
                f"normalization_{degree}",
                f"overlap_metric_{degree}",
                f"erfc_coulomb_metric_{degree}",
                f"projected_erfc_metric_{degree}",
                f"constrained_reconstruction_map_{degree}",
                f"physical_moment_map_{degree}",
                f"physical_moment_vector_{degree}",
                f"inverse_overlap_metric_{degree}",
                f"coulomb_constrained_reconstruction_map_{degree}",
                f"coulomb_physical_moment_map_{degree}",
                f"inverse_erfc_coulomb_metric_{degree}",
            )
            for name, value in zip(
                names,
                (
                    normalization,
                    overlap,
                    coulomb,
                    projected,
                    constrained_map,
                    moment_map,
                    physical_moment,
                    inverse_overlap,
                    coulomb_constrained_map,
                    coulomb_moment_map,
                    inverse_coulomb,
                ),
                strict=True,
            ):
                self.register_buffer(name, value)
            self._normalization_names.append(names[0])
            self._overlap_names.append(names[1])
            self._coulomb_names.append(names[2])
            self._projected_names.append(names[3])
            self._constrained_map_names.append(names[4])
            self._moment_map_names.append(names[5])
            self._physical_moment_names.append(names[6])
            self._inverse_overlap_names.append(names[7])
            self._coulomb_constrained_map_names.append(names[8])
            self._coulomb_moment_map_names.append(names[9])
            self._inverse_coulomb_names.append(names[10])

    @staticmethod
    def _analytic_metrics(
        exponents: torch.Tensor,
        degree: int,
        omega_bohr_inverse: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return normalized overlap, erfc Coulomb metric and normalization."""

        dtype = exponents.dtype
        device = exponents.device
        pi = torch.as_tensor(torch.pi, dtype=dtype, device=device)
        degree_tensor = torch.as_tensor(float(degree), dtype=dtype, device=device)
        angular_norm = 4.0 * pi / float(2 * degree + 1)
        gamma_overlap = torch.exp(torch.lgamma(degree_tensor + 1.5))
        exponent_sum = exponents[:, None] + exponents[None, :]
        raw_overlap = 0.5 * angular_norm * gamma_overlap / exponent_sum.pow(degree + 1.5)
        normalization = torch.diagonal(raw_overlap).rsqrt()
        overlap = normalization[:, None] * raw_overlap * normalization[None, :]

        # Fourier transform of the normalized Gaussian solid harmonics.  The
        # sqrt(angular_norm) converts e3nn's ``normalization='norm'`` real
        # harmonics to the unit-integral convention used by the closed form.
        transform_scale = (
            normalization
            * torch.sqrt(angular_norm)
            * (pi / exponents).pow(1.5)
            * (0.5 / exponents).pow(degree)
        )
        reciprocal_width = 0.25 / exponents[:, None] + 0.25 / exponents[None, :]
        range_width = 1.0 / (4.0 * omega_bohr_inverse**2)
        power = degree + 0.5
        gamma_coulomb = torch.exp(torch.lgamma(degree_tensor + 0.5))
        coulomb = (
            transform_scale[:, None]
            * transform_scale[None, :]
            * gamma_coulomb
            / (4.0 * pi.square())
            * (reciprocal_width.pow(-power) - (reciprocal_width + range_width).pow(-power))
        )
        return overlap, coulomb, normalization

    def degree_radial(
        self,
        radius_bohr: torch.Tensor,
        degree: int,
    ) -> torch.Tensor:
        if not 0 <= degree <= self.maximum_degree:
            raise ValueError("Gaussian auxiliary degree is out of range")
        gaussian = torch.exp(
            -radius_bohr[..., None].square() * self.exponents_bohr2.to(radius_bohr)
        )
        return (
            gaussian
            * radius_bohr[..., None].pow(degree)
            * getattr(self, self._normalization_names[degree]).to(radius_bohr)
        )

    @staticmethod
    def _full_coulomb_potential_radial(
        radius_bohr: torch.Tensor,
        exponents_bohr2: torch.Tensor,
        normalization: torch.Tensor,
        degree: int,
    ) -> torch.Tensor:
        """Potential radial part of normalized Gaussian solid harmonics.

        The recurrence evaluates the lower half-integer incomplete gamma with
        ordinary ``erf``/``exp`` operations.  Unlike ``torch.special.gammainc``,
        this path has composable higher derivatives for force-loss training.
        """

        radius = radius_bohr[..., None].to(torch.float64).clamp_min(1.0e-14)
        exponent = exponents_bohr2.to(radius)
        scaled = exponent.sqrt() * radius
        argument = scaled.square()
        # Direct half-integer recurrences catastrophically cancel on tight
        # core-grid radii, after which division by ``r**(l+1)`` magnifies the
        # roundoff.  Use the convergent lower-gamma series in that regime.
        small = argument < 0.25
        power = degree + 1.5
        series = torch.full_like(argument, 1.0 / power)
        term = series
        for order in range(1, 20):
            term = term * (-argument / float(order) * (power + order - 1.0) / (power + order))
            series = series + term
        inner_over_radius_small = 0.5 * radius.pow(degree + 2) * series

        # Keep the unselected recurrence branch finite as well; this matters
        # for composable reverse-over-reverse force derivatives.
        safe_radius = torch.where(small, torch.sqrt(0.25 / exponent), radius)
        safe_scaled = exponent.sqrt() * safe_radius
        safe_argument = safe_scaled.square()
        lower_gamma = torch.sqrt(torch.as_tensor(torch.pi, dtype=radius.dtype)) * torch.erf(
            safe_scaled
        )
        safe_exponential = torch.exp(-safe_argument)
        for order in range(degree + 1):
            half_order = order + 0.5
            lower_gamma = (
                half_order * lower_gamma - safe_argument.pow(half_order) * safe_exponential
            )
        inner = 0.5 * exponent.pow(-power) * lower_gamma
        inner_over_radius = torch.where(
            small,
            inner_over_radius_small,
            inner / safe_radius.pow(degree + 1),
        )
        exponential = torch.exp(-argument)
        outer = 0.5 * exponent.reciprocal() * exponential
        angular_norm = 4.0 * torch.pi / float(2 * degree + 1)
        return (
            normalization.to(radius)
            * angular_norm
            * (inner_over_radius + radius.pow(degree) * outer)
        )

    def degree_erfc_potential_radial(
        self,
        radius_bohr: torch.Tensor,
        degree: int,
    ) -> torch.Tensor:
        """Short-range Coulomb potentials of the auxiliary density fields."""

        if not 0 <= degree <= self.maximum_degree:
            raise ValueError("Gaussian auxiliary degree is out of range")
        exponent = self.exponents_bohr2.to(torch.float64)
        normalization = getattr(self, self._normalization_names[degree]).to(torch.float64)
        full = self._full_coulomb_potential_radial(
            radius_bohr,
            exponent,
            normalization,
            degree,
        )
        omega2 = self.omega_bohr_inverse.to(torch.float64).square()
        broadened = exponent * omega2 / (exponent + omega2)
        amplitude = (broadened / exponent).pow(degree + 1.5)
        long_range = self._full_coulomb_potential_radial(
            radius_bohr,
            broadened,
            normalization * amplitude,
            degree,
        )
        return (full - long_range).to(radius_bohr)

    def projected_erfc_metric(self, degree: int) -> torch.Tensor:
        return getattr(self, self._projected_names[degree])

    def erfc_coulomb_metric(self, degree: int) -> torch.Tensor:
        return getattr(self, self._coulomb_names[degree])

    def constrained_reconstruction_map(self, degree: int) -> torch.Tensor:
        return getattr(self, self._constrained_map_names[degree])

    def physical_moment_map(self, degree: int) -> torch.Tensor:
        return getattr(self, self._moment_map_names[degree])

    def coulomb_constrained_reconstruction_map(self, degree: int) -> torch.Tensor:
        return getattr(self, self._coulomb_constrained_map_names[degree])

    def coulomb_physical_moment_map(self, degree: int) -> torch.Tensor:
        return getattr(self, self._coulomb_moment_map_names[degree])

    def inverse_erfc_coulomb_metric(self, degree: int) -> torch.Tensor:
        return getattr(self, self._inverse_coulomb_names[degree])

    def physical_moment_vector(self, degree: int) -> torch.Tensor:
        return getattr(self, self._physical_moment_names[degree])

    def inverse_overlap_metric(self, degree: int) -> torch.Tensor:
        return getattr(self, self._inverse_overlap_names[degree])

    def constrained_coefficients(
        self,
        feature: torch.Tensor,
        physical_moment: torch.Tensor,
        degree: int,
        *,
        metric: str = "overlap",
    ) -> torch.Tensor:
        """Stable FP64 moment-constrained reconstruction coefficients."""

        working_feature = feature.to(torch.float64)
        working_moment = physical_moment.to(torch.float64)
        if metric == "overlap":
            reconstruction = self.constrained_reconstruction_map(degree).to(working_feature)
            moment_map = self.physical_moment_map(degree).to(working_feature)
        elif metric == "coulomb":
            reconstruction = self.coulomb_constrained_reconstruction_map(degree).to(working_feature)
            moment_map = self.coulomb_physical_moment_map(degree).to(working_feature)
        else:
            raise ValueError(f"unknown Gaussian reconstruction metric {metric!r}")
        return (
            torch.einsum("kr,...rm->...km", reconstruction, working_feature)
            + moment_map[..., None] * working_moment[..., None, :]
        )

    def scalar_pair_erfc_metric(self, distance_bohr: torch.Tensor) -> torch.Tensor:
        """Two-centre ``l=0`` Gaussian erfc Coulomb metric."""

        distance = distance_bohr.to(torch.float64).clamp_min(1.0e-10)
        exponents = self.exponents_bohr2.to(distance)
        normalization = getattr(self, self._normalization_names[0]).to(distance)
        pi = torch.as_tensor(torch.pi, dtype=torch.float64)
        total_charge = normalization * (pi / exponents).pow(1.5)
        reciprocal_width = 0.25 / exponents[:, None] + 0.25 / exponents[None, :]
        omega = self.omega_bohr_inverse.to(distance)
        range_width = 1.0 / (4.0 * omega.square())
        full_argument = distance[..., None, None] / (2.0 * torch.sqrt(reciprocal_width))
        long_argument = distance[..., None, None] / (
            2.0 * torch.sqrt(reciprocal_width + range_width)
        )
        return (
            total_charge[None, None, :]
            * total_charge[None, :, None]
            * (torch.erf(full_argument) - torch.erf(long_argument))
            / distance[..., None, None]
        )


class AnalyticErfcGaussianPairInteraction(nn.Module):
    """Exact two-centre erfc interaction of Gaussian density fields.

    The radial Gaussian fields are represented in e3nn's real-harmonic
    convention in the learned-J model.  The existing compact-NAO
    Fourier--Bessel authority uses PySCF-normalized real harmonics.  Fixed
    orthogonal changes of basis connect the two conventions; the actual
    two-centre operator is tabulated in a body frame and rotated by the live
    atom-pair displacement, so both radial and angular nuclear derivatives
    remain exact derivatives of the same Hermite interpolant used in the
    primal energy.

    Tables are deterministic consequences of the Gaussian exponents and are
    therefore nonpersistent buffers.  They add no checkpoint state and are
    regenerated only when a model using the physical pair baseline is built.
    """

    def __init__(
        self,
        radial: GaussianAuxiliaryRadialBasis,
        *,
        maximum_degree: int,
        maximum_radius_bohr: float,
        table_spacing_bohr: float = 0.1,
        kernel_part: str = "short",
    ) -> None:
        super().__init__()
        if not 0 <= maximum_degree <= radial.maximum_degree:
            raise ValueError("Gaussian pair rank exceeds its radial basis")
        if maximum_radius_bohr <= 0 or table_spacing_bohr <= 0:
            raise ValueError("Gaussian pair table scales must be positive")
        self.maximum_degree = int(maximum_degree)
        self.maximum_radius_bohr = float(maximum_radius_bohr)
        self.table_spacing_bohr = float(table_spacing_bohr)
        if kernel_part not in ("short", "full"):
            raise ValueError("Gaussian pair kernel must be 'short' or 'full'")
        self.kernel_part = kernel_part
        self.channels = radial.channels
        self._table_names: dict[tuple[int, int], str] = {}
        self._rotation_names: list[str] = []
        cache_text = os.environ.get("MLES_GAUSSIAN_ERFC_TABLE_CACHE", "")
        cache_path = Path(cache_text) if cache_text else None
        metadata = {
            "schema": 1,
            "channels": self.channels,
            "maximum_degree": self.maximum_degree,
            "maximum_radius_bohr": self.maximum_radius_bohr,
            "table_spacing_bohr": self.table_spacing_bohr,
            "exponents_bohr2": radial.exponents_bohr2.tolist(),
            "omega_bohr_inverse": float(radial.omega_bohr_inverse),
            "kernel_part": self.kernel_part,
        }
        cached_tables = None
        if cache_path is not None and cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            cached_metadata = dict(payload.get("metadata", {}))
            cached_metadata.setdefault("kernel_part", "short")
            if cached_metadata != metadata:
                raise RuntimeError(f"Gaussian erfc table cache metadata mismatch: {cache_path}")
            cached_tables = payload["tables"]

        # The minimum exponent controls the real-space support while the
        # maximum exponent controls reciprocal-space bandwidth.  These
        # dimensionless factors leave Gaussian tails and Fourier tails below
        # the precision needed by the FP32 learned controller.
        minimum_exponent = float(radial.exponents_bohr2.min())
        maximum_exponent = float(radial.exponents_bohr2.max())
        radial_cutoff = 6.5 / minimum_exponent**0.5
        radial_spacing = 0.04 / maximum_exponent**0.5
        radial_samples = int(torch.ceil(torch.as_tensor(radial_cutoff / radial_spacing)))
        radius = torch.arange(radial_samples + 1, dtype=torch.float64) * radial_spacing
        maximum_wave_number = 12.25 * maximum_exponent**0.5
        maximum_wave_numbers = (
            0.67 * maximum_wave_number,
            maximum_wave_number,
        )
        ewald_radius = 1.0 / float(radial.omega_bohr_inverse)

        shells = []
        offset = 0
        for degree in range(self.maximum_degree + 1):
            scale = ((2 * degree + 1) / (4.0 * torch.pi)) ** 0.5
            radial_density = radial.degree_radial(radius, degree) / scale
            shell = compile_compact_multipole_shell(
                atom=0,
                angular=degree,
                radial_density=radial_density,
                spacing=radial_spacing,
                auxiliary_start=offset,
            )
            shells.append(shell)
            offset = shell.auxiliary_stop

            # Fit the constant convention map on a deterministic spherical
            # design.  If E and P denote e3nn and PySCF harmonics, P=s E O;
            # normalized Gaussian density functions obey chi_P=chi_E O.
            index = torch.arange(1, 4 * (2 * degree + 1) + 1, dtype=torch.float64)
            golden = (1.0 + 5.0**0.5) / 2.0
            z = 1.0 - 2.0 * (index - 0.5) / len(index)
            angle = 2.0 * torch.pi * index / golden
            design = torch.stack(
                (
                    torch.sqrt(1.0 - z.square()) * torch.cos(angle),
                    torch.sqrt(1.0 - z.square()) * torch.sin(angle),
                    z,
                ),
                dim=-1,
            )
            e3nn_harmonic = o3.spherical_harmonics(
                degree,
                design,
                normalize=True,
                normalization="norm",
            )
            pyscf_harmonic = real_spherical_harmonics(degree, design)
            convention = torch.linalg.lstsq(e3nn_harmonic, pyscf_harmonic).solution / scale
            if not torch.allclose(
                e3nn_harmonic @ (scale * convention),
                pyscf_harmonic,
                atol=2.0e-12,
                rtol=2.0e-12,
            ):
                raise RuntimeError("failed to resolve real-harmonic convention")
            name = f"e3nn_to_pyscf_rotation_{degree}"
            self.register_buffer(name, convention, persistent=False)
            self._rotation_names.append(name)

        for left_degree in range(self.maximum_degree + 1):
            for right_degree in range(left_degree, self.maximum_degree + 1):
                name = f"pair_table_{left_degree}_{right_degree}"
                if cached_tables is None:
                    common = dict(
                        spacing=self.table_spacing_bohr,
                        maximum_radius=self.maximum_radius_bohr,
                        maximum_wave_numbers=maximum_wave_numbers,
                        segment_width=2.0,
                        segment_order=24,
                        relative_tolerance=5.0e-3,
                        absolute_tolerance=1.0e-8,
                    )
                    if self.kernel_part == "short":
                        table, reports = generate_ewald_short_range_pair_table(
                            shells[left_degree],
                            shells[right_degree],
                            ewald_radius=ewald_radius,
                            enforce_zero_tail=False,
                            **common,
                        )
                    else:
                        table, reports = generate_adaptive_body_frame_pair_table(
                            shells[left_degree],
                            shells[right_degree],
                            **common,
                        )
                    if not all(report["qualified"] for report in reports):
                        raise RuntimeError("Gaussian erfc pair table failed reciprocal convergence")
                    coefficients = table.coefficients.contiguous()
                else:
                    coefficients = cached_tables[name]
                self.register_buffer(
                    name,
                    coefficients,
                    persistent=False,
                )
                self._table_names[(left_degree, right_degree)] = name
        if cache_path is not None and cached_tables is None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "metadata": metadata,
                    "tables": {
                        name: getattr(self, name).cpu() for name in self._table_names.values()
                    },
                },
                cache_path,
            )

    def _table(self, left_degree: int, right_degree: int) -> tuple[CompactCoulombPairTable, bool]:
        reverse = left_degree > right_degree
        pair = (right_degree, left_degree) if reverse else (left_degree, right_degree)
        coefficients = getattr(self, self._table_names[pair])
        return (
            CompactCoulombPairTable(
                angular_i=pair[0],
                angular_j=pair[1],
                radial_i=self.channels,
                radial_j=self.channels,
                spacing=self.table_spacing_bohr,
                maximum_radius=self.maximum_radius_bohr,
                coefficients=coefficients,
            ),
            reverse,
        )

    def _to_pyscf(self, coefficient: torch.Tensor, degree: int) -> torch.Tensor:
        convention = getattr(self, self._rotation_names[degree]).to(coefficient)
        return torch.einsum("pm,...km->...kp", convention.mT, coefficient)

    def _from_pyscf_adjoint(self, adjoint: torch.Tensor, degree: int) -> torch.Tensor:
        convention = getattr(self, self._rotation_names[degree]).to(adjoint)
        return torch.einsum("mp,...kp->...km", convention, adjoint)

    def forward(
        self,
        coefficients: tuple[torch.Tensor, ...],
        positions: torch.Tensor,
        *,
        scale: float,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Return pair energy and coefficient-space adjoints."""

        if len(coefficients) < self.maximum_degree + 1:
            raise ValueError("Gaussian coefficient tuple is too short")
        batch, atoms = positions.shape[:2]
        energy = positions.new_zeros(batch, dtype=torch.float64)
        adjoints = [torch.zeros_like(value) for value in coefficients]
        if scale == 0 or atoms < 2:
            return energy, tuple(adjoints)
        first, second = torch.triu_indices(atoms, atoms, offset=1, device=positions.device)
        displacement = positions[:, second] - positions[:, first]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        cutoff = _c2_pair_cutoff(distance, self.maximum_radius_bohr).to(torch.float64)
        pyscf_coefficients = tuple(
            self._to_pyscf(coefficients[degree], degree)
            for degree in range(self.maximum_degree + 1)
        )
        pyscf_adjoints = [torch.zeros_like(value) for value in pyscf_coefficients]
        for left_degree in range(self.maximum_degree + 1):
            left = pyscf_coefficients[left_degree]
            for right_degree in range(self.maximum_degree + 1):
                right = pyscf_coefficients[right_degree]
                table, reverse = self._table(left_degree, right_degree)
                block, _radial_derivative = evaluate_compact_coulomb_pair_table(
                    table,
                    -displacement if reverse else displacement,
                )
                if reverse:
                    block = block.mT
                block = block.reshape(
                    batch,
                    len(first),
                    self.channels,
                    2 * left_degree + 1,
                    self.channels,
                    2 * right_degree + 1,
                )
                pair_adjoint = (
                    scale
                    * cutoff[..., None, None]
                    * torch.einsum(
                        "bpimjn,bpjn->bpim",
                        block,
                        right[:, second],
                    )
                )
                energy = energy + torch.sum(
                    left[:, first] * pair_adjoint,
                    dim=(-1, -2, -3),
                )
                pyscf_adjoints[left_degree] = pyscf_adjoints[left_degree].index_add(
                    1, first, pair_adjoint
                )
                reverse_adjoint = (
                    scale
                    * cutoff[..., None, None]
                    * torch.einsum(
                        "bpimjn,bpim->bpjn",
                        block,
                        left[:, first],
                    )
                )
                pyscf_adjoints[right_degree] = pyscf_adjoints[right_degree].index_add(
                    1, second, reverse_adjoint
                )
        for degree in range(self.maximum_degree + 1):
            adjoints[degree] = self._from_pyscf_adjoint(pyscf_adjoints[degree], degree)
        return energy, tuple(adjoints)


class AnalyticErfcFieldSelfEnergy(nn.Module):
    """Exact same-centre erfc energy of projected Gaussian density fields."""

    def __init__(
        self,
        atomic_numbers: torch.Tensor,
        *,
        channels: int = 6,
        maximum_degree: int = 4,
        minimum_exponent_bohr2: float = 0.015,
        maximum_exponent_bohr2: float = 96.0,
        omega_bohr_inverse: float = 2.0**-0.5,
        pair_maximum_degree: int = -1,
        pair_cutoff_bohr: float = 10.0,
        pair_table_spacing_bohr: float = 0.1,
        pair_kernel_part: str = "short",
        reconstruction_residual_scale: float = 0.0,
        reconstruction_metric: str = "overlap",
    ) -> None:
        super().__init__()
        self.radial = GaussianAuxiliaryRadialBasis(
            channels,
            maximum_degree,
            minimum_exponent_bohr2=minimum_exponent_bohr2,
            maximum_exponent_bohr2=maximum_exponent_bohr2,
            omega_bohr_inverse=omega_bohr_inverse,
        )
        if reconstruction_metric not in ("overlap", "coulomb"):
            raise ValueError("Gaussian reconstruction metric must be 'overlap' or 'coulomb'")
        self.reconstruction_metric = reconstruction_metric
        self.pool = DensityIrrepPool(
            self.radial,
            maximum_degree=maximum_degree,
            atomic_numbers=atomic_numbers,
            gaussian_probe=("density" if reconstruction_metric == "overlap" else "erfc-potential"),
        )
        if reconstruction_residual_scale < 0:
            raise ValueError("analytic reconstruction scale cannot be negative")
        self.reconstruction_residual_scale = float(reconstruction_residual_scale)
        self.register_buffer(
            "atomic_numbers",
            torch.as_tensor(atomic_numbers, dtype=torch.long),
        )
        self.reconstruction_residual = nn.Parameter(
            torch.zeros(119, maximum_degree + 1, channels, channels)
        )
        self.moment_reconstruction_residual = nn.Parameter(
            torch.zeros(119, maximum_degree + 1, channels)
        )
        self._null_projector_names: list[str] = []
        for degree in range(maximum_degree + 1):
            moment = self.radial.physical_moment_vector(degree)
            projector = torch.eye(channels, dtype=moment.dtype) - torch.outer(
                moment, moment
            ) / torch.dot(moment, moment)
            name = f"moment_null_projector_{degree}"
            self.register_buffer(name, projector)
            self._null_projector_names.append(name)
        self.pair = (
            AnalyticErfcGaussianPairInteraction(
                self.radial,
                maximum_degree=pair_maximum_degree,
                maximum_radius_bohr=pair_cutoff_bohr,
                table_spacing_bohr=pair_table_spacing_bohr,
                kernel_part=pair_kernel_part,
            )
            if pair_maximum_degree >= 0
            else None
        )

    def forward(
        self,
        density: torch.Tensor,
        prepared: PreparedGridBatch,
        physical_moments: tuple[torch.Tensor, ...] | None = None,
        *,
        self_scale: float = 1.0,
        pair_l0_scale: float = 0.0,
        pair_scale: float = 0.0,
        pair_cutoff_bohr: float = 10.0,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, ...],
    ]:
        batch, points = density.shape
        pooled, point_basis, lengths = self.pool(density, prepared)
        coefficients = []
        for degree, feature in enumerate(pooled):
            if self.reconstruction_metric == "coulomb":
                coefficient = torch.einsum(
                    "kr,barm->bakm",
                    self.radial.inverse_erfc_coulomb_metric(degree).to(torch.float64),
                    feature.to(torch.float64),
                )
                if self.reconstruction_residual_scale != 0:
                    residual = self.reconstruction_residual[self.atomic_numbers, degree].to(feature)
                    coefficient = coefficient + self.reconstruction_residual_scale * torch.einsum(
                        "akj,bajm->bakm", residual, feature
                    ).to(coefficient)
            elif physical_moments is None:
                coefficient = torch.einsum(
                    "kr,barm->bakm",
                    self.radial.inverse_overlap_metric(degree).to(torch.float64),
                    feature.to(torch.float64),
                )
            else:
                coefficient = self.radial.constrained_coefficients(
                    feature,
                    physical_moments[degree],
                    degree,
                    metric=self.reconstruction_metric,
                )
                if self.reconstruction_residual_scale != 0:
                    residual = self.reconstruction_residual[self.atomic_numbers, degree].to(feature)
                    moment_residual = self.moment_reconstruction_residual[
                        self.atomic_numbers, degree
                    ].to(feature)
                    unconstrained = (
                        torch.einsum("akj,bajm->bakm", residual, feature)
                        + moment_residual[None, :, :, None] * physical_moments[degree][..., None, :]
                    )
                    projector = getattr(self, self._null_projector_names[degree]).to(unconstrained)
                    coefficient = coefficient + (
                        self.reconstruction_residual_scale
                        * torch.einsum("kr,barm->bakm", projector, unconstrained).to(coefficient)
                    )
            coefficients.append(coefficient)

        coefficient_adjoints = []
        self_energy = density.new_zeros(batch, dtype=torch.float64)
        for degree, coefficient in enumerate(coefficients):
            coulomb = self.radial.erfc_coulomb_metric(degree).to(coefficient)
            coefficient_adjoint = self_scale * torch.einsum("kr,barm->bakm", coulomb, coefficient)
            self_energy = self_energy + 0.5 * torch.sum(
                coefficient * coefficient_adjoint,
                dim=(-1, -2, -3),
            )
            coefficient_adjoints.append(coefficient_adjoint)

        pair_energy = density.new_zeros(batch, dtype=torch.float64)
        if pair_scale != 0:
            if self.pair is None:
                raise RuntimeError("full analytic pair operator was not compiled")
            pair_energy, full_pair_adjoints = self.pair(
                tuple(coefficients), prepared.positions, scale=pair_scale
            )
            coefficient_adjoints = [
                self_adjoint + pair_adjoint
                for self_adjoint, pair_adjoint in zip(
                    coefficient_adjoints, full_pair_adjoints, strict=True
                )
            ]
        atoms = prepared.positions.shape[1]
        if pair_l0_scale != 0 and atoms > 1:
            first, second = torch.triu_indices(
                atoms,
                atoms,
                offset=1,
                device=prepared.positions.device,
            )
            distance = torch.linalg.vector_norm(
                prepared.positions[:, first] - prepared.positions[:, second],
                dim=-1,
            )
            cutoff = _c2_pair_cutoff(distance, pair_cutoff_bohr).to(torch.float64)
            pair_metric = (
                pair_l0_scale
                * cutoff[..., None, None]
                * self.radial.scalar_pair_erfc_metric(distance)
            )
            scalar_coefficients = coefficients[0][..., 0]
            pair_adjoint = torch.einsum(
                "bpkr,bpr->bpk",
                pair_metric,
                scalar_coefficients[:, second],
            )
            pair_energy = torch.sum(
                scalar_coefficients[:, first] * pair_adjoint,
                dim=(-1, -2),
            )
            scalar_adjoint = coefficient_adjoints[0][..., 0]
            scalar_adjoint = scalar_adjoint.index_add(1, first, pair_adjoint)
            scalar_adjoint = scalar_adjoint.index_add(
                1,
                second,
                torch.einsum(
                    "bpkr,bpk->bpr",
                    pair_metric,
                    scalar_coefficients[:, first],
                ),
            )
            coefficient_adjoints[0] = coefficient_adjoints[0].clone()
            coefficient_adjoints[0][..., 0] = scalar_adjoint

        adjoints = []
        moment_adjoints = []
        for degree, (feature, coefficient_adjoint) in enumerate(
            zip(pooled, coefficient_adjoints, strict=True)
        ):
            if self.reconstruction_metric == "coulomb":
                adjoint = torch.einsum(
                    "rk,barm->bakm",
                    self.radial.inverse_erfc_coulomb_metric(degree).to(coefficient_adjoint),
                    coefficient_adjoint,
                )
                if self.reconstruction_residual_scale != 0:
                    residual = self.reconstruction_residual[self.atomic_numbers, degree].to(
                        coefficient_adjoint
                    )
                    adjoint = adjoint + self.reconstruction_residual_scale * torch.einsum(
                        "akj,bakm->bajm", residual, coefficient_adjoint
                    )
                adjoint = adjoint.to(feature)
                moment_adjoint = feature.new_zeros(*feature.shape[:2], feature.shape[-1])
            elif physical_moments is None:
                adjoint = torch.einsum(
                    "rk,barm->bakm",
                    self.radial.inverse_overlap_metric(degree).to(coefficient_adjoint),
                    coefficient_adjoint,
                )
                moment_adjoint = feature.new_zeros(*feature.shape[:2], feature.shape[-1])
            else:
                if self.reconstruction_metric == "overlap":
                    reconstruction = self.radial.constrained_reconstruction_map(degree).to(
                        coefficient_adjoint
                    )
                    moment_map = self.radial.physical_moment_map(degree).to(coefficient_adjoint)
                else:
                    reconstruction = self.radial.coulomb_constrained_reconstruction_map(degree).to(
                        coefficient_adjoint
                    )
                    moment_map = self.radial.coulomb_physical_moment_map(degree).to(
                        coefficient_adjoint
                    )
                moment_adjoint_64 = torch.einsum("k,bakm->bam", moment_map, coefficient_adjoint)
                adjoint = torch.einsum("rk,barm->bakm", reconstruction, coefficient_adjoint)
                if self.reconstruction_residual_scale != 0:
                    projector = getattr(self, self._null_projector_names[degree]).to(
                        coefficient_adjoint
                    )
                    null_adjoint = torch.einsum("kr,bakm->barm", projector, coefficient_adjoint)
                    residual = self.reconstruction_residual[self.atomic_numbers, degree].to(
                        null_adjoint
                    )
                    moment_residual = self.moment_reconstruction_residual[
                        self.atomic_numbers, degree
                    ].to(null_adjoint)
                    adjoint = adjoint + self.reconstruction_residual_scale * torch.einsum(
                        "akj,bakm->bajm", residual, null_adjoint
                    )
                    moment_adjoint_64 = moment_adjoint_64 + (
                        self.reconstruction_residual_scale
                        * torch.einsum("ak,bakm->bam", moment_residual, null_adjoint)
                    )
                adjoint = adjoint.to(feature)
                moment_adjoint = moment_adjoint_64.to(physical_moments[degree])
            adjoints.append(adjoint)
            moment_adjoints.append(moment_adjoint)
        potential = self.pool.backproject(
            tuple(adjoints),
            point_basis,
            lengths,
            batch=batch,
            points=points,
        )
        return self_energy, pair_energy, potential, tuple(moment_adjoints)


class DensityIrrepPool(nn.Module):
    """One atom-major density compression and its exact transpose."""

    def __init__(
        self,
        radial: RadialMomentBasis,
        maximum_degree: int = 2,
        atomic_numbers: torch.Tensor | None = None,
        gaussian_probe: str = "density",
    ) -> None:
        super().__init__()
        self.radial = radial
        self.maximum_degree = int(maximum_degree)
        if self.maximum_degree < 0:
            raise ValueError("density maximum degree must be nonnegative")
        numbers = (
            torch.empty(0, dtype=torch.long)
            if atomic_numbers is None
            else torch.as_tensor(atomic_numbers, dtype=torch.long)
        )
        self.register_buffer("atomic_numbers", numbers)
        if gaussian_probe not in ("density", "erfc-potential"):
            raise ValueError("unknown Gaussian density-pooling probe")
        self.gaussian_probe = gaussian_probe

    @staticmethod
    def _lengths(prepared: PreparedGridBatch, batch: int) -> torch.Tensor:
        lengths = prepared.atomic_grid_sizes
        if lengths.ndim != 1:
            lengths = lengths.reshape(-1)
        atoms = int(prepared.positions.shape[1])
        if lengths.numel() == atoms:
            lengths = lengths.repeat(batch)
        if lengths.numel() != batch * atoms:
            raise ValueError("atomic grid sizes do not match the molecular batch")
        return lengths.to(device=prepared.coordinates.device, dtype=torch.long)

    def point_basis(
        self,
        prepared: PreparedGridBatch,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        batch, points = prepared.coordinates.shape[:2]
        atoms = prepared.positions.shape[1]
        lengths = self._lengths(prepared, batch)
        owners = torch.repeat_interleave(
            torch.arange(batch * atoms, device=prepared.coordinates.device),
            lengths,
        )
        flat_coordinates = prepared.coordinates.reshape(batch * points, 3)
        flat_centers = prepared.positions.reshape(batch * atoms, 3)
        relative = flat_coordinates - flat_centers[owners]
        radius = torch.linalg.vector_norm(relative, dim=-1).clamp_min(1.0e-12)
        direction = relative / radius[:, None]
        point_numbers = None
        if self.atomic_numbers.numel() != 0:
            if self.atomic_numbers.numel() != atoms:
                raise ValueError("radial-basis atomic numbers do not match atoms")
            point_numbers = self.atomic_numbers.repeat(batch)[owners]
        if isinstance(self.radial, ShellAugmentedRadialBasis):
            if bool(torch.any(lengths % self.radial.angular_points != 0)):
                raise ValueError("atomic grid size is not divisible by the angular point count")
            shell_counts = lengths // self.radial.angular_points
            if int(shell_counts.max()) > self.radial.shell_channels:
                raise ValueError("shell-cardinal basis has fewer channels than radial shells")
            segment_starts = torch.cumsum(lengths, dim=0) - lengths
            local_point = torch.arange(
                int(lengths.sum()), device=lengths.device
            ) - torch.repeat_interleave(segment_starts, lengths)
            shell_index = local_point % torch.repeat_interleave(shell_counts, lengths)
            radial = self.radial(radius, shell_index)
        elif isinstance(self.radial, GaussianAuxiliaryRadialBasis):
            radial = None
        else:
            radial = self.radial(radius, point_numbers)
        basis = []
        for degree in range(self.maximum_degree + 1):
            if isinstance(self.radial, GaussianAuxiliaryRadialBasis):
                degree_radial = (
                    self.radial.degree_radial(radius, degree)
                    if self.gaussian_probe == "density"
                    else self.radial.degree_erfc_potential_radial(radius, degree)
                )
            else:
                degree_radial = radial
            if isinstance(self.radial, RadialMomentBasis):
                degree_radial = degree_radial * radius[..., None].pow(degree)
            basis.append(
                degree_radial[..., None]
                * o3.spherical_harmonics(
                    degree,
                    direction,
                    normalize=True,
                    normalization="norm",
                )[:, None, :]
            )
        basis = tuple(basis)
        return basis, lengths

    def forward(
        self,
        density: torch.Tensor,
        prepared: PreparedGridBatch,
    ) -> tuple[
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...],
        torch.Tensor,
    ]:
        basis, lengths = self.point_basis(prepared)
        pooled = self.pool_from_point_basis(
            density,
            prepared,
            basis,
            lengths,
        )
        return pooled, basis, lengths

    @staticmethod
    def pool_from_point_basis(
        density: torch.Tensor,
        prepared: PreparedGridBatch,
        basis: tuple[torch.Tensor, ...],
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Pool a changing density through one fixed-geometry point basis."""

        batch, points = density.shape
        atoms = prepared.positions.shape[1]
        weights = prepared.grid_weights
        if weights.numel() == points:
            weights = weights.reshape(1, points).expand(batch, -1)
        else:
            weights = weights.reshape(batch, points)
        if int(lengths.numel()) == int(atoms):
            effective_lengths = lengths.repeat(batch)
        elif int(lengths.numel()) == int(batch * atoms):
            effective_lengths = lengths
        else:
            raise ValueError("density-feature lengths and atom batch disagree")
        weighted_density = (density * weights.to(density)).reshape(batch * points)
        pooled = []
        for value in basis:
            radial_angular = value.to(weighted_density)
            if int(radial_angular.shape[0]) == points and batch != 1:
                radial_angular = radial_angular.repeat(batch, 1, 1)
            if int(radial_angular.shape[0]) != batch * points:
                raise ValueError("point basis and density batch disagree")
            pooled.append(
                contiguous_segment_sum(
                    weighted_density[:, None, None] * radial_angular,
                    effective_lengths,
                ).reshape(batch, atoms, value.shape[-2], value.shape[-1])
            )
        return tuple(pooled)

    @staticmethod
    def backproject(
        feature_adjoint: tuple[torch.Tensor, ...],
        basis: tuple[torch.Tensor, ...],
        lengths: torch.Tensor,
        *,
        batch: int,
        points: int,
    ) -> torch.Tensor:
        flat = tuple(value.reshape(-1, *value.shape[-2:]) for value in feature_adjoint)
        expected_atoms = int(flat[0].shape[0])
        if int(lengths.numel()) == expected_atoms:
            effective_lengths = lengths
        elif int(lengths.numel()) * int(batch) == expected_atoms:
            effective_lengths = lengths.repeat(batch)
        else:
            raise ValueError("density-feature lengths and batch disagree")
        if (
            effective_lengths.is_cuda
            and torch.cuda.is_current_stream_capturing()
        ):
            segment_ends = torch.cumsum(effective_lengths, dim=0)
            point_owner = torch.searchsorted(
                segment_ends,
                torch.arange(
                    int(points * batch),
                    dtype=effective_lengths.dtype,
                    device=effective_lengths.device,
                ),
                right=True,
            )
        else:
            point_owner = None
        terms = []
        for adjoint, radial_angular in zip(flat, basis, strict=True):
            radial_angular = radial_angular.to(adjoint)
            if int(radial_angular.shape[0]) * int(batch) == int(points * batch):
                if int(radial_angular.shape[0]) == points and batch != 1:
                    radial_angular = radial_angular.repeat(batch, 1, 1)
            if int(radial_angular.shape[0]) != int(points * batch):
                raise ValueError("point basis and adjoint batch disagree")
            terms.append(
                torch.sum(
                    radial_angular
                    * (
                        adjoint.index_select(0, point_owner)
                        if point_owner is not None
                        else torch.repeat_interleave(
                            adjoint, effective_lengths, dim=0
                        )
                    ),
                    dim=(-2, -1),
                )
            )
        potential = sum(terms)
        return potential.reshape(batch, points)


class LinearDensityTransportEnergy(nn.Module):
    """Quadratic energy after geometry-dependent linear density transport.

    Complete ``l`` multiplets are transported between atoms with radial
    matrices that depend only on species and interatomic distance.  The map
    from the input moments to the transported moments is therefore linear at
    fixed geometry and O(3)-equivariant.  A symmetric element-local radial
    kernel then gives a scalar quadratic energy.  This is the inexpensive Q2
    alternative to the nonlinear EG-XC-like density-message branch.
    """

    def __init__(
        self,
        radial_channels: int,
        maximum_degree: int,
        atomic_numbers: torch.Tensor,
        *,
        layers: int,
        pair_radial_channels: int,
        cutoff_bohr: float,
        species_channels: int = 8,
    ) -> None:
        super().__init__()
        if min(radial_channels, layers, pair_radial_channels, species_channels) < 1:
            raise ValueError("linear density-transport dimensions must be positive")
        if maximum_degree < 0 or cutoff_bohr <= 0:
            raise ValueError("invalid density-transport angular rank or cutoff")
        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long)
        species, atom_species = torch.unique(numbers, sorted=True, return_inverse=True)
        self.radial_channels = int(radial_channels)
        self.maximum_degree = int(maximum_degree)
        self.layers = int(layers)
        self.pair_radial_channels = int(pair_radial_channels)
        self.cutoff_bohr = float(cutoff_bohr)
        self.register_buffer("atom_species", atom_species)
        self.register_buffer("species_atomic_numbers", species)
        self.register_buffer(
            "pair_radial_centers",
            torch.linspace(0.0, 1.0, self.pair_radial_channels),
        )
        self.species_embedding = nn.Embedding(int(species.numel()), species_channels)
        pair_input = self.pair_radial_channels + 2 * species_channels
        pair_output = (
            (self.maximum_degree + 1)
            * self.radial_channels
            * self.radial_channels
        )
        hidden = max(2 * self.radial_channels, 32)
        self.pair_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(pair_input, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, pair_output),
                )
                for _ in range(self.layers)
            ]
        )
        species_count = int(species.numel())
        self.self_kernels = nn.Parameter(
            torch.zeros(
                self.layers,
                species_count,
                self.maximum_degree + 1,
                self.radial_channels,
                self.radial_channels,
            )
        )
        self.readout_kernels = nn.Parameter(
            torch.zeros(
                species_count,
                self.maximum_degree + 1,
                self.radial_channels,
                self.radial_channels,
            )
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.species_embedding.weight, std=0.1)
        nn.init.zeros_(self.self_kernels)
        nn.init.zeros_(self.readout_kernels)
        for head in self.pair_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(
        self,
        pooled_density: tuple[torch.Tensor, ...],
        positions_bohr: torch.Tensor,
    ) -> torch.Tensor:
        if len(pooled_density) != self.maximum_degree + 1:
            raise ValueError("density-transport input angular rank does not match")
        if positions_bohr.ndim != 3 or positions_bohr.shape[-1] != 3:
            raise ValueError("density-transport positions must have shape [B,A,3]")
        atoms = int(positions_bohr.shape[1])
        if atoms != int(self.atom_species.numel()):
            raise ValueError("density-transport atom count changed")
        first, second = torch.triu_indices(
            atoms, atoms, offset=1, device=positions_bohr.device
        )
        displacement = positions_bohr[:, first] - positions_bohr[:, second]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        active = torch.any(distance < self.cutoff_bohr, dim=0)
        first = first[active]
        second = second[active]
        distance = distance[:, active]
        scaled = distance.to(pooled_density[0]) / self.cutoff_bohr
        radial = torch.exp(
            -0.5
            * (
                (scaled[..., None] - self.pair_radial_centers.to(scaled))
                * max(self.pair_radial_channels - 1, 1)
            ).square()
        )
        cutoff = _c2_pair_cutoff(distance.to(pooled_density[0]), self.cutoff_bohr)
        embedding = self.species_embedding(self.atom_species)
        pair_sum = embedding[first] + embedding[second]
        pair_product = embedding[first] * embedding[second]
        pair_context = torch.cat(
            (
                radial,
                pair_sum[None].expand(radial.shape[0], -1, -1).to(radial),
                pair_product[None].expand(radial.shape[0], -1, -1).to(radial),
            ),
            dim=-1,
        )

        features = pooled_density
        normalization = math.sqrt(max(atoms - 1, 1) * float(self.layers))
        for layer in range(self.layers):
            pair_kernel = self.pair_heads[layer](pair_context).reshape(
                *pair_context.shape[:2],
                self.maximum_degree + 1,
                self.radial_channels,
                self.radial_channels,
            )
            pair_kernel = pair_kernel * cutoff[..., None, None, None]
            updated = []
            for degree, feature in enumerate(features):
                atom_kernel = self.self_kernels[
                    layer, self.atom_species, degree
                ].to(feature)
                message = torch.einsum("akq,baqm->bakm", atom_kernel, feature)
                if first.numel() != 0:
                    kernel = pair_kernel[:, :, degree].to(feature)
                    to_first = torch.einsum(
                        "bpkq,bpqm->bpkm", kernel, feature[:, second]
                    )
                    to_second = torch.einsum(
                        "bpqk,bpqm->bpkm", kernel, feature[:, first]
                    )
                    message = message.index_add(1, first, to_first)
                    message = message.index_add(1, second, to_second)
                updated.append(feature + message / normalization)
            features = tuple(updated)

        energy = positions_bohr.new_zeros(positions_bohr.shape[0]).to(features[0])
        for degree, feature in enumerate(features):
            kernel = self.readout_kernels[self.atom_species, degree].to(feature)
            kernel = 0.5 * (kernel + kernel.mT)
            adjoint = torch.einsum("akq,baqm->bakm", kernel, feature)
            energy = energy + 0.5 * torch.sum(
                feature * adjoint, dim=(-1, -2, -3)
            )
        return energy


class IrrepResolvedPairDensityEnergy(nn.Module):
    r"""General quadratic, rotationally invariant two-centre density kernel.

    For directed atom pairs this evaluates all parity-even scalar couplings

    ``g(R) [(d_A^l1 x d_B^l2)^L . Y_L(R_A-R_B)]``.

    Summing both edge directions and dividing by two makes the result
    permutation invariant without imposing fragile parameter symmetries.
    At fixed geometry the energy is exactly quadratic in the signed density
    moments, hence its potential is linear, its HVP is density independent,
    and energy/operator/force vanish identically at zero deformation.
    """

    def __init__(
        self,
        radial_channels: int,
        maximum_degree: int,
        atomic_numbers: torch.Tensor,
        *,
        pair_radial_channels: int,
        cutoff_bohr: float,
    ) -> None:
        super().__init__()
        if radial_channels < 1 or pair_radial_channels < 1:
            raise ValueError("pair-irrep radial dimensions must be positive")
        if maximum_degree < 0 or cutoff_bohr <= 0:
            raise ValueError("invalid pair-irrep angular rank or cutoff")
        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long)
        species, atom_species = torch.unique(
            numbers, sorted=True, return_inverse=True
        )
        self.radial_channels = int(radial_channels)
        self.maximum_degree = int(maximum_degree)
        self.pair_radial_channels = int(pair_radial_channels)
        self.cutoff_bohr = float(cutoff_bohr)
        self.register_buffer("atom_species", atom_species)
        self.register_buffer("species_atomic_numbers", species)
        self.register_buffer(
            "pair_radial_centers",
            torch.linspace(0.0, 1.0, self.pair_radial_channels),
        )

        species_pairs = int(species.numel()) ** 2
        self.radial_kernels = nn.ParameterList()
        records: list[tuple[int, int, int, str]] = []
        for left_l in range(self.maximum_degree + 1):
            for right_l in range(self.maximum_degree + 1):
                for output_l in range(
                    abs(left_l - right_l), left_l + right_l + 1
                ):
                    # A scalar energy is even under inversion.  The density
                    # irreps have parity (-1)^l and the bond harmonic
                    # (-1)^L, so retain only their parity-even products.
                    if (left_l + right_l + output_l) % 2:
                        continue
                    coupling_name = (
                        f"pair_irrep_cg_l{left_l}_l{right_l}_L{output_l}"
                    )
                    self.register_buffer(
                        coupling_name,
                        o3.wigner_3j(left_l, right_l, output_l),
                    )
                    parameter = nn.Parameter(
                        torch.zeros(
                            species_pairs,
                            self.pair_radial_channels,
                            self.radial_channels,
                            self.radial_channels,
                        )
                    )
                    self.radial_kernels.append(parameter)
                    records.append(
                        (left_l, right_l, output_l, coupling_name)
                    )
        self.records = tuple(records)

    def forward(
        self,
        pooled_density: tuple[torch.Tensor, ...],
        positions_bohr: torch.Tensor,
    ) -> torch.Tensor:
        if len(pooled_density) != self.maximum_degree + 1:
            raise ValueError("pair-irrep input angular rank does not match")
        if positions_bohr.ndim != 3 or positions_bohr.shape[-1] != 3:
            raise ValueError("pair-irrep positions must have shape [B,A,3]")
        batch, atoms = positions_bohr.shape[:2]
        if atoms != int(self.atom_species.numel()):
            raise ValueError("pair-irrep atom count changed")

        target, source = (~torch.eye(
            atoms, dtype=torch.bool, device=positions_bohr.device
        )).nonzero(as_tuple=True)
        displacement = positions_bohr[:, target] - positions_bohr[:, source]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        active = torch.any(distance < self.cutoff_bohr, dim=0)
        target, source = target[active], source[active]
        displacement, distance = displacement[:, active], distance[:, active]
        if source.numel() == 0:
            return pooled_density[0].new_zeros(batch)

        direction = displacement / distance[..., None].clamp_min(1.0e-12)
        harmonics = tuple(
            o3.spherical_harmonics(
                degree,
                direction,
                normalize=True,
                normalization="component",
            ).to(pooled_density[0])
            for degree in range(2 * self.maximum_degree + 1)
        )
        scaled = distance.to(pooled_density[0]) / self.cutoff_bohr
        radial = torch.exp(
            -0.5
            * (
                (scaled[..., None] - self.pair_radial_centers.to(scaled))
                * max(self.pair_radial_channels - 1, 1)
            ).square()
        )
        radial = radial * _c2_pair_cutoff(
            distance.to(radial), self.cutoff_bohr
        )[..., None]
        species_count = int(self.species_atomic_numbers.numel())
        pair_species = (
            species_count * self.atom_species[target]
            + self.atom_species[source]
        )

        energy = pooled_density[0].new_zeros(batch)
        for kernel_parameter, (
            left_l,
            right_l,
            output_l,
            coupling_name,
        ) in zip(self.radial_kernels, self.records, strict=True):
            left = pooled_density[left_l][:, target]
            right = pooled_density[right_l][:, source]
            coupling = getattr(self, coupling_name).to(left)
            angular_kernel = torch.einsum(
                "ijm,bpm->bpij", coupling, harmonics[output_l]
            )
            rotated_right = torch.einsum(
                "bpij,bpqj->bpqi", angular_kernel, right
            )
            density_bilinear = torch.einsum(
                "bpki,bpqi->bpkq", left, rotated_right
            )
            pair_kernel = torch.einsum(
                "bpr,prkq->bpkq",
                radial,
                kernel_parameter[pair_species].to(radial),
            )
            energy = energy + torch.sum(
                density_bilinear * pair_kernel,
                dim=(-1, -2, -3),
            )
        return 0.5 * energy


class DensityMessagePassingEnergy(nn.Module):
    """Small EG-XC-like scalar functional of atom-centred density irreps.

    The pooled density tensors already transform in one common laboratory
    frame.  A distance-conditioned linear map can therefore communicate each
    complete ``l`` multiplet between atoms without rotating or flattening its
    magnetic components.  Nonlinearity is introduced only through invariant
    irrep norms and scalar gates, preserving exact O(3) invariance while
    keeping the cost linear in edges rather than AO pairs.

    Every affine bias on the density path is disabled and the invariant norm
    is exactly zero at zero density.  Consequently ``E[n=0]=0`` even after
    training, which is an important functional boundary absent from a generic
    geometry-only force control variate.
    """

    def __init__(
        self,
        radial_channels: int,
        maximum_degree: int,
        atomic_numbers: torch.Tensor | None = None,
        *,
        channels: int,
        layers: int,
        pair_radial_channels: int,
        cutoff_bohr: float,
        species_conditioned: bool = False,
    ) -> None:
        super().__init__()
        if min(radial_channels, channels, layers, pair_radial_channels) < 1:
            raise ValueError("density-message dimensions must be positive")
        if maximum_degree < 0 or cutoff_bohr <= 0:
            raise ValueError("invalid density-message angular rank or cutoff")
        self.radial_channels = int(radial_channels)
        self.maximum_degree = int(maximum_degree)
        self.channels = int(channels)
        self.layers = int(layers)
        self.pair_radial_channels = int(pair_radial_channels)
        self.cutoff_bohr = float(cutoff_bohr)
        self.species_conditioned = bool(species_conditioned)
        if self.species_conditioned:
            if atomic_numbers is None:
                raise ValueError(
                    "species-conditioned density messages require atomic numbers"
                )
            numbers = torch.as_tensor(atomic_numbers, dtype=torch.long)
            species, atom_species = torch.unique(
                numbers, sorted=True, return_inverse=True
            )
            self.register_buffer("atom_species", atom_species)
            self.register_buffer("species_atomic_numbers", species)
            species_count = int(species.numel())
            self.input_species_gates = nn.Parameter(
                torch.ones(
                    species_count,
                    self.maximum_degree + 1,
                    self.channels,
                )
            )
            self.self_species_gates = nn.Parameter(
                torch.ones(
                    self.layers,
                    species_count,
                    self.maximum_degree + 1,
                    self.channels,
                )
            )
            self.pair_species_gates = nn.Parameter(
                torch.ones(
                    self.layers,
                    species_count,
                    species_count,
                    self.maximum_degree + 1,
                    self.channels,
                    self.channels,
                )
            )
            self.context_species_gates = nn.Parameter(
                torch.ones(
                    self.layers,
                    species_count,
                    self.maximum_degree + 1,
                    self.channels,
                )
            )
            self.readout_species_gates = nn.Parameter(
                torch.ones(
                    species_count,
                    self.maximum_degree + 1,
                    self.channels,
                )
            )

        self.input_weights = nn.ParameterList(
            [
                nn.Parameter(torch.empty(self.channels, self.radial_channels))
                for _ in range(self.maximum_degree + 1)
            ]
        )
        self.self_weights = nn.ParameterList(
            [
                nn.Parameter(
                    torch.empty(
                        self.maximum_degree + 1,
                        self.channels,
                        self.channels,
                    )
                )
                for _ in range(self.layers)
            ]
        )
        pair_output = (
            (self.maximum_degree + 1) * self.channels * self.channels
        )
        self.pair_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.pair_radial_channels, 2 * self.channels),
                    nn.SiLU(),
                    nn.Linear(2 * self.channels, pair_output),
                )
                for _ in range(self.layers)
            ]
        )
        invariant_width = (self.maximum_degree + 1) * self.channels
        self.context_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(invariant_width, 2 * self.channels, bias=False),
                    nn.SiLU(),
                    nn.Linear(
                        2 * self.channels,
                        invariant_width,
                        bias=False,
                    ),
                )
                for _ in range(self.layers)
            ]
        )
        self.readout = nn.Sequential(
            nn.Linear(invariant_width, 2 * self.channels, bias=False),
            nn.SiLU(),
            nn.Linear(2 * self.channels, 1, bias=False),
        )
        self.register_buffer(
            "pair_radial_centers",
            torch.linspace(0.0, 1.0, self.pair_radial_channels),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in self.input_weights:
            nn.init.orthogonal_(weight)
        for weight in self.self_weights:
            for degree in range(self.maximum_degree + 1):
                nn.init.eye_(weight[degree])
        # Start from an exactly zero added functional.  The final readout has
        # a nonzero first-step gradient because its invariant input is already
        # density dependent; earlier message layers become trainable after
        # that first update.
        nn.init.zeros_(self.readout[-1].weight)

    @staticmethod
    def _invariants(features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        rows = [features[0][..., 0]]
        for feature in features[1:]:
            # Subtract sqrt(epsilon) so the invariant is exactly zero at zero
            # density while retaining a finite derivative in its vicinity.
            epsilon = torch.as_tensor(1.0e-12, dtype=feature.dtype, device=feature.device)
            rows.append(
                torch.sqrt(torch.sum(feature.square(), dim=-1) + epsilon)
                - torch.sqrt(epsilon)
            )
        return torch.cat(rows, dim=-1)

    def forward(
        self,
        pooled_density: tuple[torch.Tensor, ...],
        positions_bohr: torch.Tensor,
    ) -> torch.Tensor:
        if len(pooled_density) != self.maximum_degree + 1:
            raise ValueError("density-message input angular rank does not match")
        if positions_bohr.ndim != 3 or positions_bohr.shape[-1] != 3:
            raise ValueError("density-message positions must have shape [B,A,3]")
        projected_features = []
        for degree, (weight, value) in enumerate(
            zip(self.input_weights, pooled_density, strict=True)
        ):
            projected = torch.einsum("ck,bakm->bacm", weight.to(value), value)
            if self.species_conditioned:
                projected = projected * self.input_species_gates[
                    self.atom_species, degree
                ].to(projected)[None, :, :, None]
            projected_features.append(projected)
        features = tuple(projected_features)
        atoms = int(positions_bohr.shape[1])
        first, second = torch.triu_indices(
            atoms, atoms, offset=1, device=positions_bohr.device
        )
        displacement = positions_bohr[:, first] - positions_bohr[:, second]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        active = torch.any(distance < self.cutoff_bohr, dim=0)
        first = first[active]
        second = second[active]
        distance = distance[:, active]
        scaled = distance.to(features[0]) / self.cutoff_bohr
        radial = torch.exp(
            -0.5
            * (
                (scaled[..., None] - self.pair_radial_centers.to(scaled))
                * max(self.pair_radial_channels - 1, 1)
            ).square()
        )
        cutoff = _c2_pair_cutoff(
            distance.to(features[0]), self.cutoff_bohr
        )

        for layer in range(self.layers):
            pair_weights = self.pair_heads[layer](radial).reshape(
                *radial.shape[:2],
                self.maximum_degree + 1,
                self.channels,
                self.channels,
            )
            pair_weights = pair_weights * cutoff[..., None, None, None]
            mixed_rows = []
            for degree, feature in enumerate(features):
                mixed = torch.einsum(
                    "oc,bacm->baom",
                    self.self_weights[layer][degree].to(feature),
                    feature,
                )
                if self.species_conditioned:
                    mixed = mixed * self.self_species_gates[
                        layer, self.atom_species, degree
                    ].to(mixed)[None, :, :, None]
                if first.numel() != 0:
                    weights = pair_weights[:, :, degree].to(feature)
                    if self.species_conditioned:
                        forward_gate = self.pair_species_gates[
                            layer,
                            self.atom_species[first],
                            self.atom_species[second],
                            degree,
                        ]
                        reverse_gate = self.pair_species_gates[
                            layer,
                            self.atom_species[second],
                            self.atom_species[first],
                            degree,
                        ]
                        weights = weights * (
                            0.5 * (forward_gate + reverse_gate)
                        ).to(weights)[None]
                    to_first = torch.einsum(
                        "bpoc,bpcm->bpom", weights, feature[:, second]
                    )
                    to_second = torch.einsum(
                        "bpoc,bpcm->bpom", weights, feature[:, first]
                    )
                    messages = torch.zeros_like(mixed)
                    messages = messages.index_add(1, first, to_first)
                    messages = messages.index_add(1, second, to_second)
                    mixed = mixed + messages / math.sqrt(max(atoms - 1, 1))
                mixed_rows.append(mixed)
            mixed_features = tuple(mixed_rows)
            context_input = self._invariants(mixed_features)
            if self.species_conditioned:
                context_input = context_input * self.context_species_gates[
                    layer, self.atom_species
                ].to(context_input).reshape(1, atoms, -1)
            context = self.context_heads[layer](context_input).reshape(
                *mixed_features[0].shape[:2],
                self.maximum_degree + 1,
                self.channels,
            )
            updated = [
                torch.nn.functional.silu(
                    mixed_features[0] + context[:, :, 0, :, None]
                )
            ]
            for degree in range(1, self.maximum_degree + 1):
                updated.append(
                    mixed_features[degree]
                    * torch.sigmoid(context[:, :, degree, :, None])
                )
            features = tuple(
                old + new / math.sqrt(float(self.layers))
                for old, new in zip(features, updated, strict=True)
            )
        readout_input = self._invariants(features)
        if self.species_conditioned:
            readout_input = readout_input * self.readout_species_gates[
                self.atom_species
            ].to(readout_input).reshape(1, atoms, -1)
        atom_energy = self.readout(readout_input).squeeze(-1)
        return atom_energy.sum(dim=-1)

    def reference_centered_forward(
        self,
        pooled_deformation: tuple[torch.Tensor, ...],
        positions_bohr: torch.Tensor,
    ) -> torch.Tensor:
        """Return the exact Bregman difference about zero deformation.

        The pooled features are linear in the sampled density.  Therefore
        this evaluates

        ``E(d) - E(0) - D E(0)[d]``

        without materializing a density Hessian.  Geometry remains inside
        all three terms, so both the scalar and its nuclear derivative vanish
        identically when the molecular density equals the neutral reference.
        This is an electronic correction, not a geometry-only control
        variate.
        """

        zero = tuple(torch.zeros_like(value) for value in pooled_deformation)

        def energy_at(*features: torch.Tensor) -> torch.Tensor:
            return self(tuple(features), positions_bohr)

        reference_energy, reference_linear = torch.func.jvp(
            energy_at,
            zero,
            pooled_deformation,
        )
        physical_energy = self(pooled_deformation, positions_bohr)
        return physical_energy - reference_energy - reference_linear


class EquivariantDensityMessageEnergy(nn.Module):
    """Directional atom graph followed by a scalar deformation readout.

    ``DensityNequIP`` supplies the missing bond-direction tensor products of
    an EG-XC-like density graph.  The public forward is deliberately the
    exact Bregman remainder about zero deformation.  Consequently this
    branch has zero energy, electronic operator, and nuclear force at the
    neutral reference for every geometry, despite the element embedding and
    geometry dependence inside the graph.
    """

    def __init__(
        self,
        radial_channels: int,
        maximum_degree: int,
        atomic_numbers: torch.Tensor,
        *,
        interaction_blocks: int,
        scalar_channels: int,
        tensor_channels: int,
        element_channels: int,
        graph_radial_channels: int,
        radial_hidden_channels: int,
        cutoff_bohr: float,
    ) -> None:
        super().__init__()
        if radial_channels < 1 or maximum_degree < 0:
            raise ValueError("invalid equivariant density-message input")
        self.radial_channels = int(radial_channels)
        self.maximum_degree = int(maximum_degree)
        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long)
        if numbers.ndim != 1 or numbers.numel() == 0:
            raise ValueError("atomic numbers must be a nonempty vector")
        self.register_buffer("atomic_numbers", numbers)
        input_irreps = o3.Irreps(
            " + ".join(
                f"{self.radial_channels}x{degree}"
                f"{'e' if degree % 2 == 0 else 'o'}"
                for degree in range(self.maximum_degree + 1)
            )
        )
        self.graph = DensityNequIP(
            input_irreps,
            DensityNequIPConfig(
                interaction_blocks=interaction_blocks,
                maximum_angular_order=maximum_degree,
                scalar_channels=scalar_channels,
                tensor_channels=tensor_channels,
                element_channels=element_channels,
                radial_channels=graph_radial_channels,
                radial_hidden_channels=radial_hidden_channels,
                cutoff_bohr=cutoff_bohr,
            ),
        )
        scalar_width = self.graph.scalar_slice.stop - self.graph.scalar_slice.start
        self.readout = nn.Sequential(
            nn.Linear(scalar_width, scalar_channels, bias=False),
            nn.SiLU(),
            nn.Linear(scalar_channels, 1, bias=False),
        )
        # Adding the branch to an existing P192 checkpoint must initially be
        # exact.  The last layer has a live first derivative; graph parameters
        # begin learning after the first optimizer update.
        nn.init.zeros_(self.readout[-1].weight)

    def _raw_energy(
        self,
        pooled_density: tuple[torch.Tensor, ...],
        positions_bohr: torch.Tensor,
    ) -> torch.Tensor:
        if len(pooled_density) != self.maximum_degree + 1:
            raise ValueError("equivariant density-message angular rank differs")
        batch, atoms = pooled_density[0].shape[:2]
        for degree, feature in enumerate(pooled_density):
            expected = (batch, atoms, self.radial_channels, 2 * degree + 1)
            if feature.shape != expected:
                raise ValueError(
                    "equivariant density-message feature has shape "
                    f"{tuple(feature.shape)}, expected {expected}"
                )
        packed = torch.cat(
            [feature.reshape(batch, atoms, -1) for feature in pooled_density],
            dim=-1,
        )
        state = self.graph(packed, positions_bohr, self.atomic_numbers)
        atom_energy = self.readout(state[..., self.graph.scalar_slice]).squeeze(-1)
        return atom_energy.sum(dim=-1)

    def forward(
        self,
        pooled_deformation: tuple[torch.Tensor, ...],
        positions_bohr: torch.Tensor,
    ) -> torch.Tensor:
        # e3nn's scripted tensor-product kernel cannot consume CUDA forward-
        # AD dual tensors once the readout becomes nonzero.  The reverse-mode
        # expression below is the same directional derivative and, because
        # graph batches are independent, differentiating the summed atomic
        # energies produces the required per-batch feature gradient.
        zero = tuple(
            torch.zeros_like(value, requires_grad=True)
            for value in pooled_deformation
        )
        reference_energy = self._raw_energy(zero, positions_bohr)
        reference_gradient = torch.autograd.grad(
            reference_energy.sum(),
            zero,
            create_graph=True,
        )
        reference_linear = sum(
            torch.sum(gradient * deformation, dim=(1, 2, 3))
            for gradient, deformation in zip(
                reference_gradient, pooled_deformation, strict=True
            )
        )
        return (
            self._raw_energy(pooled_deformation, positions_bohr)
            - reference_energy
            - reference_linear
        )


class DensitySpaceLearnedHartree(nn.Module):
    """Low-rank local kernel plus screened ``l<=2`` multipole interactions."""

    def __init__(
        self,
        backbone: nn.Module,
        atomic_numbers: torch.Tensor,
        config: DensitySpaceHartreeConfig | None = None,
        force_backbone: nn.Module | None = None,
        free_atom_reference: FreeAtomReferenceBank | None = None,
        free_atom_pair_table: PromolecularHartreePairTable | None = None,
    ) -> None:
        super().__init__()
        self.config = config or DensitySpaceHartreeConfig()
        # Explicit runtime qualification option, not a checkpoint parameter.
        # Zero reproduces legacy scalar-pair features exactly. A positive
        # width changes the energy itself (and thus all of its derivatives).
        self.scalar_pair_difference_smoothing = 0.0
        if self.config.neutral_atom_reference != (free_atom_reference is not None):
            raise ValueError(
                "neutral_atom_reference config and free-atom bank must be enabled together"
            )
        self.free_atom_reference = free_atom_reference
        if free_atom_pair_table is not None and free_atom_reference is None:
            raise ValueError("a promolecular pair table requires a free-atom reference")
        self.free_atom_pair_table = free_atom_pair_table
        self.backbone = backbone
        if force_backbone is not None and not self.config.independent_force_backbone:
            raise ValueError("a force backbone requires independent_force_backbone")
        self.force_backbone = (
            copy.deepcopy(force_backbone if force_backbone is not None else backbone)
            if self.config.independent_force_backbone
            else None
        )
        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long)
        if numbers.ndim != 1:
            raise ValueError("atomic numbers must be one dimensional")
        self.register_buffer("atomic_numbers", numbers)
        self.radial = (
            ShellAugmentedRadialBasis(
                self.config.shell_cardinal_channels,
                self.config.radial_scale_bohr,
            )
            if self.config.shell_cardinal_channels
            else RadialMomentBasis(
                self.config.radial_channels,
                self.config.radial_scale_bohr,
            )
        )
        self.pool = DensityIrrepPool(
            self.radial,
            self.config.density_lmax,
            atomic_numbers=numbers,
        )
        self.density_message = (
            DensityMessagePassingEnergy(
                self.config.radial_channels,
                self.config.density_lmax,
                numbers,
                channels=self.config.density_message_channels,
                layers=self.config.density_message_layers,
                pair_radial_channels=(
                    self.config.density_message_radial_channels
                ),
                cutoff_bohr=self.config.density_message_cutoff_bohr,
                species_conditioned=(
                    self.config.density_message_species_conditioned
                ),
            )
            if self.config.density_message_scale != 0
            else None
        )
        self.density_equivariant_message = (
            EquivariantDensityMessageEnergy(
                self.config.radial_channels,
                self.config.density_lmax,
                numbers,
                interaction_blocks=(
                    self.config.density_equivariant_message_layers
                ),
                scalar_channels=(
                    self.config.density_equivariant_message_scalar_channels
                ),
                tensor_channels=(
                    self.config.density_equivariant_message_tensor_channels
                ),
                element_channels=(
                    self.config.density_equivariant_message_element_channels
                ),
                graph_radial_channels=(
                    self.config.density_equivariant_message_radial_channels
                ),
                radial_hidden_channels=(
                    self.config.density_equivariant_message_radial_hidden_channels
                ),
                cutoff_bohr=(
                    self.config.density_equivariant_message_cutoff_bohr
                ),
            )
            if self.config.density_equivariant_message_scale != 0
            else None
        )
        self.density_transport = (
            LinearDensityTransportEnergy(
                self.config.radial_channels,
                self.config.density_lmax,
                numbers,
                layers=self.config.density_transport_layers,
                pair_radial_channels=(
                    self.config.density_transport_radial_channels
                ),
                cutoff_bohr=self.config.density_transport_cutoff_bohr,
            )
            if self.config.density_transport_scale != 0
            else None
        )
        self.density_kinetic_transport = (
            LinearDensityTransportEnergy(
                2 * self.config.radial_channels,
                self.config.density_lmax,
                numbers,
                layers=self.config.density_transport_layers,
                pair_radial_channels=(
                    self.config.density_transport_radial_channels
                ),
                cutoff_bohr=self.config.density_transport_cutoff_bohr,
            )
            if self.config.density_kinetic_transport_scale != 0
            else None
        )
        self.density_pair_irrep = (
            IrrepResolvedPairDensityEnergy(
                self.config.radial_channels,
                self.config.density_lmax,
                numbers,
                pair_radial_channels=(
                    self.config.density_pair_irrep_radial_channels
                ),
                cutoff_bohr=self.config.density_pair_irrep_cutoff_bohr,
            )
            if self.config.density_pair_irrep_scale != 0
            else None
        )
        self.kinetic_pair_irrep = (
            IrrepResolvedPairDensityEnergy(
                self.config.radial_channels,
                self.config.density_lmax,
                numbers,
                pair_radial_channels=(
                    self.config.kinetic_pair_irrep_radial_channels
                ),
                cutoff_bohr=self.config.kinetic_pair_irrep_cutoff_bohr,
            )
            if self.config.kinetic_pair_irrep_scale != 0
            else None
        )
        self.analytic_self = (
            AnalyticErfcFieldSelfEnergy(
                numbers,
                channels=self.config.analytic_self_channels,
                maximum_degree=self.config.analytic_self_lmax,
                minimum_exponent_bohr2=(self.config.analytic_self_min_exponent_bohr2),
                maximum_exponent_bohr2=(self.config.analytic_self_max_exponent_bohr2),
                omega_bohr_inverse=(self.config.analytic_self_omega_bohr_inverse),
                pair_maximum_degree=(
                    self.config.analytic_pair_lmax
                    if (
                        self.config.analytic_pair_scale != 0
                        or self.config.analytic_penetration_scale != 0
                    )
                    else -1
                ),
                pair_cutoff_bohr=self.config.analytic_pair_cutoff_bohr,
                pair_table_spacing_bohr=(self.config.analytic_pair_table_spacing_bohr),
                pair_kernel_part=(
                    "full" if self.config.analytic_penetration_scale != 0 else "short"
                ),
                reconstruction_residual_scale=(self.config.analytic_reconstruction_scale),
                reconstruction_metric=self.config.analytic_reconstruction_metric,
            )
            if (
                self.config.analytic_self_scale != 0
                or self.config.analytic_pair_l0_scale != 0
                or self.config.analytic_pair_scale != 0
                or self.config.analytic_penetration_scale != 0
            )
            else None
        )
        # Fixed training-set RMS scales for the learned short-range density
        # representation.  They are deliberately atom/radial/rank resolved:
        # atoms of the same element receive identical calibrated values, while
        # the buffer layout avoids a maximum-Z-sized tensor in every forward.
        # The physical long-range q/mu/Q path always consumes the unscaled
        # pooled moments below.
        self._local_feature_scale_names: list[str] = []
        for degree in range(self.config.density_lmax + 1):
            name = f"local_feature_scale_{degree}"
            self.register_buffer(
                name,
                torch.ones(numbers.numel(), self.config.radial_channels),
            )
            self._local_feature_scale_names.append(name)
        available_widths = tuple(int(value) for value in backbone.feature_widths)
        if len(available_widths) < 3:
            raise ValueError("learned Hartree backbone must expose l=0,1,2")
        # Use every angular channel jointly available from the density pool
        # and geometry backbone.  The original l<=2 truncation cannot span
        # the angular structure of def2-SVP AO products (which reaches l=4),
        # even on a single fixed aspirin geometry.
        widths = available_widths[: self.config.density_lmax + 1]
        rank = self.config.local_rank
        radial_channels = self.config.radial_channels
        self.field_weights = nn.ParameterList(
            [nn.Parameter(torch.empty(rank, radial_channels, width)) for width in widths]
        )
        # Geometry-conditioned diagonal kernel in the quadrature-point
        # density basis.  This is a complete local control variate:
        # E=1/2 sum_g w_g k_g(R)n_g^2 and v_g=k_g(R)n_g.  It is therefore
        # density-linear, self-adjoint and conservative while retaining the
        # full shell/directional capacity of the physical grid.
        self.point_kernel_weights = nn.ParameterList(
            [nn.Parameter(torch.empty(radial_channels, width)) for width in widths]
        )
        # Symmetric charge--field control variate.  If ``a(R)`` denotes the
        # geometry-predicted scalar field and ``e`` the exact constant-density
        # feature, this branch applies
        #
        #   K_cf = (e a^T + a e^T) / N_ref.
        #
        # Hence E_cf=(N/N_ref)<a,n> and
        # v_cf=(N/N_ref)a + <a,n>/N_ref.  It can represent an arbitrary
        # multiplicative potential on the fixed-electron teacher manifold,
        # without learning the ill-conditioned quotient v/n, while remaining
        # density-linear and self-adjoint for arbitrary densities.
        self.charge_field_weights = nn.ParameterList(
            [nn.Parameter(torch.empty(radial_channels, width)) for width in widths]
        )
        self._charge_field_scale_names: list[str] = []
        for degree, weight in enumerate(self.charge_field_weights):
            name = f"charge_field_parameter_scale_{degree}"
            self.register_buffer(name, torch.ones_like(weight))
            self._charge_field_scale_names.append(name)
        scalar_width = widths[0]
        self.kernel_head = nn.Linear(scalar_width, rank * rank)
        # A full-rank radial kernel for each density irrep.  The same radial
        # matrix acts on every m component, so this is exactly O(3)
        # invariant while avoiding the scalar-field rank bottleneck for the
        # large intra-atomic/self-energy part of J.
        self.isotropic_kernel_head = nn.Linear(
            scalar_width,
            (self.config.density_lmax + 1) * radial_channels * radial_channels,
        )
        # A charge-normalized scalar kernel supplies a deliberately
        # low-condition-number conservative force channel.  It is still a
        # quadratic, self-adjoint functional of density, while its constant
        # grid potential is orthogonal to the occupied-virtual block in the
        # complete basis limit.
        force_scalar_width = (
            int(self.force_backbone.feature_widths[0])
            if self.force_backbone is not None
            else scalar_width
        )
        charge_hidden = 2 * force_scalar_width
        self.global_charge_kernel_head = nn.Sequential(
            nn.Linear(force_scalar_width, charge_hidden),
            nn.SiLU(),
            nn.Linear(charge_hidden, charge_hidden),
            nn.SiLU(),
            nn.Linear(charge_hidden, 1),
        )
        self.force_isotropic_kernel_head = nn.Linear(
            force_scalar_width,
            3 * radial_channels * radial_channels,
        )
        # The force residual needs angular access to the teacher density.  A
        # scalar-conditioned, m-degenerate radial matrix cannot couple an
        # oriented density response to an oriented molecular environment.
        # Compress the l=0,1,2 density irreps against the corresponding
        # features of the independent (optionally grid-pretrained) backbone,
        # then apply a symmetric low-rank kernel.  At fixed geometry this is
        # still a quadratic, self-adjoint operator in density space.
        force_widths = tuple(
            int(value)
            for value in (
                self.force_backbone.feature_widths[: self.config.density_lmax + 1]
                if self.force_backbone is not None
                else widths
            )
        )
        force_rank = self.config.force_rank
        self.force_field_weights = nn.ParameterList(
            [
                nn.Parameter(torch.empty(force_rank, radial_channels, width))
                for width in force_widths
            ]
        )
        self.force_kernel_head = nn.Linear(force_scalar_width, force_rank * force_rank)
        force_pair_channels = self.config.force_pair_radial_channels
        self.register_buffer(
            "force_pair_radial_centers",
            torch.linspace(0.0, 1.0, force_pair_channels, dtype=torch.float64),
        )
        self.force_pair_kernel_head = nn.Sequential(
            nn.Linear(2 * force_scalar_width + force_pair_channels, force_scalar_width),
            nn.SiLU(),
            nn.Linear(force_scalar_width, force_rank * force_rank),
        )
        reference_electron_count = (
            free_atom_reference.electron_counts(
                numbers, torch.ones_like(numbers, dtype=torch.float64)
            ).sum()
            if free_atom_reference is not None
            else numbers.sum().to(dtype=torch.float64)
        )
        self.register_buffer("reference_electron_count", reference_electron_count)
        pair_channels = self.config.pair_radial_channels
        self.register_buffer(
            "pair_radial_centers",
            torch.linspace(0.0, 1.0, pair_channels, dtype=torch.float64),
        )
        native_edge_width = int(getattr(backbone, "edge_feature_width", 0))
        if self.config.native_edge_pair_features and native_edge_width < 1:
            raise ValueError(
                "native edge pair features require an Equiformer edge state"
            )
        pair_input_width = (
            native_edge_width
            if self.config.native_edge_pair_features
            else 2 * scalar_width + pair_channels
        )
        self.pair_kernel_head = nn.Sequential(
            nn.Linear(pair_input_width, scalar_width),
            nn.SiLU(),
            nn.Linear(scalar_width, rank * rank),
        )
        self.multipole_heads = nn.ModuleList(
            [
                nn.Linear(scalar_width, radial_channels)
                for _ in range(self.config.long_range.maximum_degree + 1)
            ]
        )
        self.charge_redistribution = nn.Linear(scalar_width, 1)
        self.long_range = ErfMultipoleEnergy(self.config.long_range)
        self.periodic_long_range = (
            None
            if self.config.periodic_long_range is None
            else FourierMultipoleEnergy(self.config.periodic_long_range)
        )
        if self.config.periodic_joint_neutral_reference:
            if free_atom_reference is None or self.periodic_long_range is None:
                raise RuntimeError("joint neutral-reference construction is incomplete")
            self.periodic_long_range.set_spherical_neutral_reference(
                numbers,
                {
                    int(number): (
                        table.radius_bohr,
                        table.density,
                        float(table.electron_count),
                    )
                    for number, table in free_atom_reference.tables.items()
                },
                couple_to_multipoles=(
                    self.config.periodic_reference_couple_to_multipoles
                ),
            )
        symmetric_tensor = CartesianTensor("ij=ji")
        spherical_basis = torch.eye(5)
        cartesian_basis = symmetric_tensor.to_cartesian(
            torch.cat([torch.zeros(5, 1), spherical_basis], dim=-1)
        )
        self.register_buffer(
            "quadrupole_to_cartesian",
            cartesian_basis.reshape(5, 9),
        )
        self._multipole_cartesian_map_names: list[str] = []
        for degree in range(self.config.long_range.maximum_degree + 1):
            name = f"multipole_spherical_to_cartesian_{degree}"
            self.register_buffer(
                name,
                spherical_to_cartesian_stf(degree),
                persistent=False,
            )
            self._multipole_cartesian_map_names.append(name)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in self.field_weights:
            nn.init.normal_(
                weight,
                std=self.config.field_initial_scale
                / max(weight.shape[-1] * weight.shape[1], 1) ** 0.5,
            )
        for weight in self.point_kernel_weights:
            nn.init.zeros_(weight)
        for weight in self.charge_field_weights:
            nn.init.zeros_(weight)
        nn.init.zeros_(self.kernel_head.weight)
        nn.init.zeros_(self.kernel_head.bias)
        # The cold operator is the physical screened multipole expansion,
        # not a random positive local kernel A^T A.  A zero final kernel head
        # makes E_loc, v_loc, J_loc and F_loc exactly zero while retaining a
        # nonzero first-step gradient dE/dM = q q^T / 2.
        nn.init.zeros_(self.isotropic_kernel_head.weight)
        nn.init.zeros_(self.isotropic_kernel_head.bias)
        nn.init.zeros_(self.global_charge_kernel_head[-1].weight)
        nn.init.zeros_(self.global_charge_kernel_head[-1].bias)
        nn.init.zeros_(self.force_isotropic_kernel_head.weight)
        nn.init.zeros_(self.force_isotropic_kernel_head.bias)
        for weight in self.force_field_weights:
            nn.init.normal_(
                weight,
                std=self.config.field_initial_scale
                / max(weight.shape[-1] * weight.shape[1], 1) ** 0.5,
            )
        # A zero kernel makes the added branch exactly function preserving.
        # Its head nevertheless receives a first-step gradient because the
        # randomly initialized covariant density coordinates are nonzero.
        nn.init.zeros_(self.force_kernel_head.weight)
        nn.init.zeros_(self.force_kernel_head.bias)
        nn.init.zeros_(self.force_pair_kernel_head[-1].weight)
        nn.init.zeros_(self.force_pair_kernel_head[-1].bias)
        nn.init.zeros_(self.pair_kernel_head[-1].weight)
        nn.init.zeros_(self.pair_kernel_head[-1].bias)
        for degree, head in enumerate(self.multipole_heads):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            with torch.no_grad():
                head.bias[self.radial.physical_channel(degree)] = 1.0
        nn.init.zeros_(self.charge_redistribution.weight)
        nn.init.zeros_(self.charge_redistribution.bias)

    @property
    def charge_field_parameter_scales(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name) for name in self._charge_field_scale_names)

    @property
    def local_feature_scales(self) -> tuple[torch.Tensor, ...]:
        """Fixed atom/radial RMS scales used only by learned local kernels."""

        return tuple(getattr(self, name) for name in self._local_feature_scale_names)

    def set_local_feature_scales(
        self,
        scales: tuple[torch.Tensor, ...],
    ) -> None:
        if len(scales) != len(self._local_feature_scale_names):
            raise ValueError("local feature-scale angular rank does not match")
        with torch.no_grad():
            for name, value in zip(
                self._local_feature_scale_names,
                scales,
                strict=True,
            ):
                target = getattr(self, name)
                if value.shape != target.shape:
                    raise ValueError("local feature-scale shape mismatch")
                if not torch.all(torch.isfinite(value)) or torch.any(value <= 0):
                    raise ValueError("local feature scales must be finite and positive")
                target.copy_(value.to(target))

    def set_charge_field_parameter_scales(
        self,
        scales: tuple[torch.Tensor, ...],
    ) -> None:
        if len(scales) != len(self._charge_field_scale_names):
            raise ValueError("charge-field parameter-scale rank does not match")
        with torch.no_grad():
            for name, value, parameter in zip(
                self._charge_field_scale_names,
                scales,
                self.charge_field_weights,
                strict=True,
            ):
                if value.shape != parameter.shape:
                    raise ValueError("charge-field parameter-scale shape mismatch")
                getattr(self, name).copy_(value.to(parameter))

    @staticmethod
    def density_from_matrix(
        density_matrix: torch.Tensor,
        ao: torch.Tensor,
    ) -> torch.Tensor:
        return torch.einsum("bgm,bmn,bgn->bg", ao, density_matrix, ao)

    @staticmethod
    def density_from_orbitals(
        occupied_coefficients: torch.Tensor,
        occupations: torch.Tensor,
        ao: torch.Tensor,
    ) -> torch.Tensor:
        values = ao @ occupied_coefficients
        return torch.sum(values.square() * occupations[:, None, :].to(values), dim=-1)

    def _geometry_outputs(
        self,
        positions_bohr: torch.Tensor,
        *,
        cell_bohr: torch.Tensor | None = None,
        precomputed_features: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
        precomputed_edge_scalars: torch.Tensor | None = None,
        pair_diagnostics: dict[str, torch.Tensor] | None = None,
    ):
        if precomputed_features is None:
            if self.config.native_edge_pair_features:
                edge_method = self.backbone.hub_features_and_edges_batch
                features, precomputed_edge_scalars = (
                    edge_method(positions_bohr, self.atomic_numbers)
                    if cell_bohr is None
                    else edge_method(
                        positions_bohr,
                        self.atomic_numbers,
                        cell_bohr=cell_bohr,
                    )
                )
            else:
                feature_method = self.backbone.hub_features_batch
                features = (
                    feature_method(positions_bohr, self.atomic_numbers)
                    if cell_bohr is None
                    else feature_method(
                        positions_bohr,
                        self.atomic_numbers,
                        cell_bohr=cell_bohr,
                    )
                )
        else:
            features = list(precomputed_features)
        features = features[: len(self.field_weights)]
        scalar = features[0][..., 0]
        force_feature_active = (
            self.config.global_charge_kernel_scale != 0
            or self.config.force_isotropic_kernel_scale != 0
            or self.config.force_anisotropic_kernel_scale != 0
            or self.config.force_pair_kernel_scale != 0
        )
        if not force_feature_active:
            force_features = ()
        elif self.force_backbone is None:
            force_features = features
        else:
            force_method = self.force_backbone.hub_features_batch
            force_features = (
                force_method(positions_bohr, self.atomic_numbers)
                if cell_bohr is None
                else force_method(
                    positions_bohr,
                    self.atomic_numbers,
                    cell_bohr=cell_bohr,
                )
            )[: len(self.force_field_weights)]
        force_scalar = (
            force_features[0][..., 0]
            if force_features
            else scalar
        )
        fields = tuple(
            torch.einsum("bacm,qkc->baqkm", feature, weight.to(feature))
            for feature, weight in zip(features, self.field_weights, strict=True)
        )
        point_kernel_coefficients = (
            tuple(
                torch.einsum("bacm,kc->bakm", feature, weight.to(feature))
                for feature, weight in zip(
                    features, self.point_kernel_weights, strict=True
                )
            )
            if self.config.point_diagonal_kernel_scale != 0
            else ()
        )
        charge_field_coefficients = (
            tuple(
                torch.einsum(
                    "bacm,kc->bakm",
                    feature,
                    (weight * scale).to(feature),
                )
                for feature, weight, scale in zip(
                    features,
                    self.charge_field_weights,
                    self.charge_field_parameter_scales,
                    strict=True,
                )
            )
            if self.config.charge_field_kernel_scale != 0
            else ()
        )
        raw_kernel = self.kernel_head(scalar).reshape(
            *scalar.shape[:2], self.config.local_rank, self.config.local_rank
        )
        kernel = self.config.local_kernel_scale * 0.5 * (raw_kernel + raw_kernel.transpose(-1, -2))
        radial_channels = self.config.radial_channels
        raw_isotropic_kernel = self.isotropic_kernel_head(scalar).reshape(
            *scalar.shape[:2],
            self.config.density_lmax + 1,
            radial_channels,
            radial_channels,
        )
        isotropic_kernel = (
            self.config.isotropic_kernel_scale
            * 0.5
            * (raw_isotropic_kernel + raw_isotropic_kernel.transpose(-1, -2))
        )
        global_charge_kernel = (
            self.config.global_charge_kernel_scale
            * torch.sum(
                self.global_charge_kernel_head(force_scalar).squeeze(-1), dim=-1
            )
            if self.config.global_charge_kernel_scale != 0
            else scalar.new_zeros(scalar.shape[0])
        )
        if self.config.force_isotropic_kernel_scale != 0:
            raw_force_isotropic_kernel = self.force_isotropic_kernel_head(
                force_scalar
            ).reshape(
                *force_scalar.shape[:2], 3, radial_channels, radial_channels
            )
            force_isotropic_kernel = (
                self.config.force_isotropic_kernel_scale
                * 0.5
                * (
                    raw_force_isotropic_kernel
                    + raw_force_isotropic_kernel.transpose(-1, -2)
                )
            )
        else:
            force_isotropic_kernel = scalar.new_empty(0)
        anisotropic_force_active = (
            self.config.force_anisotropic_kernel_scale != 0
            or self.config.force_pair_kernel_scale != 0
        )
        force_fields = (
            tuple(
                torch.einsum("bacm,qkc->baqkm", feature, weight.to(feature))
                for feature, weight in zip(
                    force_features, self.force_field_weights, strict=True
                )
            )
            if anisotropic_force_active
            else ()
        )
        if self.config.force_anisotropic_kernel_scale != 0:
            raw_force_kernel = self.force_kernel_head(force_scalar).reshape(
                *force_scalar.shape[:2],
                self.config.force_rank,
                self.config.force_rank,
            )
            force_kernel = (
                self.config.force_anisotropic_kernel_scale
                * 0.5
                * (raw_force_kernel + raw_force_kernel.transpose(-1, -2))
            )
        else:
            force_kernel = scalar.new_empty(0)
        atoms = scalar.shape[1]
        first, second = torch.triu_indices(atoms, atoms, offset=1, device=scalar.device)
        pair_displacement = positions_bohr[:, first] - positions_bohr[:, second]
        if cell_bohr is not None:
            cell = torch.as_tensor(
                cell_bohr,
                dtype=pair_displacement.dtype,
                device=pair_displacement.device,
            )
            if cell.ndim == 2:
                cell = cell.unsqueeze(0).expand(positions_bohr.shape[0], -1, -1)
            if cell.shape != (positions_bohr.shape[0], 3, 3):
                raise ValueError("periodic cell must have shape [3,3] or [batch,3,3]")
            fractional = torch.einsum(
                "bpi,bij->bpj", pair_displacement, torch.linalg.inv(cell)
            )
            # Search the 27 images adjacent to the rounded fractional image.
            # This is exact for a general triclinic cell, unlike componentwise
            # fractional wrapping.  The discrete selected image is detached;
            # the winning Cartesian displacement retains its exact geometry
            # derivative everywhere away from an image boundary.
            base = torch.round(fractional.detach())
            shifts = torch.tensor(
                list(itertools.product((-1.0, 0.0, 1.0), repeat=3)),
                dtype=fractional.dtype,
                device=fractional.device,
            )
            candidate_fractional = (
                fractional[:, :, None, :] - base[:, :, None, :] - shifts
            )
            candidate_cartesian = torch.einsum(
                "bpsk,bkj->bpsj", candidate_fractional, cell
            )
            selected_image = candidate_cartesian.detach().square().sum(-1).argmin(-1)
            pair_displacement = torch.gather(
                candidate_cartesian,
                2,
                selected_image[..., None, None].expand(-1, -1, 1, 3),
            ).squeeze(2)
        distance = torch.linalg.vector_norm(pair_displacement, dim=-1)
        if pair_diagnostics is None:
            # Make the compact-support cutoff computational rather than only
            # multiplying dense all-pair kernels by zero.  A native geometry
            # batch uses the union of its active pairs so the remaining pair
            # layout stays rectangular.  Omitting the other rows is exact for
            # the C2 envelope: its value and first two distance derivatives
            # vanish at the support boundary.  The diagnostic path deliberately
            # retains every pair so it can still detect a raw head that grows
            # outside the represented support.
            active_support = 0.0
            if self.config.pair_kernel_scale != 0:
                active_support = max(active_support, self.config.pair_cutoff_bohr)
            if self.config.force_pair_kernel_scale != 0:
                active_support = max(
                    active_support, self.config.force_pair_cutoff_bohr
                )
            if active_support == 0.0:
                active = torch.zeros_like(first, dtype=torch.bool)
            else:
                active = torch.any(distance < active_support, dim=0)
            first = first[active]
            second = second[active]
            distance = distance[:, active]
        # Equiformer features and learned heads run in FP32 even though the
        # qualified moving-grid coordinate boundary is FP64.
        scaled_distance = distance.to(scalar) / self.config.pair_cutoff_bohr
        pair_radial = torch.exp(
            -0.5
            * (
                (scaled_distance[..., None] - self.pair_radial_centers.to(scaled_distance))
                * max(self.config.pair_radial_channels - 1, 1)
            ).square()
        )
        if self.config.native_edge_pair_features:
            if precomputed_edge_scalars is None:
                raise ValueError("shared native edge scalars were not supplied")
            if precomputed_edge_scalars.shape[:3] != (
                positions_bohr.shape[0],
                atoms,
                atoms,
            ):
                raise ValueError("native edge scalar layout does not match geometry")
            pair_context = precomputed_edge_scalars[:, first, second].to(scalar)
        else:
            pair_context = torch.cat(
                (
                    scalar[:, first] + scalar[:, second],
                    compact_c2_absolute(
                        scalar[:, first] - scalar[:, second],
                        self.scalar_pair_difference_smoothing,
                    ),
                    pair_radial,
                ),
                dim=-1,
            )
        raw_pair_kernel = self.pair_kernel_head(pair_context).reshape(
            *pair_context.shape[:2], self.config.local_rank, self.config.local_rank
        )
        if self.config.pair_kernel_envelope == "legacy-cosine":
            # Checkpoints predating the screened physical pair operator were
            # fitted with this full-range cosine.  Keep the mode explicit so
            # strict state loading also preserves the represented function.
            cutoff = torch.where(
                scaled_distance < 1.0,
                0.5 * (torch.cos(torch.pi * scaled_distance) + 1.0),
                torch.zeros_like(scaled_distance),
            )
        elif self.config.pair_kernel_envelope == "screened-erfc":
            # Physical screened short-range envelope.  The only compact-
            # support modification is a C2 switch in the negligible tail.
            screening = torch.special.erfc(
                distance.to(scalar) / self.config.pair_screening_sigma_bohr
            )
            # A small finite-support floor is a controlled interpolation
            # between the strict complementary erfc prior (floor=0) and the
            # C2-only authority (floor=1).  It preserves the screened
            # near-field bias while allowing the learned operator to correct
            # residual intermediate-range error from the truncated analytic
            # multipoles.  The outer C2 factor still gives exact compact
            # support and a twice-continuously-differentiable cutoff.
            screening = self.config.pair_screening_floor + (
                1.0 - self.config.pair_screening_floor
            ) * screening
            cutoff = screening * _c2_pair_cutoff(
                distance.to(scalar), self.config.pair_cutoff_bohr
            )
        else:
            # Finite-support authority: preserve the identical learned pair
            # head and hard C2 locality, but remove the complementary erfc
            # range prior.  This is an explicit ablation, not the production
            # default.
            cutoff = _c2_pair_cutoff(
                distance.to(scalar), self.config.pair_cutoff_bohr
            )
        symmetric_raw_pair_kernel = 0.5 * (
            raw_pair_kernel + raw_pair_kernel.transpose(-1, -2)
        )
        pair_kernel = (
            self.config.pair_kernel_scale
            * cutoff[..., None, None]
            * symmetric_raw_pair_kernel
        )
        if pair_diagnostics is not None:
            # Retain only scalar summaries.  A full [B,pair,Q,Q] copy would
            # defeat the purpose of a cheap separation audit for large
            # systems.  The raw and enveloped Frobenius norms reveal whether
            # the pair head is compensating for a short erfc range by growing
            # anomalously at its tail.
            pair_diagnostics.update(
                distance_bohr=distance,
                pair_first=first,
                pair_second=second,
                envelope=cutoff,
                raw_frobenius=torch.linalg.matrix_norm(
                    symmetric_raw_pair_kernel, ord="fro"
                ),
                effective_frobenius=torch.linalg.matrix_norm(
                    pair_kernel, ord="fro"
                ),
            )
        if self.config.force_pair_kernel_scale != 0:
            force_scaled_distance = (
                distance.to(force_scalar) / self.config.force_pair_cutoff_bohr
            )
            force_pair_radial = torch.exp(
                -0.5
                * (
                    (
                        force_scaled_distance[..., None]
                        - self.force_pair_radial_centers.to(
                            force_scaled_distance
                        )
                    )
                    * max(self.config.force_pair_radial_channels - 1, 1)
                ).square()
            )
            force_pair_context = torch.cat(
                (
                    force_scalar[:, first] + force_scalar[:, second],
                    compact_c2_absolute(
                        force_scalar[:, first] - force_scalar[:, second],
                        self.scalar_pair_difference_smoothing,
                    ),
                    force_pair_radial,
                ),
                dim=-1,
            )
            raw_force_pair_kernel = self.force_pair_kernel_head(
                force_pair_context
            ).reshape(
                *force_pair_context.shape[:2],
                self.config.force_rank,
                self.config.force_rank,
            )
            force_pair_cutoff = torch.where(
                force_scaled_distance < 1.0,
                0.5 * (torch.cos(torch.pi * force_scaled_distance) + 1.0),
                torch.zeros_like(force_scaled_distance),
            )
            force_pair_kernel = (
                self.config.force_pair_kernel_scale
                * force_pair_cutoff[..., None, None]
                * 0.5
                * (
                    raw_force_pair_kernel
                    + raw_force_pair_kernel.transpose(-1, -2)
                )
            )
        else:
            force_pair_kernel = scalar.new_empty(0)
        coefficients = (
            tuple(head(scalar) for head in self.multipole_heads)
            if self.config.multipole_residual_scale != 0
            else tuple(
                scalar.new_zeros(*scalar.shape[:2], radial_channels)
                for _head in self.multipole_heads
            )
        )
        redistribution = torch.softmax(self.charge_redistribution(scalar).squeeze(-1), dim=-1)
        return (
            fields,
            point_kernel_coefficients,
            charge_field_coefficients,
            kernel,
            isotropic_kernel,
            global_charge_kernel,
            force_isotropic_kernel,
            force_fields,
            force_kernel,
            force_pair_kernel,
            pair_kernel,
            first,
            second,
            coefficients,
            redistribution,
        )

    def pair_kernel_diagnostics(
        self,
        positions_bohr: torch.Tensor,
        *,
        cell_bohr: torch.Tensor | None = None,
        precomputed_features: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
        precomputed_edge_scalars: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return distance-resolved learned-pair envelope diagnostics.

        The returned tensors retain the geometry graph when the caller asks
        for one.  Ordinary reporting should invoke this method under
        ``torch.no_grad()``.  Only pairwise scalar summaries are materialized;
        the rank-by-rank kernels are not copied.
        """

        diagnostics: dict[str, torch.Tensor] = {}
        self._geometry_outputs(
            positions_bohr,
            cell_bohr=cell_bohr,
            precomputed_features=precomputed_features,
            precomputed_edge_scalars=precomputed_edge_scalars,
            pair_diagnostics=diagnostics,
        )
        return diagnostics

    def _multipoles(
        self,
        pooled: tuple[torch.Tensor, ...],
        coefficients: tuple[torch.Tensor, ...],
        redistribution: torch.Tensor,
        integrated_density: torch.Tensor,
    ) -> AtomicMultipoles:
        residual_scale = self.config.multipole_residual_scale
        effective = []
        for degree, (feature, coefficient) in enumerate(zip(pooled, coefficients, strict=True)):
            physical = torch.zeros_like(coefficient)
            physical[..., self.radial.physical_channel(degree)] = 1.0
            mixed = physical + residual_scale * (coefficient - physical)
            effective.append(
                self.radial.physical_moment_scale(degree)
                * torch.einsum("bak,bakm->bam", mixed, feature)
            )
        raw_population = effective[0].squeeze(-1)
        correction = integrated_density - raw_population.sum(dim=-1)
        populations = raw_population + redistribution * correction[:, None]
        cartesian = []
        for degree, spherical in enumerate(effective[1:], start=1):
            mapping = getattr(
                self,
                self._multipole_cartesian_map_names[degree],
            ).to(spherical)
            cartesian.append(
                (spherical @ mapping).reshape(
                    spherical.shape[:-1] + (3,) * degree
                )
            )
        dipoles = cartesian[0]
        quadrupoles = cartesian[1]
        zeros = torch.zeros_like(populations)
        return AtomicMultipoles(
            populations=populations,
            dipoles=dipoles,
            quadrupoles=quadrupoles,
            raw_population_logits=raw_population,
            dipole_bound_fraction=zeros,
            quadrupole_bound_fraction=zeros,
            higher_moments=tuple(cartesian[2:]),
        )

    def _multipole_feature_adjoint(
        self,
        multipoles: AtomicMultipoles,
        long_range_energy: torch.Tensor,
        pooled: tuple[torch.Tensor, ...],
        coefficients: tuple[torch.Tensor, ...],
        redistribution: torch.Tensor,
        *,
        integrated_density_from_feature: bool,
        create_graph: bool,
        precomputed_moment_bars: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Apply the exact transpose of the linear density-to-multipole map.

        Autograd is retained only for the tiny analytic LES map from atomic
        multipoles to energy.  The much larger density-feature transpose is
        written explicitly, as required by the learned-J operator contract.
        """

        cartesian_moments = multipoles.cartesian_moments()
        if precomputed_moment_bars is None:
            moment_bars = torch.autograd.grad(
                long_range_energy.sum(),
                cartesian_moments,
                create_graph=create_graph,
                retain_graph=True,
                allow_unused=True,
            )
            moment_bars = tuple(
                torch.zeros_like(moment) if bar is None else bar
                for moment, bar in zip(
                    cartesian_moments, moment_bars, strict=True
                )
            )
        else:
            if len(precomputed_moment_bars) != len(cartesian_moments):
                raise ValueError("precomputed multipole adjoint rank mismatch")
            moment_bars = tuple(
                bar.to(moment)
                for moment, bar in zip(
                    cartesian_moments,
                    precomputed_moment_bars,
                    strict=True,
                )
            )
        population_bar = moment_bars[0]

        residual_scale = self.config.multipole_residual_scale
        effective_coefficients = []
        for degree, coefficient in enumerate(coefficients):
            physical = torch.zeros_like(coefficient)
            physical[..., self.radial.physical_channel(degree)] = 1.0
            effective_coefficients.append(physical + residual_scale * (coefficient - physical))

        # Charge conservation is an affine linear map in feature space:
        # p_a = raw_a + s_a (N - sum_b raw_b).  Apply its exact transpose.
        redistributed_bar = torch.sum(population_bar * redistribution, dim=-1, keepdim=True)
        raw_population_bar = population_bar - redistributed_bar
        integrated_density_bar = redistributed_bar.squeeze(-1)
        population_feature_bar = torch.einsum(
            "bak,ba->bak",
            effective_coefficients[0],
            raw_population_bar,
        )[..., None]
        if integrated_density_from_feature:
            population_feature_bar = population_feature_bar.clone()
            population_feature_bar[..., 0, 0] = (
                population_feature_bar[..., 0, 0] + integrated_density_bar[:, None]
            )

        feature_bars = [population_feature_bar.to(pooled[0])]
        for degree, cartesian_bar in enumerate(moment_bars[1:], start=1):
            mapping = getattr(
                self,
                self._multipole_cartesian_map_names[degree],
            ).to(cartesian_bar)
            spherical_bar = cartesian_bar.reshape(
                cartesian_bar.shape[:2] + (-1,)
            ) @ mapping.mT
            feature_bars.append(
                self.radial.physical_moment_scale(degree)
                * torch.einsum(
                    "bak,bam->bakm",
                    effective_coefficients[degree],
                    spherical_bar,
                ).to(pooled[degree])
            )
        return tuple(feature_bars)

    def forward(
        self,
        density: torch.Tensor,
        prepared: PreparedGridBatch,
        *,
        total_electron_count: torch.Tensor | None = None,
        occupied_orbitals: torch.Tensor | None = None,
        virtual_orbitals: torch.Tensor | None = None,
        valence_virtual_orbitals: torch.Tensor | None = None,
        reference_density: torch.Tensor | None = None,
        kinetic_density: torch.Tensor | None = None,
        create_potential_graph: bool = True,
        compute_potential: bool = True,
        include_periodic_reference: bool = True,
        precomputed_periodic_reference: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_features: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
        precomputed_edge_scalars: torch.Tensor | None = None,
        precomputed_point_basis: tuple[
            tuple[torch.Tensor, ...], torch.Tensor
        ] | None = None,
        precomputed_geometry_outputs: tuple | None = None,
        precomputed_long_range=None,
        cell_bohr: torch.Tensor | None = None,
    ) -> DensitySpaceHartreeEvaluation:
        if density.ndim != 2:
            raise ValueError("point density must have shape [batch,points]")
        batch, points = density.shape
        energy_accumulation_dtype = (
            torch.float64
            if os.environ.get("NAO_HXC_ENERGY_ACCUMULATION_FP64", "0")
            == "1"
            else density.dtype
        )
        if prepared.grid_weights.numel() == points:
            shared_grid_weights = prepared.grid_weights.reshape(1, points).expand(
                batch, -1
            )
        else:
            shared_grid_weights = prepared.grid_weights.reshape(batch, points)
        molecular_density = density
        periodic_reference_potential = torch.zeros_like(molecular_density)
        if self.free_atom_reference is None:
            reference_density = torch.zeros_like(molecular_density)
            reference_potential = torch.zeros_like(molecular_density)
            reference_energy = molecular_density.new_zeros(
                batch, dtype=energy_accumulation_dtype
            )
            reference_cross_energy = molecular_density.new_zeros(
                batch, dtype=energy_accumulation_dtype
            )
            deformation_density = molecular_density
        else:
            if reference_density is None:
                reference_density = self.free_atom_reference.density(
                    prepared.coordinates,
                    prepared.positions,
                    self.atomic_numbers,
                ).to(molecular_density)
            else:
                reference_density = reference_density.to(molecular_density)
                if reference_density.shape != molecular_density.shape:
                    raise ValueError(
                        "reference density must match the sampled molecular "
                        f"density: reference={tuple(reference_density.shape)} "
                        f"molecular={tuple(molecular_density.shape)}"
                    )
            deformation_density = molecular_density - reference_density
            if self.config.external_neutral_atom_reference:
                # The exact AO promolecular Coulomb operator is applied
                # outside this sparse observation-grid model.  Returning
                # only the deformation response avoids evaluating the very
                # large <delta n, v0> cancellation as a moving 16/8
                # quadrature while retaining the same samples for every ML
                # and multipole feature.
                reference_potential = torch.zeros_like(molecular_density)
                reference_energy = molecular_density.new_zeros(
                    batch, dtype=energy_accumulation_dtype
                )
                reference_cross_energy = molecular_density.new_zeros(
                    batch, dtype=energy_accumulation_dtype
                )
            else:
                reference_potential = self.free_atom_reference.potential(
                    prepared.coordinates,
                    prepared.positions,
                    self.atomic_numbers,
                ).to(molecular_density)
                reference_energy = (
                    self.free_atom_pair_table.energy(
                        prepared.positions,
                        self.atomic_numbers,
                        include_self=True,
                    )
                    if self.free_atom_pair_table is not None
                    else self.free_atom_reference.promolecular_hartree_energy(
                        prepared.positions,
                        self.atomic_numbers,
                        angular_points=self.config.neutral_atom_angular_points,
                        include_self=True,
                        pair_block=self.config.neutral_atom_pair_block,
                    )
                )
                reference_cross_energy = torch.sum(
                    shared_grid_weights.to(deformation_density)
                    * deformation_density
                    * reference_potential,
                    dim=-1,
                    dtype=energy_accumulation_dtype,
                )
        density = deformation_density
        if precomputed_point_basis is None:
            pooled, point_basis, lengths = self.pool(
                deformation_density, prepared
            )
        else:
            point_basis, lengths = precomputed_point_basis
            pooled = self.pool.pool_from_point_basis(
                deformation_density,
                prepared,
                point_basis,
                lengths,
            )
        # Frozen-geometry periodic SCF uses the closed-form reciprocal-moment
        # transpose below and every learned local/pair transpose is explicit.
        # In that qualified inference path, making each pooled feature a leaf
        # builds an otherwise unused autograd tape on every Fock evaluation.
        # Preserve an existing geometry/training graph verbatim, and retain
        # feature autograd only for the generic long-range transpose paths
        # that still need it.
        analytic_periodic_moment_adjoint = (
            compute_potential
            and not create_potential_graph
            and cell_bohr is not None
            and not any(value.requires_grad for value in pooled)
            and not (
                self.config.periodic_joint_neutral_reference
                and self.config.periodic_reference_couple_to_multipoles
            )
            and os.environ.get(
                "NAO_ANALYTIC_PERIODIC_MULTIPOLE_ADJOINT", "1"
            )
            == "1"
        )
        needs_pooled_feature_autograd = (
            compute_potential and not analytic_periodic_moment_adjoint
        )
        work = tuple(
            value
            if value.requires_grad
            else (
                value.detach().requires_grad_(True)
                if needs_pooled_feature_autograd
                else value.detach()
            )
            for value in pooled
        )
        local_work = tuple(
            _soft_bound_irrep(normalized, self.config.local_high_degree_soft_bound)
            if degree >= 3 and self.config.local_high_degree_soft_bound > 0
            else normalized
            for degree, normalized in enumerate(
                feature / scale.to(feature)[None, :, :, None]
                for feature, scale in zip(
                    work,
                    self.local_feature_scales,
                    strict=True,
                )
            )
        )
        if (
            self.kinetic_pair_irrep is None
            and self.density_kinetic_transport is None
        ):
            kinetic_pair_irrep_energy = molecular_density.new_zeros(
                batch, dtype=energy_accumulation_dtype
            )
            kinetic_pair_irrep_feature_adjoint = None
            density_kinetic_transport_energy = molecular_density.new_zeros(
                batch, dtype=energy_accumulation_dtype
            )
            density_kinetic_density_adjoint = None
            density_kinetic_tau_adjoint = None
            kinetic_pooled = None
        else:
            if kinetic_density is None or kinetic_density.shape != density.shape:
                raise ValueError(
                    "kinetic-density exchange requires a [batch,points] "
                    "kinetic-density deformation"
                )
            if cell_bohr is not None:
                raise NotImplementedError(
                    "kinetic-density exchange is not yet periodic"
                )
            kinetic_pooled = self.pool.pool_from_point_basis(
                kinetic_density,
                prepared,
                point_basis,
                lengths,
            )
            kinetic_work = tuple(
                feature / scale.to(feature)[None, :, :, None]
                for feature, scale in zip(
                    kinetic_pooled,
                    self.local_feature_scales,
                    strict=True,
                )
            )
            if self.kinetic_pair_irrep is None:
                kinetic_pair_irrep_energy = molecular_density.new_zeros(
                    batch, dtype=energy_accumulation_dtype
                )
                kinetic_pair_irrep_feature_adjoint = None
            else:
                kinetic_pair_irrep_energy = (
                    self.config.kinetic_pair_irrep_scale
                    * self.kinetic_pair_irrep(
                        kinetic_work, prepared.positions
                    )
                ).to(dtype=energy_accumulation_dtype)
                kinetic_pair_irrep_feature_adjoint = (
                    torch.autograd.grad(
                        kinetic_pair_irrep_energy.sum(),
                        kinetic_pooled,
                        create_graph=create_potential_graph,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    if compute_potential
                    else None
                )
            if self.density_kinetic_transport is None:
                density_kinetic_transport_energy = molecular_density.new_zeros(
                    batch, dtype=energy_accumulation_dtype
                )
                density_kinetic_density_adjoint = None
                density_kinetic_tau_adjoint = None
            else:
                joint_work = tuple(
                    torch.cat((density_feature, kinetic_feature), dim=2)
                    for density_feature, kinetic_feature in zip(
                        local_work, kinetic_work, strict=True
                    )
                )
                density_kinetic_transport_energy = (
                    self.config.density_kinetic_transport_scale
                    * self.density_kinetic_transport(
                        joint_work, prepared.positions
                    )
                ).to(dtype=energy_accumulation_dtype)
                if compute_potential:
                    joint_adjoints = torch.autograd.grad(
                        density_kinetic_transport_energy.sum(),
                        (*work, *kinetic_pooled),
                        create_graph=create_potential_graph,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    split = len(work)
                    density_kinetic_density_adjoint = joint_adjoints[:split]
                    density_kinetic_tau_adjoint = joint_adjoints[split:]
                else:
                    density_kinetic_density_adjoint = None
                    density_kinetic_tau_adjoint = None
        if self.density_message is None:
            density_message_energy = molecular_density.new_zeros(
                batch, dtype=energy_accumulation_dtype
            )
            density_message_feature_adjoint = None
        else:
            if cell_bohr is not None:
                raise NotImplementedError(
                    "density-message exchange is not yet periodic"
                )
            message_features = work if self.config.density_message_raw_pooled else local_work
            message_energy = (
                self.density_message.reference_centered_forward(
                    message_features,
                    prepared.positions,
                )
                if self.config.density_message_reference_centered
                else self.density_message(message_features, prepared.positions)
            )
            density_message_energy = (
                self.config.density_message_scale
                * getattr(self, "density_message_calibration", 1.0)
                * message_energy
            ).to(dtype=energy_accumulation_dtype)
            density_message_feature_adjoint = (
                torch.autograd.grad(
                    density_message_energy.sum(),
                    work,
                    create_graph=create_potential_graph,
                    retain_graph=True,
                    allow_unused=True,
                )
                if compute_potential
                else None
            )
        if self.density_equivariant_message is None:
            density_equivariant_message_energy = molecular_density.new_zeros(
                batch, dtype=energy_accumulation_dtype
            )
            density_equivariant_message_feature_adjoint = None
        else:
            if cell_bohr is not None:
                raise NotImplementedError(
                    "equivariant density-message exchange is not yet periodic"
                )
            density_equivariant_message_energy = (
                self.config.density_equivariant_message_scale
                * self.density_equivariant_message(
                    local_work,
                    prepared.positions,
                )
            ).to(dtype=energy_accumulation_dtype)
            density_equivariant_message_feature_adjoint = (
                torch.autograd.grad(
                    density_equivariant_message_energy.sum(),
                    work,
                    create_graph=create_potential_graph,
                    retain_graph=True,
                    allow_unused=True,
                )
                if compute_potential
                else None
            )
        if self.density_transport is None:
            density_transport_energy = molecular_density.new_zeros(
                batch, dtype=energy_accumulation_dtype
            )
            density_transport_feature_adjoint = None
        else:
            if cell_bohr is not None:
                raise NotImplementedError(
                    "linear density-transport exchange is not yet periodic"
                )
            density_transport_energy = (
                self.config.density_transport_scale
                * getattr(self, "density_transport_calibration", 1.0)
                * self.density_transport(local_work, prepared.positions)
            ).to(dtype=energy_accumulation_dtype)
            density_transport_feature_adjoint = (
                torch.autograd.grad(
                    density_transport_energy.sum(),
                    work,
                    create_graph=create_potential_graph,
                    retain_graph=True,
                    allow_unused=True,
                )
                if compute_potential
                else None
            )
        if self.density_pair_irrep is None:
            density_pair_irrep_energy = molecular_density.new_zeros(
                batch, dtype=energy_accumulation_dtype
            )
            density_pair_irrep_feature_adjoint = None
        else:
            if cell_bohr is not None:
                raise NotImplementedError(
                    "irrep-resolved density-pair exchange is not yet periodic"
                )
            density_pair_irrep_energy = (
                self.config.density_pair_irrep_scale
                * self.density_pair_irrep(local_work, prepared.positions)
            ).to(dtype=energy_accumulation_dtype)
            density_pair_irrep_feature_adjoint = (
                torch.autograd.grad(
                    density_pair_irrep_energy.sum(),
                    work,
                    create_graph=create_potential_graph,
                    retain_graph=True,
                    allow_unused=True,
                )
                if compute_potential
                else None
            )
        (
            fields,
            point_kernel_coefficients,
            charge_field_coefficients,
            kernel,
            isotropic_kernel,
            global_charge_kernel,
            force_isotropic_kernel,
            force_fields,
            force_kernel,
            force_pair_kernel,
            pair_kernel,
            pair_first,
            pair_second,
            multipole_coefficients,
            redistribution,
        ) = (
            self._geometry_outputs(
                prepared.positions,
                cell_bohr=cell_bohr,
                precomputed_features=precomputed_features,
                precomputed_edge_scalars=precomputed_edge_scalars,
            )
            if precomputed_geometry_outputs is None
            else precomputed_geometry_outputs
        )
        local_coordinates = sum(
            torch.einsum("baqkm,bakm->baq", field, feature)
            for field, feature in zip(fields, local_work[: len(fields)], strict=True)
        )
        local_adjoint = torch.einsum("baqr,bar->baq", kernel, local_coordinates)
        local_energy = 0.5 * torch.sum(
            local_coordinates * local_adjoint,
            dim=(-1, -2),
            dtype=energy_accumulation_dtype,
        )
        local_energy = (
            local_energy
            + density_message_energy
            + density_equivariant_message_energy
            + density_transport_energy
            + density_pair_irrep_energy
            + kinetic_pair_irrep_energy
            + density_kinetic_transport_energy
        )
        if self.config.point_diagonal_kernel_scale != 0:
            point_kernel = self.pool.backproject(
                point_kernel_coefficients,
                point_basis[: len(point_kernel_coefficients)],
                lengths,
                batch=batch,
                points=points,
            )
            point_diagonal_potential = (
                self.config.point_diagonal_kernel_scale * point_kernel * density
            )
            local_energy = local_energy + 0.5 * torch.sum(
                shared_grid_weights.to(density)
                * density
                * point_diagonal_potential,
                dim=-1,
                dtype=energy_accumulation_dtype,
            )
        else:
            point_diagonal_potential = torch.zeros_like(density)
        for degree, feature in enumerate(local_work):
            isotropic_adjoint = torch.einsum(
                "bakr,barm->bakm",
                isotropic_kernel[:, :, degree],
                feature,
            )
            local_energy = local_energy + 0.5 * torch.sum(
                feature * isotropic_adjoint,
                dim=(-1, -2, -3),
                dtype=energy_accumulation_dtype,
            )
        if pair_first.numel() != 0 and self.config.pair_kernel_scale != 0:
            pair_adjoint = torch.einsum(
                "bpor,bpr->bpo",
                pair_kernel,
                local_coordinates[:, pair_second],
            )
            local_energy = local_energy + torch.sum(
                local_coordinates[:, pair_first] * pair_adjoint,
                dim=(-1, -2),
                dtype=energy_accumulation_dtype,
            )
            local_adjoint = local_adjoint.index_add(1, pair_first, pair_adjoint)
            local_adjoint = local_adjoint.index_add(
                1,
                pair_second,
                torch.einsum(
                    "bpor,bpo->bpr",
                    pair_kernel,
                    local_coordinates[:, pair_first],
                ),
            )
        # The first l=0/radial channel is exactly the integral of the grid
        # density.  Express charge conservation through that pooled feature
        # so its adjoint is included in the single feature backprojection.
        integrated_density_from_feature = total_electron_count is None
        if integrated_density_from_feature:
            integrated_density = work[0][..., 0, 0].sum(dim=-1)
        else:
            total_electron_count = torch.as_tensor(
                total_electron_count,
                dtype=work[0].dtype,
                device=work[0].device,
            )
            if total_electron_count.ndim == 0:
                total_electron_count = total_electron_count.expand(batch)
            if total_electron_count.shape != (batch,):
                raise ValueError("total electron count must be scalar or have shape [batch]")
            integrated_density = total_electron_count
            if self.free_atom_reference is not None:
                integrated_density = integrated_density - self.reference_electron_count.to(
                    integrated_density
                )
        normalized_charge = integrated_density / self.reference_electron_count.to(
            integrated_density
        )
        if self.config.charge_field_kernel_scale != 0:
            charge_field_overlap = sum(
                torch.sum(
                    coefficient * feature,
                    dim=(-1, -2, -3),
                    dtype=energy_accumulation_dtype,
                )
                for coefficient, feature in zip(
                    charge_field_coefficients,
                    local_work[: len(charge_field_coefficients)],
                    strict=True,
                )
            )
            charge_field_energy = (
                self.config.charge_field_kernel_scale
                * normalized_charge
                * charge_field_overlap
            )
        else:
            charge_field_overlap = torch.zeros_like(normalized_charge)
            charge_field_energy = torch.zeros_like(normalized_charge)
        global_charge_energy = 0.5 * global_charge_kernel * normalized_charge.square()
        force_residual_energy = torch.zeros_like(global_charge_energy)
        if self.config.force_isotropic_kernel_scale != 0:
            for degree, feature in enumerate(local_work[:3]):
                force_isotropic_adjoint = torch.einsum(
                    "bakr,barm->bakm",
                    force_isotropic_kernel[:, :, degree],
                    feature,
                )
                force_residual_energy = force_residual_energy + 0.5 * torch.sum(
                    feature * force_isotropic_adjoint,
                    dim=(-1, -2, -3),
                    dtype=energy_accumulation_dtype,
                )
        anisotropic_force_active = (
            self.config.force_anisotropic_kernel_scale != 0
            or self.config.force_pair_kernel_scale != 0
        )
        if anisotropic_force_active:
            force_coordinates = sum(
                torch.einsum("baqkm,bakm->baq", field, feature)
                for field, feature in zip(
                    force_fields,
                    local_work[: len(force_fields)],
                    strict=True,
                )
            )
        else:
            force_coordinates = None
        if self.config.force_anisotropic_kernel_scale != 0:
            force_coordinate_adjoint = torch.einsum(
                "baqr,bar->baq", force_kernel, force_coordinates
            )
            force_residual_energy = force_residual_energy + 0.5 * torch.sum(
                force_coordinates * force_coordinate_adjoint,
                dim=(-1, -2),
                dtype=energy_accumulation_dtype,
            )
        elif self.config.force_pair_kernel_scale != 0:
            force_coordinate_adjoint = torch.zeros_like(force_coordinates)
        else:
            force_coordinate_adjoint = None
        if pair_first.numel() != 0 and self.config.force_pair_kernel_scale != 0:
            force_pair_adjoint = torch.einsum(
                "bpor,bpr->bpo",
                force_pair_kernel,
                force_coordinates[:, pair_second],
            )
            force_residual_energy = force_residual_energy + torch.sum(
                force_coordinates[:, pair_first] * force_pair_adjoint,
                dim=(-1, -2),
                dtype=energy_accumulation_dtype,
            )
            force_coordinate_adjoint = force_coordinate_adjoint.index_add(
                1, pair_first, force_pair_adjoint
            )
            force_coordinate_adjoint = force_coordinate_adjoint.index_add(
                1,
                pair_second,
                torch.einsum(
                    "bpor,bpo->bpr",
                    force_pair_kernel,
                    force_coordinates[:, pair_first],
                ),
            )
        multipoles = self._multipoles(
            work[: len(multipole_coefficients)],
            multipole_coefficients,
            redistribution,
            integrated_density,
        )
        precomputed_multipole_moment_bars = None
        if cell_bohr is None:
            if self.config.long_range_energy_scale == 0.0:
                # Retain an explicit zero dependency on the moments so the
                # common analytic-adjoint path remains valid and returns zero
                # bars without evaluating the Coulomb baseline.
                long_range_energy = 0.0 * multipoles.populations.sum(dim=-1)
            else:
                long_range_energy = (
                    self.config.long_range_energy_scale
                    * (self.long_range if precomputed_long_range is None else precomputed_long_range)(
                        multipoles,
                        prepared.positions,
                        self.atomic_numbers,
                    )
                )
        else:
            if self.periodic_long_range is None:
                raise ValueError(
                    "a periodic cell was supplied without periodic_long_range config"
                )
            if (
                self.config.periodic_joint_neutral_reference
                and self.config.periodic_reference_couple_to_multipoles
            ):
                if not include_periodic_reference:
                    raise ValueError(
                        "a coupled periodic reference cannot be externalized "
                        "from the learned multipole energy"
                    )
                (
                    multipole_long_range_energy,
                    long_range_energy,
                    periodic_reference_energy,
                    periodic_reference_cross_energy,
                ) = self.periodic_long_range.energy_components(
                    multipoles,
                    prepared.positions,
                    cell_bohr,
                )
                reference_energy = reference_energy + periodic_reference_energy.to(
                    reference_energy
                )
                reference_cross_energy = (
                    reference_cross_energy
                    + periodic_reference_cross_energy.to(reference_cross_energy)
                )
            else:
                if analytic_periodic_moment_adjoint:
                    (
                        long_range_energy,
                        precomputed_multipole_moment_bars,
                    ) = self.periodic_long_range.energy_and_moment_adjoint_inference(
                        multipoles,
                        prepared.positions,
                        cell_bohr,
                    )
                else:
                    long_range_energy = self.periodic_long_range(
                        multipoles,
                        prepared.positions,
                        cell_bohr,
                    )
                multipole_long_range_energy = long_range_energy
            if (
                self.config.periodic_joint_neutral_reference
                and not self.config.periodic_reference_couple_to_multipoles
                and include_periodic_reference
            ):
                if precomputed_periodic_reference is None:
                    (
                        periodic_reference_energy,
                        periodic_reference_potential,
                    ) = self.periodic_long_range.spherical_reference_energy_potential(
                        prepared.positions,
                        prepared.coordinates,
                        cell_bohr,
                    )
                else:
                    periodic_reference_energy, periodic_reference_potential = (
                        precomputed_periodic_reference
                    )
                    periodic_reference_energy = periodic_reference_energy.to(
                        reference_energy
                    )
                    periodic_reference_potential = periodic_reference_potential.to(
                        deformation_density
                    )
                    if periodic_reference_energy.shape != reference_energy.shape:
                        raise ValueError(
                            "precomputed periodic reference energy has the wrong shape"
                        )
                    if periodic_reference_potential.shape != deformation_density.shape:
                        raise ValueError(
                            "precomputed periodic reference potential has the wrong shape"
                        )
                periodic_reference_potential = (
                    periodic_reference_potential.to(deformation_density)
                )
                reference_energy = reference_energy + periodic_reference_energy.to(
                    reference_energy
                )
                reference_cross_energy = reference_cross_energy + torch.sum(
                    shared_grid_weights.to(
                        deformation_density
                    )
                    * deformation_density
                    * periodic_reference_potential,
                    dim=-1,
                    dtype=energy_accumulation_dtype,
                )
        if self.config.analytic_penetration_scale != 0:
            if cell_bohr is not None:
                raise NotImplementedError(
                    "analytic real-space penetration subtraction is not periodic"
                )
            atoms = prepared.positions.shape[1]
            first, second = torch.triu_indices(
                atoms,
                atoms,
                offset=1,
                device=prepared.positions.device,
            )
            distance = torch.linalg.vector_norm(
                prepared.positions[:, first] - prepared.positions[:, second],
                dim=-1,
            )
            penetration_weight = _c2_pair_cutoff(distance, self.config.analytic_pair_cutoff_bohr)
            long_range_energy = long_range_energy - (
                self.config.analytic_penetration_scale
                * self.long_range(
                    multipoles,
                    prepared.positions,
                    self.atomic_numbers,
                    pair_weights=penetration_weight,
                    include_self=False,
                )
            )
        if self.analytic_self is None:
            analytic_self_energy = torch.zeros_like(long_range_energy)
            analytic_pair_energy = torch.zeros_like(long_range_energy)
            analytic_self_potential = torch.zeros_like(density)
            analytic_self_moment_adjoints: tuple[torch.Tensor, ...] = ()
        else:
            physical_self_moments = tuple(
                self.radial.physical_moment_scale(degree)
                * work[degree][
                    ...,
                    self.radial.physical_channel(degree),
                    :,
                ]
                for degree in range(self.config.analytic_self_lmax + 1)
            )
            (
                raw_analytic_self_energy,
                raw_analytic_pair_energy,
                analytic_self_potential,
                raw_analytic_self_moment_adjoints,
            ) = self.analytic_self(
                density,
                prepared,
                physical_self_moments,
                self_scale=self.config.analytic_self_scale,
                pair_l0_scale=self.config.analytic_pair_l0_scale,
                pair_scale=(
                    self.config.analytic_penetration_scale
                    if self.config.analytic_penetration_scale != 0
                    else self.config.analytic_pair_scale
                ),
                pair_cutoff_bohr=self.config.analytic_pair_cutoff_bohr,
            )
            analytic_self_energy = raw_analytic_self_energy
            analytic_pair_energy = raw_analytic_pair_energy
            analytic_self_moment_adjoints = raw_analytic_self_moment_adjoints
        energy = sum(
            component.to(dtype=energy_accumulation_dtype)
            for component in (
                reference_energy,
                reference_cross_energy,
                local_energy,
                charge_field_energy,
                global_charge_energy,
                force_residual_energy,
                long_range_energy,
                analytic_self_energy,
                analytic_pair_energy,
            )
        )
        j_ov = None
        j_valence_vv = None
        if compute_potential:
            feature_adjoint = []
            for degree, feature in enumerate(local_work):
                adjoint = (
                    torch.einsum(
                        "baqkm,baq->bakm",
                        fields[degree],
                        local_adjoint,
                    )
                    if degree < len(fields)
                    else torch.zeros_like(feature)
                )
                adjoint = adjoint + torch.einsum(
                    "bakr,barm->bakm",
                    isotropic_kernel[:, :, degree],
                    feature,
                )
                if (
                    degree < 3
                    and self.config.force_isotropic_kernel_scale != 0
                ):
                    adjoint = adjoint + torch.einsum(
                        "bakr,barm->bakm",
                        force_isotropic_kernel[:, :, degree],
                        feature,
                    )
                if degree < len(force_fields) and anisotropic_force_active:
                    adjoint = adjoint + torch.einsum(
                        "baqkm,baq->bakm",
                        force_fields[degree],
                        force_coordinate_adjoint,
                    )
                if degree < len(charge_field_coefficients):
                    adjoint = adjoint + (
                        self.config.charge_field_kernel_scale
                        * normalized_charge[:, None, None, None]
                        * charge_field_coefficients[degree]
                    )
                # ``adjoint`` is with respect to the normalized learned-local
                # feature.  Convert it back to the raw pooled-moment convention
                # before adding the exact long-range physical adjoint.
                scale = self.local_feature_scales[degree].to(adjoint)[
                    None, :, :, None
                ]
                if degree >= 3 and self.config.local_high_degree_soft_bound > 0:
                    adjoint = _soft_bound_irrep_adjoint(
                        work[degree] / scale,
                        adjoint,
                        self.config.local_high_degree_soft_bound,
                    )
                feature_adjoint.append(adjoint / scale)
                if density_message_feature_adjoint is not None:
                    message_adjoint = density_message_feature_adjoint[degree]
                    if message_adjoint is not None:
                        feature_adjoint[-1] = (
                            feature_adjoint[-1] + message_adjoint.to(adjoint)
                        )
                if density_equivariant_message_feature_adjoint is not None:
                    equivariant_message_adjoint = (
                        density_equivariant_message_feature_adjoint[degree]
                    )
                    if equivariant_message_adjoint is not None:
                        feature_adjoint[-1] = (
                            feature_adjoint[-1]
                            + equivariant_message_adjoint.to(adjoint)
                        )
                if density_transport_feature_adjoint is not None:
                    transport_adjoint = density_transport_feature_adjoint[degree]
                    if transport_adjoint is not None:
                        feature_adjoint[-1] = (
                            feature_adjoint[-1] + transport_adjoint.to(adjoint)
                        )
                if density_kinetic_density_adjoint is not None:
                    joint_density_adjoint = density_kinetic_density_adjoint[degree]
                    if joint_density_adjoint is not None:
                        feature_adjoint[-1] = (
                            feature_adjoint[-1]
                            + joint_density_adjoint.to(adjoint)
                        )
                if density_pair_irrep_feature_adjoint is not None:
                    pair_irrep_adjoint = density_pair_irrep_feature_adjoint[degree]
                    if pair_irrep_adjoint is not None:
                        feature_adjoint[-1] = (
                            feature_adjoint[-1]
                            + pair_irrep_adjoint.to(adjoint)
                        )
            for degree, moment_adjoint in enumerate(analytic_self_moment_adjoints):
                channel = self.radial.physical_channel(degree)
                feature_adjoint[degree] = feature_adjoint[degree].clone()
                feature_adjoint[degree][..., channel, :] = (
                    feature_adjoint[degree][..., channel, :]
                    + self.radial.physical_moment_scale(degree) * moment_adjoint
                )
            if self.config.charge_field_kernel_scale != 0:
                charge_field_charge_adjoint = (
                    self.config.charge_field_kernel_scale
                    * charge_field_overlap
                    / self.reference_electron_count.to(charge_field_overlap)
                )
                feature_adjoint[0] = feature_adjoint[0].clone()
                feature_adjoint[0][..., 0, 0] = (
                    feature_adjoint[0][..., 0, 0]
                    + charge_field_charge_adjoint[:, None]
                )
            if self.config.global_charge_kernel_scale != 0:
                charge_adjoint = (
                    global_charge_kernel
                    * normalized_charge
                    / self.reference_electron_count.to(normalized_charge)
                )
                feature_adjoint[0] = feature_adjoint[0].clone()
                feature_adjoint[0][..., 0, 0] = (
                    feature_adjoint[0][..., 0, 0] + charge_adjoint[:, None]
                )
            multipole_adjoint = self._multipole_feature_adjoint(
                multipoles,
                (
                    multipole_long_range_energy
                    if cell_bohr is not None
                    else long_range_energy
                ),
                work[: self.config.long_range.maximum_degree + 1],
                multipole_coefficients,
                redistribution,
                integrated_density_from_feature=integrated_density_from_feature,
                create_graph=create_potential_graph,
                precomputed_moment_bars=precomputed_multipole_moment_bars,
            )
            for degree in range(len(multipole_adjoint)):
                feature_adjoint[degree] = (
                    feature_adjoint[degree] + multipole_adjoint[degree]
                )
            feature_adjoint = tuple(feature_adjoint)
            potential = self.pool.backproject(
                feature_adjoint,
                point_basis,
                lengths,
                batch=batch,
                points=points,
            )
            potential = (
                reference_potential
                + periodic_reference_potential
                + potential
                + point_diagonal_potential
                + analytic_self_potential
            )
            if (
                kinetic_pair_irrep_feature_adjoint is None
                and density_kinetic_tau_adjoint is None
            ):
                kinetic_potential = None
            else:
                kinetic_adjoint = tuple(
                    (
                        torch.zeros_like(feature)
                        if pair_adjoint is None and joint_adjoint is None
                        else (
                            (torch.zeros_like(feature) if pair_adjoint is None else pair_adjoint)
                            + (torch.zeros_like(feature) if joint_adjoint is None else joint_adjoint)
                        )
                    )
                    for feature, pair_adjoint, joint_adjoint in zip(
                        kinetic_pooled,
                        (
                            (None,) * len(kinetic_pooled)
                            if kinetic_pair_irrep_feature_adjoint is None
                            else kinetic_pair_irrep_feature_adjoint
                        ),
                        (
                            (None,) * len(kinetic_pooled)
                            if density_kinetic_tau_adjoint is None
                            else density_kinetic_tau_adjoint
                        ),
                        strict=True,
                    )
                )
                kinetic_potential = self.pool.backproject(
                    kinetic_adjoint,
                    point_basis,
                    lengths,
                    batch=batch,
                    points=points,
                )
            weighted_potential = potential * shared_grid_weights.to(potential)
            if occupied_orbitals is not None and virtual_orbitals is not None:
                ao = prepared.ao.to(potential)
                occupied_values = ao @ occupied_orbitals.to(ao)
                virtual_values = ao @ virtual_orbitals.to(ao)
                j_ov = occupied_values.transpose(-1, -2) @ (
                    weighted_potential[..., None] * virtual_values
                )
                if kinetic_potential is not None:
                    ao_gradient = prepared.ao_gradient
                    if ao_gradient.ndim == 3:
                        ao_gradient = ao_gradient.unsqueeze(0).expand(
                            batch, -1, -1, -1
                        )
                    ao_gradient = ao_gradient.to(potential)
                    occupied_gradients = torch.einsum(
                        "bxgm,bmi->bxgi",
                        ao_gradient,
                        occupied_orbitals.to(ao_gradient),
                    )
                    virtual_gradients = torch.einsum(
                        "bxgm,bma->bxga",
                        ao_gradient,
                        virtual_orbitals.to(ao_gradient),
                    )
                    weighted_kinetic = (
                        0.5
                        * shared_grid_weights.to(kinetic_potential)
                        * kinetic_potential
                    )
                    j_ov = j_ov + torch.einsum(
                        "bxgi,bg,bxga->bia",
                        occupied_gradients,
                        weighted_kinetic,
                        virtual_gradients,
                    )
                if valence_virtual_orbitals is not None:
                    valence_values = ao @ valence_virtual_orbitals.to(ao)
                    j_valence_vv = valence_values.transpose(-1, -2) @ (
                        weighted_potential[..., None] * valence_values
                    )
                    if kinetic_potential is not None:
                        valence_gradients = torch.einsum(
                            "bxgm,bma->bxga",
                            ao_gradient,
                            valence_virtual_orbitals.to(ao_gradient),
                        )
                        j_valence_vv = j_valence_vv + torch.einsum(
                            "bxgi,bg,bxga->bia",
                            valence_gradients,
                            weighted_kinetic,
                            valence_gradients,
                        )
        else:
            # Energy/force-only training does not consume the point potential.
            # A zero-sized sentinel prevents allocating another full grid row
            # while making accidental use fail by shape rather than silently
            # producing a plausible operator.
            potential = density.new_empty((batch, 0))
            kinetic_potential = None
        return DensitySpaceHartreeEvaluation(
            energy=energy,
            local_energy=local_energy,
            charge_field_energy=charge_field_energy,
            global_charge_energy=global_charge_energy,
            force_residual_energy=force_residual_energy,
            long_range_energy=long_range_energy,
            analytic_self_energy=analytic_self_energy,
            analytic_pair_energy=analytic_pair_energy,
            potential=potential,
            kinetic_potential=kinetic_potential,
            density=molecular_density,
            pooled_density=pooled,
            multipoles=multipoles,
            reference_energy=reference_energy,
            reference_cross_energy=reference_cross_energy,
            reference_density=reference_density,
            deformation_density=deformation_density,
            j_ov=j_ov,
            j_valence_vv=j_valence_vv,
        )

    @property
    def density_hessian_is_geometry_only(self) -> bool:
        """Whether the electronic Hessian is independent of the density.

        Every ordinary density-space branch is affine or quadratic in the
        sampled density at fixed geometry.  The two EG-XC-like message
        branches are the only exceptions: their nonlinear electronic state
        makes the Hessian depend on the density.  Advertising this invariant
        lets fixed-geometry response providers apply a quadratic operator
        directly instead of constructing a reverse-over-reverse autograd
        graph.  Geometry dependence is deliberately unrestricted.
        """

        return (
            self.density_message is None
            and self.density_equivariant_message is None
        )
