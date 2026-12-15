"""Periodic reciprocal-space Gaussian multipoles through STF rank four.

The finite learned-Hartree model represents each atom by Gaussian-smoothed
Cartesian STF moments and evaluates their ``erf(r/sigma)/r`` interaction in
real space.  For a periodic cell the same operator is most naturally written
in reciprocal space.  With row-vector lattice conventions its energy is

``2*pi/V sum_{G != 0} exp(-sigma**2 G**2/2) |S(G)|**2/G**2``,

where ``S(G) = sum_A exp(i G.R_A) sum_l i**l M_A^l:G^l/l!``.  The full
integer reciprocal lattice is used, so no hemisphere bookkeeping or hidden
factor of two is required.  The Gaussian same-centre energy is retained: this
is the periodic counterpart of ``ErfMultipoleEnergy(include_self=True)``.

The ``G=0`` component follows the usual neutral-background convention.  ML-J
uses deformation densities with exactly conserved total monopole, for which
that convention is physical and the isolated large-cell limit is unique.
Forces are ordinary reverse derivatives of this expression; no finite
differences or detached position path are present.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import os
from collections.abc import Callable, Mapping

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from model.learned_hartree.multipole_heads import AtomicMultipoles

__all__ = [
    "FourierMultipoleEnergy",
    "FourierMultipoleEnergyConfig",
]


@dataclass(frozen=True)
class FourierMultipoleEnergyConfig:
    """Numerical contract for the periodic long-range multipole operator."""

    gaussian_width_bohr: float = 1.0
    reciprocal_cutoff_bohr_inverse: float = 8.0
    maximum_degree: int = 4
    include_dipoles: bool = True
    include_quadrupoles: bool = True
    maximum_reciprocal_vectors: int = 2_000_000
    neutrality_tolerance: float = 1.0e-5
    require_neutral_monopole: bool = True
    use_half_reciprocal_spectrum: bool = True

    def __post_init__(self) -> None:
        if self.gaussian_width_bohr <= 0.0:
            raise ValueError("Gaussian multipole width must be positive")
        if self.reciprocal_cutoff_bohr_inverse <= 0.0:
            raise ValueError("reciprocal cutoff must be positive")
        if not 0 <= self.maximum_degree <= 4:
            raise ValueError("periodic multipole degree must be between zero and four")
        if self.maximum_reciprocal_vectors < 1:
            raise ValueError("maximum reciprocal-vector count must be positive")
        if self.neutrality_tolerance < 0.0:
            raise ValueError("neutrality tolerance cannot be negative")


def _contract_stf(moment: torch.Tensor, wave: torch.Tensor, degree: int) -> torch.Tensor:
    """Return ``M_l:G^l`` with shape ``[batch, atom, wave]``."""

    if degree == 0:
        return moment[..., None]
    if degree == 1:
        return torch.einsum("bai,ki->bak", moment, wave)
    if degree == 2:
        return torch.einsum("baij,ki,kj->bak", moment, wave, wave)
    if degree == 3:
        return torch.einsum("baijk,pi,pj,pk->bap", moment, wave, wave, wave)
    if degree == 4:
        return torch.einsum(
            "baijkl,pi,pj,pk,pl->bap", moment, wave, wave, wave, wave
        )
    raise ValueError("STF Fourier contraction supports degrees zero through four")


def _contract_stf_adjoint(
    scalar_adjoint: torch.Tensor,
    wave: torch.Tensor,
    degree: int,
) -> torch.Tensor:
    """Transpose ``_contract_stf`` for a real contraction adjoint.

    ``scalar_adjoint`` has shape ``[batch, atom, wave]``.  This helper is
    intentionally limited to the same rank-four contract as the forward
    reciprocal operator.
    """

    if degree == 0:
        return scalar_adjoint.sum(dim=-1)
    if degree == 1:
        return torch.einsum("bak,ki->bai", scalar_adjoint, wave)
    if degree == 2:
        return torch.einsum("bak,ki,kj->baij", scalar_adjoint, wave, wave)
    if degree == 3:
        return torch.einsum(
            "bap,pi,pj,pk->baijk", scalar_adjoint, wave, wave, wave
        )
    if degree == 4:
        return torch.einsum(
            "bap,pi,pj,pk,pl->baijkl",
            scalar_adjoint,
            wave,
            wave,
            wave,
            wave,
        )
    raise ValueError("STF Fourier adjoint supports degrees zero through four")


def _positive_reciprocal_half(wave: torch.Tensor) -> torch.Tensor:
    """Select exactly one member of every nonzero ``G/-G`` pair.

    Reciprocal vectors are constructed from an integer lattice and therefore
    occur in conjugate pairs.  A scale-aware zero test handles skew cells
    without assuming that a particular Cartesian component is generically
    nonzero.
    """

    if wave.ndim != 2 or wave.shape[-1] != 3:
        raise ValueError("reciprocal vectors must have shape [wave,3]")
    scale = wave.detach().abs().amax().clamp_min(1.0)
    tolerance = 32.0 * torch.finfo(wave.dtype).eps * scale
    x, y, z = wave.unbind(dim=-1)
    x_zero = x.abs() <= tolerance
    y_zero = y.abs() <= tolerance
    selected = (x > tolerance) | (x_zero & (y > tolerance)) | (
        x_zero & y_zero & (z > tolerance)
    )
    if int(selected.sum()) * 2 != int(wave.shape[0]):
        raise RuntimeError("reciprocal sphere is not composed of G/-G pairs")
    return selected


def _project_neutral_monopole_roundoff(
    moments: tuple[torch.Tensor, ...],
    *,
    tolerance: float,
) -> tuple[torch.Tensor, ...]:
    """Enforce the already-required neutral deformation subspace exactly.

    The density-space operator closes its total population analytically, but
    the atomwise correction is assembled in FP32.  Summing tens to hundreds
    of atomic populations can therefore leave an O(1e-5) electron residue,
    large enough to trip a fixed absolute guard even though the represented
    source is neutral by construction.  Validate a much looser roundoff-only
    envelope, then apply the symmetric projector in the FP64 reciprocal-space
    dtype.  A genuinely charged payload still fails rather than being hidden.
    """

    monopoles = moments[0]
    total = monopoles.sum(dim=-1, keepdim=True)
    roundoff_envelope = max(100.0 * float(tolerance), 1.0e-3)
    close_to_neutral = torch.all(total.detach().abs() <= roundoff_envelope)
    if close_to_neutral.is_cuda:
        torch._assert_async(
            close_to_neutral,
            "periodic neutral deformation source exceeds the roundoff envelope",
        )
    elif not bool(close_to_neutral):
        maximum = float(total.detach().abs().max())
        raise ValueError(
            "periodic neutral deformation source exceeds the roundoff "
            f"projection; maximum |sum q|={maximum:.6g}"
        )
    projected = monopoles - total / float(monopoles.shape[-1])
    return (projected,) + moments[1:]


def _spherical_reference_point_potential(
    local: torch.Tensor,
    local_wave: torch.Tensor,
    local_structure_real: torch.Tensor,
    local_structure_imag: torch.Tensor,
    local_kernel: torch.Tensor,
    local_volume: torch.Tensor,
) -> torch.Tensor:
    """Contract one known-reference point/wave tile using only real fields."""

    point_argument = torch.einsum("bpi,ki->bpk", local, local_wave)
    return (4.0 * math.pi / local_volume) * torch.sum(
        local_kernel[None, None]
        * (
            torch.cos(point_argument) * local_structure_real[:, None]
            + torch.sin(point_argument) * local_structure_imag[:, None]
        ),
        dim=-1,
    )


class _FixedCellSphericalReferenceForce(torch.autograd.Function):
    """Analytic inference VJP for the fixed-cell spherical reference."""

    @staticmethod
    def forward(
        ctx,
        positions: torch.Tensor,
        points: torch.Tensor,
        wave: torch.Tensor,
        form_factors: torch.Tensor,
        kernel: torch.Tensor,
        volume: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        atom_argument = torch.einsum("bai,ki->bak", positions, wave)
        local_form = form_factors.to(atom_argument)[None]
        structure_real = torch.sum(
            torch.cos(atom_argument) * local_form, dim=1
        )
        structure_imag = torch.sum(
            torch.sin(atom_argument) * local_form, dim=1
        )
        energy = (2.0 * math.pi / volume) * torch.sum(
            kernel[None]
            * (structure_real.square() + structure_imag.square()),
            dim=-1,
        )
        # Bound the largest live trigonometric workspace.  The analytic VJP
        # forms phase, sine, cosine and phase-derivative payloads for a tile;
        # eight million phase entries was harmless for W16 but overlapped the
        # rematerialized XC/J force tapes at larger cells.  Four million keeps
        # this exact fixed-cell contraction below the bounded scaling-path
        # workspace without changing the reciprocal operator.
        point_tile = max(1, 4_000_000 // max(1, wave.shape[0]))
        potential = torch.cat(
            [
                _spherical_reference_point_potential(
                    points[:, start : start + point_tile],
                    wave,
                    structure_real,
                    structure_imag,
                    kernel,
                    volume,
                )
                for start in range(0, points.shape[1], point_tile)
            ],
            dim=1,
        )
        ctx.save_for_backward(
            positions,
            points,
            wave,
            form_factors,
            kernel,
            volume,
            structure_real,
            structure_imag,
        )
        ctx.point_tile = point_tile
        return energy, potential

    @staticmethod
    def backward(ctx, energy_bar, potential_bar):
        (
            positions,
            points,
            wave,
            form_factors,
            kernel,
            volume,
            structure_real,
            structure_imag,
        ) = ctx.saved_tensors
        if energy_bar is None:
            energy_bar = positions.new_zeros(positions.shape[0])
        if potential_bar is None:
            potential_bar = points.new_zeros(points.shape[:2])
        energy_scale = 2.0 * math.pi / volume
        potential_scale = 4.0 * math.pi / volume
        structure_real_bar = (
            energy_bar[:, None]
            * (2.0 * energy_scale)
            * kernel[None]
            * structure_real
        )
        structure_imag_bar = (
            energy_bar[:, None]
            * (2.0 * energy_scale)
            * kernel[None]
            * structure_imag
        )
        point_gradient_rows = []
        for start in range(0, points.shape[1], ctx.point_tile):
            local_points = points[:, start : start + ctx.point_tile]
            local_bar = potential_bar[:, start : start + ctx.point_tile]
            argument = torch.einsum("bpi,ki->bpk", local_points, wave)
            cosine = torch.cos(argument)
            sine = torch.sin(argument)
            structure_real_bar = structure_real_bar + (
                potential_scale
                * kernel[None]
                * torch.einsum("bp,bpk->bk", local_bar, cosine)
            )
            structure_imag_bar = structure_imag_bar + (
                potential_scale
                * kernel[None]
                * torch.einsum("bp,bpk->bk", local_bar, sine)
            )
            phase_derivative = (
                -sine * structure_real[:, None]
                + cosine * structure_imag[:, None]
            )
            point_gradient_rows.append(
                potential_scale
                * torch.einsum(
                    "bp,bpk,k,ki->bpi",
                    local_bar,
                    phase_derivative,
                    kernel,
                    wave,
                )
            )
        atom_argument = torch.einsum("bai,ki->bak", positions, wave)
        atom_phase_bar = form_factors.to(atom_argument)[None] * (
            -torch.sin(atom_argument) * structure_real_bar[:, None]
            + torch.cos(atom_argument) * structure_imag_bar[:, None]
        )
        position_gradient = torch.einsum(
            "bak,ki->bai", atom_phase_bar, wave
        )
        return (
            position_gradient,
            torch.cat(point_gradient_rows, dim=1),
            None,
            None,
            None,
            None,
        )


class FourierMultipoleEnergy(nn.Module):
    """Evaluate the periodic reciprocal interaction of atom-centred moments."""

    def __init__(self, config: FourierMultipoleEnergyConfig | None = None) -> None:
        super().__init__()
        self.config = config or FourierMultipoleEnergyConfig()
        self.last_reciprocal_vector_count = 0
        # Optional exact spherical neutral-reference source.  These tables are
        # immutable runtime metadata rather than learned state and therefore
        # deliberately stay out of checkpoints.  The evaluated form factors
        # are cached for a fixed cell, as used by periodic MD.
        self._reference_atomic_numbers: torch.Tensor | None = None
        self._reference_radial_tables: dict[
            int, tuple[torch.Tensor, torch.Tensor, float]
        ] = {}
        self._reference_cache_cell: torch.Tensor | None = None
        self._reference_cache_wave: torch.Tensor | None = None
        self._reference_cache_form_factors: torch.Tensor | None = None
        self._reference_couple_to_multipoles = True
        # The exact spherical reference uses the same reciprocal kernel as
        # the learned multipoles, but its point-potential contraction is
        # considerably more expensive because it touches every quadrature
        # point.  Permit an explicitly qualified *kernel-tail* screen without
        # changing the learned multipole operator.  Zero retains the full
        # reciprocal sphere and remains the default authority.
        self._reference_relative_kernel_screen = 0.0
        self._reference_checkpoint_point_phase = True
        self._reference_native_force_vjp = False
        self.last_reference_reciprocal_vector_count = 0
        self.last_reference_discarded_kernel_fraction = 0.0
        # Fixed-geometry SCF evaluates the same reciprocal operator several
        # times with only the density moments changing.  Retain the immutable
        # wave/phase/kernel boundary by tensor identity and version so the
        # recurring path does not rebuild the reciprocal lattice or phases.
        # Holding the source tensors prevents allocator pointer reuse from
        # ever producing a false cache hit.
        self._inference_cache_positions: torch.Tensor | None = None
        self._inference_cache_cell: torch.Tensor | None = None
        self._inference_cache_positions_version = -1
        self._inference_cache_cell_version = -1
        self._inference_cache_wave: torch.Tensor | None = None
        self._inference_cache_phase: torch.Tensor | None = None
        self._inference_cache_kernel: torch.Tensor | None = None
        self._inference_cache_reference_structure: torch.Tensor | None = None
        # The reciprocal *topology* depends only on the fixed cell and the
        # immutable cutoff.  Geometry changes invalidate the phase cache
        # above, but not the wave vectors themselves.  Keep this smaller
        # cache separate so an MD step never repeats the CPU scalar guard,
        # Python integer enumeration, and reciprocal-basis matmul merely
        # because the nuclear positions changed.  Cell/stress training still
        # takes the differentiable path because a grad-requiring cell is
        # deliberately never cached.
        self._fixed_cell_wave_cache_cell: torch.Tensor | None = None
        self._fixed_cell_wave_cache_version = -1
        self._fixed_cell_wave_cache: torch.Tensor | None = None

    def set_spherical_reference_kernel_screen(self, relative: float) -> None:
        """Screen a negligible reciprocal tail in the spherical reference.

        ``relative`` is measured against the largest value of
        ``exp(-sigma**2 G**2/2)/G**2`` in the fixed reciprocal sphere.  This
        affects only the known spherical-reference scalar/potential; learned
        deformation multipoles retain the checkpoint's complete reciprocal
        basis.  Changing the screen invalidates the form-factor cache because
        that cache is indexed by the selected wave-vector set.
        """

        relative = float(relative)
        if not math.isfinite(relative) or relative < 0.0 or relative >= 1.0:
            raise ValueError(
                "spherical-reference kernel screen must lie in [0, 1)"
            )
        if relative == self._reference_relative_kernel_screen:
            return
        self._reference_relative_kernel_screen = relative
        self._reference_cache_cell = None
        self._reference_cache_wave = None
        self._reference_cache_form_factors = None

    def set_spherical_reference_checkpoint_point_phase(self, enabled: bool) -> None:
        """Select memory-bounded rematerialization for the point-wave phase.

        Training and large-system execution normally checkpoint this boundary.
        A screened W16 inference calculation can retain the real phase tape
        instead, trading bounded spare VRAM for a faster conservative reverse.
        This control changes execution only; values and derivatives are
        identical.
        """

        self._reference_checkpoint_point_phase = bool(enabled)

    def set_spherical_reference_native_force_vjp(self, enabled: bool) -> None:
        """Use the fixed-cell analytic force contraction for inference.

        The execution flag is deliberately absent from checkpoints.  Training,
        cell derivatives, and higher-order derivative audits retain the fully
        differentiable Torch authority.
        """

        self._reference_native_force_vjp = bool(enabled)

    def set_spherical_neutral_reference(
        self,
        atomic_numbers: torch.Tensor,
        tables: Mapping[int, tuple[torch.Tensor, torch.Tensor, float]],
        *,
        couple_to_multipoles: bool = True,
    ) -> None:
        """Add exact ``rho_Z(G)-Z_val`` sources to the reciprocal operator.

        Each table is ``(radius, spherical_density, valence_charge)``.  The
        density is the ordinary three-dimensional radial density and must
        integrate to ``valence_charge``.  The same Gaussian damping already
        used by the learned multipoles is applied to the sum, so reference,
        deformation, and their cross term share one variational LR energy.
        """

        numbers = torch.as_tensor(atomic_numbers, dtype=torch.long).detach().cpu()
        if numbers.ndim != 1 or numbers.numel() == 0:
            raise ValueError("reference atomic numbers must be a nonempty vector")
        stored: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}
        for number in torch.unique(numbers, sorted=True).tolist():
            if int(number) not in tables:
                raise KeyError(f"missing spherical reference table for Z={number}")
            radius, density, charge = tables[int(number)]
            radius = torch.as_tensor(radius, dtype=torch.float64).detach().cpu()
            density = torch.as_tensor(density, dtype=torch.float64).detach().cpu()
            charge = float(charge)
            if (
                radius.ndim != 1
                or density.shape != radius.shape
                or radius.numel() < 4
                or float(radius[0]) < 0.0
                or bool(torch.any(radius[1:] <= radius[:-1]))
                or not math.isfinite(charge)
                or charge <= 0.0
            ):
                raise ValueError(f"invalid spherical reference table for Z={number}")
            integrated = 4.0 * math.pi * torch.trapezoid(
                radius.square() * density, radius
            )
            if not torch.isfinite(integrated) or not torch.isclose(
                integrated,
                integrated.new_tensor(charge),
                atol=2.0e-7 * max(1.0, charge),
                rtol=2.0e-7,
            ):
                raise ValueError(
                    f"spherical reference Z={number} integrates to "
                    f"{float(integrated):.12g}, expected {charge:.12g}"
                )
            stored[int(number)] = (radius, density, charge)
        self._reference_atomic_numbers = numbers
        self._reference_radial_tables = stored
        self._reference_couple_to_multipoles = bool(couple_to_multipoles)
        self._reference_cache_cell = None
        self._reference_cache_wave = None
        self._reference_cache_form_factors = None

    def spherical_reference_energy_potential(
        self,
        positions_bohr: torch.Tensor,
        points_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact neutral-reference LR scalar and point potential.

        The reference source is the known spherical ``rho_Z^0(G)-Z`` form
        factor.  Its cross term with the molecular deformation density must
        not be routed through the learned finite multipole projection: the
        qualified external-reference functional coupled the complete density
        to ``J[P0]``.  Evaluating this smooth LR potential on the same sparse
        points preserves that information and supplies an exact conservative
        density adjoint, while the learned multipoles remain responsible only
        for deformation--deformation LR physics.
        """

        if self._reference_atomic_numbers is None:
            raise RuntimeError("spherical neutral reference is not configured")
        if positions_bohr.ndim != 3 or positions_bohr.shape[-1] != 3:
            raise ValueError("positions must have shape [batch,atom,3]")
        if points_bohr.ndim != 3 or points_bohr.shape[-1] != 3:
            raise ValueError("points must have shape [batch,point,3]")
        if positions_bohr.shape[0] != points_bohr.shape[0]:
            raise ValueError("reference positions and points have different batches")
        cell = torch.as_tensor(
            cell_bohr, dtype=positions_bohr.dtype, device=positions_bohr.device
        )
        if cell.shape != (3, 3):
            raise ValueError("reference LR currently requires one shared cell")
        wave = self._waves(cell)
        wave2 = wave.square().sum(dim=-1)
        damping_over_wave2 = torch.exp(
            -0.5 * self.config.gaussian_width_bohr**2 * wave2
        ) / wave2
        if self._reference_relative_kernel_screen > 0.0:
            # Topology selection is a numerical quadrature decision and must
            # not acquire a geometry derivative.  The fixed-cell MD path uses
            # one immutable topology; stress qualification should retain a
            # skin exactly as for the outer reciprocal cutoff.
            maximum = damping_over_wave2.detach().amax()
            selected = damping_over_wave2.detach() >= (
                maximum * self._reference_relative_kernel_screen
            )
            discarded = damping_over_wave2.detach()[~selected].sum()
            total = damping_over_wave2.detach().sum().clamp_min(1.0e-300)
            self.last_reference_discarded_kernel_fraction = float(
                (discarded / total).cpu()
            )
            wave = wave[selected]
            wave2 = wave2[selected]
            damping_over_wave2 = damping_over_wave2[selected]
        else:
            self.last_reference_discarded_kernel_fraction = 0.0
        reciprocal_weight = 1.0
        if self.config.use_half_reciprocal_spectrum:
            selected_half = _positive_reciprocal_half(wave)
            wave = wave[selected_half]
            wave2 = wave2[selected_half]
            damping_over_wave2 = damping_over_wave2[selected_half]
            reciprocal_weight = 2.0
        self.last_reference_reciprocal_vector_count = int(wave.shape[0])
        form_factors = self._reference_atom_form_factors(wave, cell)
        if form_factors is None:
            raise RuntimeError("spherical reference form factors are unavailable")
        volume = torch.linalg.det(cell).abs()
        damping_over_wave2 = reciprocal_weight * damping_over_wave2
        if self._reference_native_force_vjp:
            if cell.requires_grad:
                raise RuntimeError(
                    "native spherical-reference force VJP requires a fixed cell"
                )
            return _FixedCellSphericalReferenceForce.apply(
                positions_bohr,
                points_bohr,
                wave.detach(),
                form_factors.detach(),
                damping_over_wave2.detach(),
                volume.detach(),
            )
        atom_phase_argument = torch.einsum(
            "bai,ki->bak", positions_bohr, wave
        )
        # This source and its form factors are real.  Keeping the structure
        # in separate real/imaginary arrays avoids a large complex point-wave
        # boundary and gives autograd ordinary real trigonometric contractions
        # to reverse.  It is algebraically identical to
        # ``sum(exp(i G.R_A) f_A(G))``.
        local_form_factors = form_factors.to(atom_phase_argument)[None]
        structure_real = torch.sum(
            torch.cos(atom_phase_argument) * local_form_factors, dim=1
        )
        structure_imag = torch.sum(
            torch.sin(atom_phase_argument) * local_form_factors, dim=1
        )
        energy = (2.0 * math.pi / volume) * torch.sum(
            damping_over_wave2[None]
            * (structure_real.square() + structure_imag.square()),
            dim=-1,
        )
        # Bounded point/wave contraction; W16 has only 384 physical points,
        # but the implementation remains safe for larger learned grids.
        potential_rows = []
        # The point--wave phase is a pure rematerialization boundary.  Keeping
        # every tile live until the geometry reverse made the otherwise tiny
        # exact reference source consume tens of GiB for a 16/8 W16 grid.
        # Checkpointing retains only tile inputs and recomputes the phase in
        # backward, including reverse-over-reverse training derivatives.
        # Match the native fixed-cell VJP workspace bound above.  This is a
        # pure execution tile: changing it cannot change the spherical
        # reference functional or its force.
        point_tile = max(1, 4_000_000 // max(1, wave.shape[0]))

        point_potential = _spherical_reference_point_potential
        if getattr(self, "_reference_compiled_mixed", False):
            from model.learned_hartree.spherical_reference_mixed import spherical_reference_potential_cuda
            point_potential = spherical_reference_potential_cuda
            # The compiled stage bounds its own point/wave partials and does
            # not retain a phase tape. Avoid hundreds of tiny Python calls.
            point_tile = 8192

        for start in range(0, points_bohr.shape[1], point_tile):
            local = points_bohr[:, start : start + point_tile]
            requires_reverse = any(
                value.requires_grad
                for value in (
                    local,
                    wave,
                    structure_real,
                    structure_imag,
                    damping_over_wave2,
                    volume,
                )
            )
            if (requires_reverse and self._reference_checkpoint_point_phase
                    and not getattr(self, "_reference_compiled_mixed", False)):
                potential_rows.append(
                    checkpoint(
                        point_potential,
                        local,
                        wave,
                        structure_real,
                        structure_imag,
                        damping_over_wave2,
                        volume,
                        use_reentrant=False,
                    )
                )
            else:
                potential_rows.append(
                    point_potential(
                        local,
                        wave,
                        structure_real,
                        structure_imag,
                        damping_over_wave2,
                        volume,
                    )
                )
        return energy, torch.cat(potential_rows, dim=1)

    def clear_spherical_neutral_reference(self) -> None:
        self._reference_atomic_numbers = None
        self._reference_radial_tables = {}
        self._reference_cache_cell = None
        self._reference_cache_wave = None
        self._reference_cache_form_factors = None

    def _reference_atom_form_factors(
        self, wave: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor | None:
        numbers = self._reference_atomic_numbers
        if numbers is None:
            return None
        cache_valid = (
            not cell.requires_grad
            and self._reference_cache_cell is not None
            and self._reference_cache_wave is not None
            and self._reference_cache_form_factors is not None
            and self._reference_cache_cell.device == cell.device
            and self._reference_cache_cell.dtype == cell.dtype
            and torch.equal(self._reference_cache_cell, cell.detach())
            and self._reference_cache_wave.shape == wave.shape
            and torch.equal(self._reference_cache_wave, wave.detach())
        )
        if cache_valid:
            return self._reference_cache_form_factors

        wave_norm = torch.linalg.vector_norm(wave, dim=-1)
        by_species: dict[int, torch.Tensor] = {}
        # Bound the temporary [wave, radial] product.  Only two species are
        # present in W16, but this is intentionally system-independent.
        wave_tile = max(1, 2_000_000 // max(
            table[0].numel() for table in self._reference_radial_tables.values()
        ))
        for number, (radius_cpu, density_cpu, charge) in (
            self._reference_radial_tables.items()
        ):
            radius = radius_cpu.to(wave)
            density = density_cpu.to(wave)
            radial_weight = radius.square() * density
            pieces = []
            for start in range(0, wave_norm.numel(), wave_tile):
                local_wave = wave_norm[start : start + wave_tile]
                # torch.sinc(x) = sin(pi*x)/(pi*x).
                bessel0 = torch.sinc(
                    local_wave[:, None] * radius[None, :] / math.pi
                )
                pieces.append(
                    4.0
                    * math.pi
                    * torch.trapezoid(
                        radial_weight[None, :] * bessel0,
                        radius,
                        dim=-1,
                    )
                    - float(charge)
                )
            by_species[int(number)] = torch.cat(pieces)
        atom_form_factors = torch.stack(
            [by_species[int(number)] for number in numbers.tolist()], dim=0
        )
        if not cell.requires_grad:
            self._reference_cache_cell = cell.detach().clone()
            self._reference_cache_wave = wave.detach().clone()
            self._reference_cache_form_factors = atom_form_factors.detach()
        return atom_form_factors

    def _degree_enabled(self, degree: int) -> bool:
        if degree == 1:
            return self.config.include_dipoles
        if degree == 2:
            return self.config.include_quadrupoles
        return degree <= self.config.maximum_degree

    def _waves(self, cell: torch.Tensor) -> torch.Tensor:
        """Enumerate all nonzero reciprocal vectors inside the spherical cutoff.

        The integer topology is a numerical quadrature choice and is selected
        without a geometry derivative.  Once selected, the reciprocal vectors
        retain their exact differentiable dependence on the cell.  This is
        sufficient for forces and fixed-topology stress audits; production
        stress should use a cutoff skin so no vector crosses the boundary.
        """

        cell_version = int(cell._version)
        if (
            not cell.requires_grad
            and self._fixed_cell_wave_cache_cell is cell
            and self._fixed_cell_wave_cache_version == cell_version
            and self._fixed_cell_wave_cache is not None
        ):
            return self._fixed_cell_wave_cache

        reciprocal_basis = 2.0 * math.pi * torch.linalg.inv(cell).T
        singular_minimum = float(
            torch.linalg.svdvals(reciprocal_basis.detach()).min().cpu()
        )
        if not math.isfinite(singular_minimum) or singular_minimum <= 0.0:
            raise ValueError("periodic cell has a singular reciprocal basis")
        integer_extent = int(
            math.ceil(self.config.reciprocal_cutoff_bohr_inverse / singular_minimum)
        )
        candidate_count = (2 * integer_extent + 1) ** 3 - 1
        if candidate_count > self.config.maximum_reciprocal_vectors:
            raise RuntimeError(
                "periodic multipole reciprocal basis exceeds the configured guard: "
                f"{candidate_count} candidates"
            )
        integer = torch.tensor(
            list(
                itertools.product(
                    range(-integer_extent, integer_extent + 1), repeat=3
                )
            ),
            dtype=cell.dtype,
            device=cell.device,
        )
        nonzero_integer = integer.abs().sum(dim=-1) != 0
        integer = integer[nonzero_integer]
        wave = integer @ reciprocal_basis
        selected = (
            wave.detach().square().sum(dim=-1)
            <= self.config.reciprocal_cutoff_bohr_inverse**2
        )
        wave = wave[selected]
        if wave.numel() == 0:
            raise RuntimeError("periodic multipole reciprocal basis is empty")
        if not cell.requires_grad:
            self._fixed_cell_wave_cache_cell = cell
            self._fixed_cell_wave_cache_version = cell_version
            self._fixed_cell_wave_cache = wave.detach()
        return wave

    def _fixed_geometry_inference_terms(
        self,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        """Return cached wave, atomic phase, kernel, and reference source.

        This helper is used only by the explicitly tape-free inference
        transpose.  Geometry-force and training paths continue to construct
        the differentiable reciprocal expression normally.
        """

        positions_version = int(positions_bohr._version)
        cell_version = int(cell_bohr._version)
        cache_valid = (
            self._inference_cache_positions is positions_bohr
            and self._inference_cache_cell is cell_bohr
            and self._inference_cache_positions_version == positions_version
            and self._inference_cache_cell_version == cell_version
            and self._inference_cache_wave is not None
            and self._inference_cache_phase is not None
            and self._inference_cache_kernel is not None
        )
        if cache_valid:
            return (
                self._inference_cache_wave,
                self._inference_cache_phase,
                self._inference_cache_kernel,
                self._inference_cache_reference_structure,
            )

        wave = self._waves(cell_bohr)
        reciprocal_weight = 1.0
        if self.config.use_half_reciprocal_spectrum:
            wave = wave[_positive_reciprocal_half(wave)]
            reciprocal_weight = 2.0
        wave2 = wave.square().sum(dim=-1)
        phase_argument = torch.einsum("bai,ki->bak", positions_bohr, wave)
        phase = torch.polar(torch.ones_like(phase_argument), phase_argument)
        volume = torch.linalg.det(cell_bohr).abs()
        kernel = (
            reciprocal_weight
            * (2.0 * math.pi / volume)
            * torch.exp(-0.5 * self.config.gaussian_width_bohr**2 * wave2)[
                None
            ]
            / wave2[None]
        )
        reference_structure = None
        if self._reference_couple_to_multipoles:
            reference_form_factors = self._reference_atom_form_factors(
                wave, cell_bohr
            )
            if reference_form_factors is not None:
                if reference_form_factors.shape != (
                    positions_bohr.shape[1],
                    wave.shape[0],
                ):
                    raise ValueError(
                        "spherical reference topology does not match multipole atoms"
                    )
                reference_structure = torch.sum(
                    phase * reference_form_factors.to(phase)[None], dim=1
                )

        self._inference_cache_positions = positions_bohr
        self._inference_cache_cell = cell_bohr
        self._inference_cache_positions_version = positions_version
        self._inference_cache_cell_version = cell_version
        self._inference_cache_wave = wave.detach()
        self._inference_cache_phase = phase.detach()
        self._inference_cache_kernel = kernel.detach()
        self._inference_cache_reference_structure = (
            None
            if reference_structure is None
            else reference_structure.detach()
        )
        self.last_reciprocal_vector_count = int(wave.shape[0])
        return wave, phase, kernel, reference_structure

    def _one_cell_components(
        self,
        multipoles: AtomicMultipoles,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return total, deformation, reference, and cross LR energies.

        Keeping these terms explicit is important for the joint neutral-
        reference functional.  The production energy is evaluated from the
        combined reciprocal source in one pass, while training may supervise
        the learned deformation energy without assigning an arbitrary
        periodic one-electron zero to the immutable reference source.
        """
        batch, atoms = positions_bohr.shape[:2]
        moments = tuple(
            value.to(device=positions_bohr.device, dtype=positions_bohr.dtype)
            for value in multipoles.cartesian_moments()
        )
        if len(moments) <= self.config.maximum_degree:
            raise ValueError("multipole payload does not contain the requested angular ranks")
        if self.config.require_neutral_monopole:
            moments = _project_neutral_monopole_roundoff(
                moments,
                tolerance=self.config.neutrality_tolerance,
            )
        total_monopole = moments[0].sum(dim=-1)
        if self.config.require_neutral_monopole:
            neutral = torch.all(
                total_monopole.detach().abs()
                <= self.config.neutrality_tolerance
            )
            if neutral.is_cuda:
                # Preserve the exact runtime guard without serializing the
                # force graph on a device-to-host scalar transfer.
                torch._assert_async(
                    neutral,
                    "periodic G=0 removal requires neutral deformation multipoles",
                )
            elif not bool(neutral):
                maximum = float(total_monopole.detach().abs().max())
                raise ValueError(
                    "periodic G=0 removal requires neutral deformation multipoles; "
                    f"maximum |sum q|={maximum:.6g}"
                )
        wave = self._waves(cell_bohr)
        reciprocal_weight = 1.0
        if self.config.use_half_reciprocal_spectrum:
            wave = wave[_positive_reciprocal_half(wave)]
            reciprocal_weight = 2.0
        self.last_reciprocal_vector_count = int(wave.shape[0])
        wave2 = wave.square().sum(dim=-1)
        phase_argument = torch.einsum("bai,ki->bak", positions_bohr, wave)
        phase = torch.polar(torch.ones_like(phase_argument), phase_argument)
        amplitude = torch.zeros_like(phase)
        for degree in range(self.config.maximum_degree + 1):
            if not self._degree_enabled(degree):
                continue
            contraction = _contract_stf(moments[degree], wave, degree)
            coefficient = (1j**degree) / float(math.factorial(degree))
            amplitude = amplitude + coefficient * contraction
        deformation_structure = torch.sum(phase * amplitude, dim=1)
        reference_form_factors = (
            self._reference_atom_form_factors(wave, cell_bohr)
            if self._reference_couple_to_multipoles
            else None
        )
        reference_structure = torch.zeros_like(deformation_structure)
        if (
            reference_form_factors is not None
            and self._reference_couple_to_multipoles
        ):
            if reference_form_factors.shape != (atoms, wave.shape[0]):
                raise ValueError(
                    "spherical reference topology does not match multipole atoms"
                )
            reference_structure = torch.sum(
                phase * reference_form_factors.to(phase)[None, :, :], dim=1
            )
        structure = deformation_structure + reference_structure
        damping = torch.exp(
            -0.5 * self.config.gaussian_width_bohr**2 * wave2
        )
        volume = torch.linalg.det(cell_bohr).abs()
        kernel = (
            reciprocal_weight
            * (2.0 * math.pi / volume)
            * damping[None, :]
            / wave2[None, :]
        )
        deformation_energy = torch.sum(
            kernel * deformation_structure.abs().square(), dim=-1
        )
        reference_energy = torch.sum(
            kernel * reference_structure.abs().square(), dim=-1
        )
        cross_energy = 2.0 * torch.sum(
            kernel
            * torch.real(deformation_structure * reference_structure.conj()),
            dim=-1,
        )
        total = torch.sum(kernel * structure.abs().square(), dim=-1)
        return total, deformation_energy, reference_energy, cross_energy

    def _one_cell(
        self,
        multipoles: AtomicMultipoles,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
    ) -> torch.Tensor:
        return self._one_cell_components(
            multipoles, positions_bohr, cell_bohr
        )[0]

    def _one_cell_energy_moment_adjoint_inference(
        self,
        multipoles: AtomicMultipoles,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Return energy and its exact Cartesian-moment transpose.

        This is the fixed-geometry SCF path.  The learned-J potential needs
        ``dE/dM_l`` on every Fock build, but invoking a nested autograd reverse
        for this small reciprocal contraction adds avoidable launch overhead.
        The expression below is the closed-form transpose of the same scalar
        energy and preserves the full training/force autograd path elsewhere.
        """

        with torch.no_grad():
            batch, atoms = positions_bohr.shape[:2]
            moments = tuple(
                value.to(
                    device=positions_bohr.device,
                    dtype=positions_bohr.dtype,
                )
                for value in multipoles.cartesian_moments()
            )
            if len(moments) <= self.config.maximum_degree:
                raise ValueError(
                    "multipole payload does not contain the requested angular ranks"
                )
            if self.config.require_neutral_monopole:
                moments = _project_neutral_monopole_roundoff(
                    moments,
                    tolerance=self.config.neutrality_tolerance,
                )
            total_monopole = moments[0].sum(dim=-1)
            if self.config.require_neutral_monopole:
                neutral = torch.all(
                    total_monopole.detach().abs()
                    <= self.config.neutrality_tolerance
                )
                if neutral.is_cuda:
                    # Keep the exact runtime guard without serializing every
                    # Fock build on a device-to-host scalar transfer.
                    torch._assert_async(
                        neutral,
                        "periodic G=0 removal requires neutral deformation multipoles",
                    )
                elif not bool(neutral):
                    maximum = float(total_monopole.detach().abs().max())
                    raise ValueError(
                        "periodic G=0 removal requires neutral deformation multipoles; "
                        f"maximum |sum q|={maximum:.6g}"
                    )

            wave, phase, kernel, cached_reference_structure = (
                self._fixed_geometry_inference_terms(
                    positions_bohr, cell_bohr
                )
            )
            amplitude = torch.zeros_like(phase)
            contractions: list[torch.Tensor | None] = []
            for degree in range(self.config.maximum_degree + 1):
                if not self._degree_enabled(degree):
                    contractions.append(None)
                    continue
                contraction = _contract_stf(moments[degree], wave, degree)
                contractions.append(contraction)
                coefficient = (1j**degree) / float(math.factorial(degree))
                amplitude = amplitude + coefficient * contraction
            deformation_structure = torch.sum(phase * amplitude, dim=1)
            reference_structure = (
                torch.zeros_like(deformation_structure)
                if cached_reference_structure is None
                else cached_reference_structure
            )
            structure = deformation_structure + reference_structure
            energy = torch.sum(
                kernel * structure.abs().square(),
                dim=-1,
                dtype=(
                    torch.float64
                    if os.environ.get(
                        "NAO_HXC_ENERGY_ACCUMULATION_FP64", "0"
                    )
                    == "1"
                    else None
                ),
            )

            common = kernel[:, None].to(phase) * structure.conj()[:, None] * phase
            moment_adjoints: list[torch.Tensor] = []
            for degree, contraction in enumerate(contractions):
                if contraction is None:
                    moment_adjoints.append(torch.zeros_like(moments[degree]))
                    continue
                coefficient = (1j**degree) / float(math.factorial(degree))
                contraction_adjoint = 2.0 * torch.real(common * coefficient)
                moment_adjoints.append(
                    _contract_stf_adjoint(
                        contraction_adjoint, wave, degree
                    ).to(moments[degree])
                )
            if self.config.require_neutral_monopole:
                # Transpose of q -> q - mean(q), matching the forward
                # roundoff projector used above.
                moment_adjoints[0] = moment_adjoints[0] - (
                    moment_adjoints[0].mean(dim=-1, keepdim=True)
                )
            return energy, tuple(moment_adjoints)

    def energy_and_moment_adjoint_inference(
        self,
        multipoles: AtomicMultipoles,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Fixed-geometry energy and moment adjoint without nested autograd."""

        if positions_bohr.ndim != 3 or positions_bohr.shape[-1] != 3:
            raise ValueError("positions must have shape [batch,atoms,3]")
        batch = positions_bohr.shape[0]
        cell = torch.as_tensor(
            cell_bohr,
            dtype=positions_bohr.dtype,
            device=positions_bohr.device,
        )
        if cell.shape == (3, 3):
            return self._one_cell_energy_moment_adjoint_inference(
                multipoles, positions_bohr, cell
            )
        if cell.shape != (batch, 3, 3):
            raise ValueError("cell must have shape [3,3] or [batch,3,3]")
        if torch.equal(cell, cell[0:1].expand_as(cell)):
            return self._one_cell_energy_moment_adjoint_inference(
                multipoles, positions_bohr, cell[0]
            )
        cartesian = multipoles.cartesian_moments()
        energy_rows: list[torch.Tensor] = []
        adjoint_rows: list[list[torch.Tensor]] = [
            [] for _ in cartesian
        ]
        for index in range(batch):
            row_multipoles = AtomicMultipoles(
                populations=multipoles.populations[index : index + 1],
                dipoles=multipoles.dipoles[index : index + 1],
                quadrupoles=multipoles.quadrupoles[index : index + 1],
                raw_population_logits=multipoles.raw_population_logits[
                    index : index + 1
                ],
                dipole_bound_fraction=multipoles.dipole_bound_fraction[
                    index : index + 1
                ],
                quadrupole_bound_fraction=multipoles.quadrupole_bound_fraction[
                    index : index + 1
                ],
                higher_moments=tuple(
                    value[index : index + 1] for value in cartesian[3:]
                ),
            )
            row_energy, row_adjoints = (
                self._one_cell_energy_moment_adjoint_inference(
                    row_multipoles,
                    positions_bohr[index : index + 1],
                    cell[index],
                )
            )
            energy_rows.append(row_energy)
            for rows, value in zip(
                adjoint_rows, row_adjoints, strict=True
            ):
                rows.append(value)
        return torch.cat(energy_rows), tuple(
            torch.cat(rows) for rows in adjoint_rows
        )

    def projected_multipole_hessian_inference(
        self,
        multipole_directions: AtomicMultipoles,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
        *,
        wave_tile: int = 2048,
        direction_tile: int = 8,
    ) -> torch.Tensor:
        """Return the exact fixed-geometry Hessian between multipole directions.

        The periodic energy is a weighted reciprocal-space norm.  Building
        its Gram matrix directly avoids one complete potential/backprojection
        for every response auxiliary.  Both wave and direction dimensions are
        tiled, so the largest temporary is
        ``[direction_tile, atoms, wave_tile]`` rather than
        ``[directions, atoms, waves]``.
        """

        if wave_tile < 1 or direction_tile < 1:
            raise ValueError("projected multipole tiles must be positive")
        if positions_bohr.ndim != 3 or positions_bohr.shape[0] != 1:
            raise ValueError(
                "projected multipole Hessian currently requires one geometry"
            )
        with torch.no_grad():
            moments = tuple(
                value.to(
                    device=positions_bohr.device,
                    dtype=positions_bohr.dtype,
                )
                for value in multipole_directions.cartesian_moments()
            )
            direction_count = int(moments[0].shape[0])
            atoms = int(positions_bohr.shape[1])
            if any(
                int(value.shape[0]) != direction_count
                or int(value.shape[1]) != atoms
                for value in moments
            ):
                raise ValueError("multipole direction shapes disagree")
            if self.config.require_neutral_monopole:
                moments = _project_neutral_monopole_roundoff(
                    moments, tolerance=self.config.neutrality_tolerance
                )
            cell = torch.as_tensor(
                cell_bohr,
                dtype=positions_bohr.dtype,
                device=positions_bohr.device,
            )
            if cell.shape == (1, 3, 3):
                cell = cell[0]
            if cell.shape != (3, 3):
                raise ValueError("projected multipole cell must have shape [3,3]")
            wave, phase, kernel, _reference = self._fixed_geometry_inference_terms(
                positions_bohr, cell
            )
            result = positions_bohr.new_zeros(direction_count, direction_count)
            for wave_start in range(0, int(wave.shape[0]), int(wave_tile)):
                wave_stop = min(wave_start + int(wave_tile), int(wave.shape[0]))
                local_wave = wave[wave_start:wave_stop]
                local_phase = phase[0, :, wave_start:wave_stop]
                structures = local_phase.new_empty(
                    direction_count, wave_stop - wave_start
                )
                for start in range(0, direction_count, int(direction_tile)):
                    stop = min(start + int(direction_tile), direction_count)
                    amplitude = local_phase.new_zeros(
                        stop - start, atoms, wave_stop - wave_start
                    )
                    for degree in range(self.config.maximum_degree + 1):
                        if not self._degree_enabled(degree):
                            continue
                        contraction = _contract_stf(
                            moments[degree][start:stop], local_wave, degree
                        )
                        amplitude = amplitude + (
                            (1j**degree) / float(math.factorial(degree))
                        ) * contraction
                    structures[start:stop] = torch.sum(
                        local_phase[None] * amplitude, dim=1
                    )
                weighted = structures * kernel[0, wave_start:wave_stop].sqrt()[
                    None
                ].to(structures)
                result = result + 2.0 * torch.real(weighted @ weighted.mH)
            return 0.5 * (result + result.mT)

    def projected_multipole_hessian_action_inference(
        self,
        multipole_directions: AtomicMultipoles,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
        *,
        wave_tile: int = 2048,
        direction_tile: int = 32,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Prepare a factorized fixed-geometry multipole Hessian action.

        The reciprocal structures are evaluated once and retained in bounded
        wave tiles.  Subsequent applications use ``U (U^H z)`` and therefore
        avoid both a dense auxiliary Gram matrix and repeated multipole
        construction during an iterative response solve.
        """

        if wave_tile < 1 or direction_tile < 1:
            raise ValueError("projected multipole tiles must be positive")
        if positions_bohr.ndim != 3 or positions_bohr.shape[0] != 1:
            raise ValueError(
                "projected multipole action currently requires one geometry"
            )
        with torch.no_grad():
            moments = tuple(
                value.to(
                    device=positions_bohr.device,
                    dtype=positions_bohr.dtype,
                )
                for value in multipole_directions.cartesian_moments()
            )
            direction_count = int(moments[0].shape[0])
            atoms = int(positions_bohr.shape[1])
            if any(
                int(value.shape[0]) != direction_count
                or int(value.shape[1]) != atoms
                for value in moments
            ):
                raise ValueError("multipole direction shapes disagree")
            if self.config.require_neutral_monopole:
                moments = _project_neutral_monopole_roundoff(
                    moments, tolerance=self.config.neutrality_tolerance
                )
            cell = torch.as_tensor(
                cell_bohr,
                dtype=positions_bohr.dtype,
                device=positions_bohr.device,
            )
            if cell.shape == (1, 3, 3):
                cell = cell[0]
            if cell.shape != (3, 3):
                raise ValueError("projected multipole cell must have shape [3,3]")
            wave, phase, kernel, _reference = self._fixed_geometry_inference_terms(
                positions_bohr, cell
            )
            weighted_tiles = []
            for wave_start in range(0, int(wave.shape[0]), int(wave_tile)):
                wave_stop = min(wave_start + int(wave_tile), int(wave.shape[0]))
                local_wave = wave[wave_start:wave_stop]
                local_phase = phase[0, :, wave_start:wave_stop]
                structures = local_phase.new_empty(
                    direction_count, wave_stop - wave_start
                )
                for start in range(0, direction_count, int(direction_tile)):
                    stop = min(start + int(direction_tile), direction_count)
                    amplitude = local_phase.new_zeros(
                        stop - start, atoms, wave_stop - wave_start
                    )
                    for degree in range(self.config.maximum_degree + 1):
                        if not self._degree_enabled(degree):
                            continue
                        contraction = _contract_stf(
                            moments[degree][start:stop], local_wave, degree
                        )
                        amplitude = amplitude + (
                            (1j**degree) / float(math.factorial(degree))
                        ) * contraction
                    structures[start:stop] = torch.sum(
                        local_phase[None] * amplitude, dim=1
                    )
                weighted_tiles.append(
                    structures
                    * kernel[0, wave_start:wave_stop].sqrt()[None].to(structures)
                )
            weighted_tiles = tuple(weighted_tiles)

        def action(coefficients: torch.Tensor) -> torch.Tensor:
            vector_input = coefficients.ndim == 1
            if vector_input:
                coefficients = coefficients[:, None]
            if coefficients.ndim != 2 or coefficients.shape[0] != direction_count:
                raise ValueError("multipole action coefficients have wrong shape")
            result = coefficients.new_zeros(coefficients.shape)
            for weighted in weighted_tiles:
                local = weighted.to(device=coefficients.device)
                inner = local.mH @ coefficients.to(local)
                result = result + 2.0 * torch.real(local @ inner).to(result)
            return result[:, 0] if vector_input else result

        return action

    def projected_multipole_hessian_lazy_action_inference(
        self,
        multipole_directions: AtomicMultipoles,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
        *,
        wave_tile: int = 2048,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Prepare an exact projected Hessian action without a direction Gram.

        The factorized action above is ideal when the projected operator will
        be applied many times: it compiles every auxiliary direction into a
        reciprocal structure factor once.  Static RIS instead applies the
        operator to only three electric-field directions for a small number
        of Krylov steps.  In that regime compiling hundreds of auxiliary
        directions dominates the complete response calculation.

        This variant retains only the atom-resolved multipole direction map
        and the fixed-geometry reciprocal terms.  Each application first
        combines the auxiliary directions into the (normally three) active
        right-hand sides, evaluates their reciprocal structures, and applies
        the exact transpose back to auxiliary coordinates.  It is
        mathematically the same ``2 B^H K B`` action as the factorized path,
        with bounded ``[rhs, atom, wave_tile]`` workspaces and no
        ``[auxiliary, wave]`` setup or retained payload.
        """

        if wave_tile < 1:
            raise ValueError("projected multipole wave tile must be positive")
        if positions_bohr.ndim != 3 or positions_bohr.shape[0] != 1:
            raise ValueError(
                "lazy projected multipole action currently requires one geometry"
            )
        with torch.no_grad():
            moments = tuple(
                value.to(
                    device=positions_bohr.device,
                    dtype=positions_bohr.dtype,
                )
                for value in multipole_directions.cartesian_moments()
            )
            direction_count = int(moments[0].shape[0])
            atoms = int(positions_bohr.shape[1])
            if any(
                int(value.shape[0]) != direction_count
                or int(value.shape[1]) != atoms
                for value in moments
            ):
                raise ValueError("multipole direction shapes disagree")
            if self.config.require_neutral_monopole:
                moments = _project_neutral_monopole_roundoff(
                    moments, tolerance=self.config.neutrality_tolerance
                )
            moments = tuple(value.detach() for value in moments)
            cell = torch.as_tensor(
                cell_bohr,
                dtype=positions_bohr.dtype,
                device=positions_bohr.device,
            )
            if cell.shape == (1, 3, 3):
                cell = cell[0]
            if cell.shape != (3, 3):
                raise ValueError("projected multipole cell must have shape [3,3]")
            wave, phase, kernel, _reference = self._fixed_geometry_inference_terms(
                positions_bohr, cell
            )
            phase = phase[0].detach()
            kernel = kernel[0].detach()

        def action(coefficients: torch.Tensor) -> torch.Tensor:
            vector_input = coefficients.ndim == 1
            if vector_input:
                coefficients = coefficients[:, None]
            if coefficients.ndim != 2 or coefficients.shape[0] != direction_count:
                raise ValueError("multipole action coefficients have wrong shape")
            with torch.no_grad():
                local_coefficients = coefficients.to(moments[0])
                response_moments = tuple(
                    torch.einsum(
                        "rj,rd->dj",
                        value.reshape(direction_count, -1),
                        local_coefficients,
                    ).reshape(
                        local_coefficients.shape[1], *value.shape[1:]
                    )
                    for value in moments
                )
                result = local_coefficients.new_zeros(local_coefficients.shape)
                for wave_start in range(0, int(wave.shape[0]), int(wave_tile)):
                    wave_stop = min(
                        wave_start + int(wave_tile), int(wave.shape[0])
                    )
                    local_wave = wave[wave_start:wave_stop]
                    local_phase = phase[:, wave_start:wave_stop]
                    amplitude = local_phase.new_zeros(
                        local_coefficients.shape[1],
                        atoms,
                        wave_stop - wave_start,
                    )
                    for degree in range(self.config.maximum_degree + 1):
                        if not self._degree_enabled(degree):
                            continue
                        amplitude = amplitude + (
                            (1j**degree) / float(math.factorial(degree))
                        ) * _contract_stf(
                            response_moments[degree], local_wave, degree
                        )
                    structure = torch.sum(local_phase[None] * amplitude, dim=1)
                    common = (
                        kernel[wave_start:wave_stop][None, None].to(local_phase)
                        * structure.conj()[:, None]
                        * local_phase[None]
                    )
                    for degree in range(self.config.maximum_degree + 1):
                        if not self._degree_enabled(degree):
                            continue
                        coefficient = (1j**degree) / float(
                            math.factorial(degree)
                        )
                        scalar_adjoint = 2.0 * torch.real(common * coefficient)
                        moment_adjoint = _contract_stf_adjoint(
                            scalar_adjoint, local_wave, degree
                        )
                        result = result + moments[degree].reshape(
                            direction_count, -1
                        ) @ moment_adjoint.reshape(
                            local_coefficients.shape[1], -1
                        ).mT
                result = result.to(coefficients)
            return result[:, 0] if vector_input else result

        return action

    def energy_components(
        self,
        multipoles: AtomicMultipoles,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return total/deformation/reference/cross periodic LR energies."""

        if positions_bohr.ndim != 3 or positions_bohr.shape[-1] != 3:
            raise ValueError("positions must have shape [batch,atoms,3]")
        batch = positions_bohr.shape[0]
        cell = torch.as_tensor(
            cell_bohr,
            dtype=positions_bohr.dtype,
            device=positions_bohr.device,
        )
        if cell.shape == (3, 3):
            return self._one_cell_components(multipoles, positions_bohr, cell)
        if cell.shape != (batch, 3, 3):
            raise ValueError("cell must have shape [3,3] or [batch,3,3]")
        if torch.equal(cell, cell[0:1].expand_as(cell)):
            return self._one_cell_components(multipoles, positions_bohr, cell[0])
        component_rows: list[list[torch.Tensor]] = [[], [], [], []]
        cartesian = multipoles.cartesian_moments()
        for index in range(batch):
            row_multipoles = AtomicMultipoles(
                populations=multipoles.populations[index : index + 1],
                dipoles=multipoles.dipoles[index : index + 1],
                quadrupoles=multipoles.quadrupoles[index : index + 1],
                raw_population_logits=multipoles.raw_population_logits[
                    index : index + 1
                ],
                dipole_bound_fraction=multipoles.dipole_bound_fraction[
                    index : index + 1
                ],
                quadrupole_bound_fraction=multipoles.quadrupole_bound_fraction[
                    index : index + 1
                ],
                higher_moments=tuple(
                    value[index : index + 1] for value in cartesian[3:]
                ),
            )
            values = self._one_cell_components(
                row_multipoles,
                positions_bohr[index : index + 1],
                cell[index],
            )
            for rows, value in zip(component_rows, values, strict=True):
                rows.append(value)
        return tuple(torch.cat(rows, dim=0) for rows in component_rows)  # type: ignore[return-value]

    def forward(
        self,
        multipoles: AtomicMultipoles,
        positions_bohr: torch.Tensor,
        cell_bohr: torch.Tensor,
    ) -> torch.Tensor:
        return self.energy_components(multipoles, positions_bohr, cell_bohr)[0]
