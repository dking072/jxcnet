"""Hub-and-spoke learned atom-centred quadrature grids.

The coefficient-grid controller first constructs one harmonic coefficient
tensor per radial shell.  This module instead uses a tensor-product-up pattern:
an equivariant atom representation is contracted directly with the spherical
harmonics of every atom-to-grid spoke.  Radial-slot metadata generate the
complete multiplicity weights of that contraction.

Two positive radial maps are provided:

``residual``
    Multiply the declared parent-rule increment by ``exp(alpha * s)``.
    Zero spoke output is exactly the parent grid.

``absolute``
    Learn every positive increment in a dimensionless radial coordinate using
    ``delta_xi * softplus(base + s)``.  The base is initialized to reproduce
    the parent grid exactly.

For a point on shell ``k``, all increments ``j <= k`` are evaluated at that
point's direction before being summed.  Consequently radial ordering is exact
even when adjacent shells use different Lebedev rules.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from contextlib import nullcontext
from contextlib import contextmanager
import copy
import importlib
import itertools
import math
import os
from pathlib import Path
import sys
import types
import weakref
from typing import Any, Literal, Protocol, runtime_checkable
import weakref

import torch
from e3nn import o3
from model.pbe_operator.e3nn_compat import _spherical_harmonics
from torch import nn
from torch.nn import functional as F

from model.pbe_operator.adaptive_quadrature_v3 import (
    ClassicalGridTemplate,
    _segment_sum,
)
from model.pbe_operator.electronic_precision import (
    module_floating_dtype,
)
from model.pbe_operator.segmented_ops import contiguous_segment_sum
from model.pbe_operator.smooth_pair_features import symmetric_pair_features
from model.pbe_operator.radial_grid_charts import (
    RadialImportanceQuantileChart,
    StickBreakingRadialChart,
)


def _irrep_normalization_scale(equivariant: torch.Tensor, dims: tuple[int, ...], floor: float,
                               mode: str = "clamp") -> torch.Tensor:
    """Per-atom RMS of one irrep degree for the spoke-feature normalization.

    mode "clamp" (historical): sqrt(mean x^2) clamped at ``floor``.  At an atom whose site symmetry admits no
    invariant of this degree (the carbon of Td methane for l = 1, 2, 5; inversion centres for odd l) the RMS is float
    noise and d(x / rms)/dx ~ 1 / rms makes the forces blow up.
    mode "c1": rms above ``floor``, floor/2 + rms^2/(2 floor) below -- identical to the historical function wherever
    rms >= floor, C1 across it, finite at rms = 0 (M1 uses floor 0.05; control C1).
    mode "smooth": sqrt(mean x^2 + floor^2).
    The mode and floor are attributes of each head (``normalization_mode`` / ``normalization_floor``), set from
    HubSpokeGridConfig.irrep_norm_mode / irrep_norm_floor.  MLES_IRREP_NORM_SMOOTH (0 clamp, 1 smooth, 2 c1) and
    MLES_IRREP_NORM_FLOOR override them for diagnostics only.
    """
    override = os.environ.get("MLES_IRREP_NORM_FLOOR")
    if override:
        floor = float(override)
    forced = os.environ.get("MLES_IRREP_NORM_SMOOTH")
    if forced:
        mode = {"0": "clamp", "1": "smooth", "2": "c1"}[forced]
    mean_square = equivariant.square().mean(dim=dims, keepdim=True)
    if mode == "smooth":
        return (mean_square + floor * floor).sqrt()
    if mode == "c1":
        safe = mean_square.clamp_min(floor * floor).sqrt()
        return torch.where(mean_square >= floor * floor, safe, 0.5 * floor + mean_square / (2.0 * floor))
    if mode != "clamp":
        raise ValueError(f"unknown irrep normalization mode {mode!r}")
    return mean_square.sqrt().clamp_min(floor)


_ATOM_TO_POINT_SEGMENTS: OrderedDict[
    int,
    tuple[
        weakref.ReferenceType[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
] = OrderedDict()


def _wrap_positions_in_periodic_cell(
    positions: torch.Tensor,
    cell: torch.Tensor,
    *,
    inverse_cell: torch.Tensor | None = None,
) -> torch.Tensor:
    """Choose a differentiable primary-cell representative of each atom.

    Periodic neighbor enumeration uses a finite set of lattice translations.
    Canonicalizing the input coordinates first makes that finite enumeration
    independent of the (otherwise arbitrary) lattice image stored by an MD
    integrator.  The integer image is detached: away from an exact boundary
    the wrapped coordinate has the exact identity geometry derivative, while
    crossing a boundary changes only the periodic representative.

    Lattice vectors occupy the rows of ``cell``, matching the PySCF and
    periodic-NAO convention used throughout this repository.
    """

    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("periodic positions must have shape [batch,atoms,3]")
    if cell.ndim == 2:
        cell = cell.unsqueeze(0).expand(positions.shape[0], -1, -1)
    if cell.shape != (positions.shape[0], 3, 3):
        raise ValueError("periodic cell must have shape [3,3] or [batch,3,3]")
    if inverse_cell is None:
        inverse_cell = torch.linalg.inv(cell)
    elif inverse_cell.shape != cell.shape:
        raise ValueError("periodic inverse cell must match the batched cell")
    fractional = torch.einsum("bai,bij->baj", positions, inverse_cell)
    fractional = fractional - torch.floor(fractional.detach())
    return torch.einsum("bai,bij->baj", fractional, cell)


def _atom_to_point_segment_plan(point_atoms: torch.Tensor):
    key = id(point_atoms)
    cached = _ATOM_TO_POINT_SEGMENTS.get(key)
    if cached is not None and cached[0]() is point_atoms:
        _ATOM_TO_POINT_SEGMENTS.move_to_end(key)
        return cached[1:]
    order = torch.argsort(point_atoms, stable=True)
    sorted_atoms = point_atoms.index_select(0, order)
    unique, counts = torch.unique_consecutive(sorted_atoms, return_counts=True)
    _ATOM_TO_POINT_SEGMENTS[key] = (weakref.ref(point_atoms), order, unique, counts)
    while len(_ATOM_TO_POINT_SEGMENTS) > 64:
        _ATOM_TO_POINT_SEGMENTS.popitem(last=False)
    return order, unique, counts


class _AtomToPointIrrepGather(torch.autograd.Function):
    """Atom-to-point gather with a contiguous segmented mixed transpose."""

    @staticmethod
    def forward(atom_values: torch.Tensor, point_atoms: torch.Tensor):
        return atom_values.index_select(1, point_atoms)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        del output
        atom_values, point_atoms = inputs
        order, unique, counts = _atom_to_point_segment_plan(point_atoms)
        ctx.atom_count = int(atom_values.shape[1])
        ctx.save_for_backward(order, unique, counts)
        ctx.save_for_forward(point_atoms)

    @staticmethod
    def jvp(ctx, atom_tangent, _point_atoms_tangent):
        if atom_tangent is None:
            return None
        (point_atoms,) = ctx.saved_tensors
        return atom_tangent.index_select(1, point_atoms)

    @staticmethod
    def backward(ctx, point_bar):
        order, unique, counts = ctx.saved_tensors
        point_first = point_bar.movedim(1, 0)
        flattened = point_first.reshape(len(order), -1).index_select(0, order)
        reduced = contiguous_segment_sum(flattened, counts)
        atom_first = point_bar.new_zeros(ctx.atom_count, flattened.shape[-1]).index_copy(
            0, unique, reduced
        )
        atom_bar = atom_first.reshape(
            ctx.atom_count, point_bar.shape[0], *point_bar.shape[2:]
        ).movedim(0, 1)
        return atom_bar, None


def _atom_to_point_irrep_gather(
    atom_values: torch.Tensor,
    point_atoms: torch.Tensor,
) -> torch.Tensor:
    if os.environ.get("NAO_SEGMENTED_IRREP_TRANSPOSE", "0") == "1":
        return _AtomToPointIrrepGather.apply(atom_values, point_atoms)
    return atom_values.index_select(1, point_atoms)


__all__ = [
    "AtomwiseEquivariantTwoVectorFrame",
    "AtomwiseL1ResidualRotation",
    "AtomwiseReferenceFreeLieFrame",
    "AtomwiseReferenceFreeFrame",
    "AtomwiseSymmetryGatedResidualRotation",
    "AtomwiseTwoVectorFrame",
    "DirectCDFSpokeHead",
    "EquiformerV3HubAdapter",
    "HubBackbone",
    "HubGridPooledResidualEnergy",
    "HubResidualXCMeasureHead",
    "HubSpokeGridConfig",
    "HubSpokeGridController",
    "HubSpokeGridDiagnostics",
    "HubSpokeTransferReport",
    "HubSpokeTensorProductHead",
    "NequIPXLHubAdapter",
    "PositiveSpokeRadialMap",
    "QuantileSpokeRadialMap",
    "ResolutionPortableQuantileController",
    "ResolutionAwareAngularMask",
    "StickBreakingSpokeRadialMap",
    "transfer_hub_spoke_state_dict",
    "rotation_vector_to_matrix",
    "proper_octahedral_rotations",
    "lebedev_octahedral_permutations",
    "expand_symmetry_averaged_template",
    "l2_spherical_to_cartesian_tensor",
    "two_vector_rotation_frame",
]


HubSpokeRadialMode = Literal["residual", "absolute"]
HubSpokeRadialChart = Literal["triangle", "stick", "quantile"]
HubSpokeResolutionTransfer = Literal["linear", "floor", "nearest"]


def _forward_ad_spherical_harmonics(l_max: int, directions: torch.Tensor) -> torch.Tensor:
    """Component-normalized harmonics without the scripted e3nn wrapper.

    e3nn's public module dispatches through TorchScript, which attempts to
    access the storage of forward-AD dual tensors.  The generated polynomial
    authority underneath is composed entirely of ordinary torch operations
    and therefore supports exact JVPs.  Exclude the scalar l=0 column to match
    calls requesting degrees ``1..l_max``.
    """

    compiled = _compiled_spherical_harmonics(directions)
    if compiled is not None:
        return compiled(int(l_max), directions)
    unit = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True).clamp_min(
        1.0e-30
    )
    values = _spherical_harmonics(int(l_max), unit[..., 0], unit[..., 1], unit[..., 2])
    return values[..., 1:]


def _harmonics_degrees(l_max: int, directions: torch.Tensor) -> torch.Tensor:
    unit = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True).clamp_min(
        1.0e-30
    )
    values = _spherical_harmonics(l_max, unit[..., 0], unit[..., 1], unit[..., 2])
    return values[..., 1:]


_SH_COMPILED: dict[str, Any] = {}


def _compiled_spherical_harmonics(directions: torch.Tensor):
    """The harmonics polynomial (and its autograd backward) as one compiled elementwise kernel
    (MLES_SH_COMPILE=1, default, CUDA, no forward-AD dual inputs): the generated e3nn polynomial is ~1.9k
    elementwise launches per evaluation at l_max 12 and as many again in its backward (the grid-point placement of
    the trunk, run in the context and recomputed in the force backward).  dynamic=True: one graph per l_max for any
    point count.  None: the eager polynomial."""
    if os.environ.get("MLES_SH_COMPILE", "1") != "1" or directions.device.type != "cuda":
        return None
    from torch.autograd import forward_ad
    if getattr(forward_ad, "_current_level", -1) >= 0:      # inside a forward-AD (dual) region: eager (exact JVPs)
        return None
    if "fn" not in _SH_COMPILED:
        from model.grids.becke import independent_shapes, persistent_compile_cache   # duck shaping off (see there)
        persistent_compile_cache()
        _SH_COMPILED["fn"] = independent_shapes(torch.compile(_harmonics_degrees, dynamic=True))
    return _SH_COMPILED["fn"]


def _softplus_inverse(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp_min(1.0e-12)
    return value + torch.log(-torch.expm1(-value))


def _element_indices(
    atomic_numbers: torch.Tensor,
    elements: tuple[int, ...],
) -> torch.Tensor:
    supported = torch.as_tensor(
        elements,
        dtype=atomic_numbers.dtype,
        device=atomic_numbers.device,
    )
    matches = atomic_numbers[:, None] == supported[None]
    if not bool(matches.any(dim=-1).all()):
        missing = sorted(set(atomic_numbers.detach().cpu().tolist()) - set(elements))
        raise ValueError(f"unsupported hub-and-spoke elements: {missing}")
    return matches.to(torch.long).argmax(dim=-1)


def _segment_sum_batch(values: torch.Tensor, labels: torch.Tensor, segments: int) -> torch.Tensor:
    """Segment sum over axis one of a homogeneous molecular batch."""

    if values.ndim < 2:
        raise ValueError("batched segment values need batch and item axes")
    output = values.new_zeros((values.shape[0], segments, *values.shape[2:]))
    output.index_add_(1, labels, values)
    return output


def _unpack_valid_spoke_rows(
    values: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    row_dim: int,
) -> torch.Tensor:
    """Replace a packed valid-spoke axis by padded atom/direction axes.

    Element-dependent Lebedev rules have fewer physical spokes on some atoms.
    Direct-CDF heads evaluate only those physical spokes; the radial chart,
    however, uses the template's padded ``[atom,direction]`` representation.
    Keeping the conversion explicit prevents padded directions from becoming
    fake head evaluations while preserving the existing vectorized chart.
    """

    if valid_mask.ndim != 2 or valid_mask.dtype != torch.bool:
        raise ValueError("valid spoke mask must be a Boolean [atom,direction] tensor")
    row_dim %= values.ndim
    indices = torch.nonzero(valid_mask.reshape(-1), as_tuple=False).flatten()
    if values.shape[row_dim] != len(indices):
        raise ValueError(
            "packed spoke row count does not match the heterogeneous template"
        )
    flat_shape = list(values.shape)
    flat_shape[row_dim] = valid_mask.numel()
    padded = values.new_zeros(flat_shape)
    padded.index_copy_(row_dim, indices.to(device=values.device), values)
    structured_shape = (
        flat_shape[:row_dim]
        + list(valid_mask.shape)
        + flat_shape[row_dim + 1 :]
    )
    return padded.reshape(structured_shape)


@runtime_checkable
class HubBackbone(Protocol):
    """Common atom-hub contract used by every spoke decoder."""

    feature_irreps: o3.Irreps
    feature_widths: tuple[int, ...]
    l_max: int

    def hub_features(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Return ``[atoms, multiplicity_l, 2*l+1]`` tensors by degree."""


@dataclass(frozen=True)
class HubSpokeGridConfig:
    """Configuration of a band-limited hub-to-spoke radial decoder."""

    backbone: str = "nequip-xl"
    radial_mode: HubSpokeRadialMode = "residual"
    radial_chart: HubSpokeRadialChart = "triangle"
    quantile_bins: int = 8
    quantile_direct_scale: bool = False
    quantile_direct_parameters: bool = False
    quantile_height_logit_bound: float = 2.0
    quantile_derivative_log_bound: float = math.log(4.0)
    quantile_scale_log_bound: float = math.log(4.0)
    l_max: int = 4
    feature_widths: tuple[int, ...] = (320, 96, 64, 32, 32)
    cutoff_angstrom: float = 5.0
    average_neighbors: float = 8.0
    seed: int = 20260724
    slot_embedding_channels: int = 24
    # Legacy checkpoint-schema field only.  No resolution embedding enters
    # the spoke context now that production uses a fixed Lebedev-50 rule.
    resolution_embedding_channels: int = 0
    weight_hidden_channels: int = 192
    residual_log_scale: float = 1.0
    # A fresh Adam update is approximately sign-normalized.  The direct TP-up
    # head has orders-of-magnitude stronger gradients than the legacy
    # coefficient decoder, so this explicit physical scale keeps its first
    # warmup update within a few percent of the parent radial increments.
    spoke_field_scale: float = 0.05
    normalize_equivariant_features: bool = True
    direct_irrep_norm_floor: float = 1.0e-6
    # Irrep normalization of every spoke head of this controller.  "clamp" keeps the historical form (floor
    # direct_irrep_norm_floor for the direct-CDF head, 1e-6 for TP heads); "c1" / "smooth" use irrep_norm_floor
    # (see _irrep_normalization_scale).  M1 (scripts/qm9_cs_boundary.py) sets c1 with 0.05.
    irrep_norm_mode: str = "clamp"
    irrep_norm_floor: float = 0.05
    # After a molecule is canonicalized, these identity-initialized
    # channel-wise matrices let every readout use labelled body-axis
    # components instead of immediately quotienting them away through an
    # equivariant dot product.
    canonical_feature_mixing: bool = False
    learned_global_moment_frame: bool = False
    enable_isotropic_residual: bool = False
    base_radii_trainable: bool = True
    direct_spokes: bool = False
    tie_direct_spoke_evaluations: bool = False
    enable_frame_id_embedding: bool = False
    density_derivative_floor: float = 1.0e-18
    elements: tuple[int, ...] = (1, 6, 8)
    enable_frame_rotation: bool = False
    # Opt-in cell-aware radial saturation (molecules): each spoke's radii are
    # smoothly saturated at L = margin x (soft-min distance along the spoke to the
    # Becke size-adjusted cell boundary of any neighbour).  Shells that would sit
    # in other atoms' cells (zero own weight, zero gradient) move inside the own
    # cell; vacuum-facing spokes keep their full radial extent.  Off by default.
    cell_saturation: bool = False
    cell_saturation_margin: float = 1.4
    cell_saturation_power: float = 2.0
    cell_saturation_softmin_bohr: float = 0.3
    frame_epsilon: float = 1.0e-10
    frame_mode: str = "two-vector"
    frame_maximum_angle_degrees: float = 20.0
    frame_symmetry_threshold: float = 0.1
    # Reference-free and atom-feature l1/l2 frames need an absolute input scale:
    # normalizing a near-zero symmetric moment by the norm of other near-zero
    # candidates otherwise gives false unit confidence and singular forces.
    # Zero preserves historical checkpoints until this option is qualified.
    frame_moment_absolute_floor: float = 0.0
    # Diagnostic: when the transverse line is unresolved, use the isotropic
    # rule rather than an axis rule carrying an arbitrary azimuthal gauge.
    frame_axis_to_isotropic: bool = False
    # The deterministic hierarchy defines the one production orientation.
    # Its scale controls conditioning relative to the learned residual; seed
    # confidence never blends or replicates quadrature operators.
    frame_seed_scale: float = 1.0 / 30.0
    frame_output_scale: float = 0.1
    frame_moment_channels: int = 3
    frame_moment_hierarchy: float = 1.0 / 8.0
    frame_degeneracy_threshold: float = 1.0e-6
    # Opt-in quotient representative for a *resolved* l=2 eigenline. This
    # changes only a Lebedev-octahedral slot permutation, not the quadrature.
    # It does not resolve an axially symmetric (degenerate l=2) environment.
    frame_eigenline_gauge: str = "signed-vector"
    # SG-1+l=2 frame controls.  ``frame_seed_scale`` is eta_SG1 and
    # ``frame_output_scale`` is gamma_rot for this mode.  The dimensionless
    # discriminant gate uses frame_sg1_degeneracy_tau**6, while the fixed
    # laboratory tensor is used only when that gate detects an SG-1
    # eigengap degeneracy.
    frame_sg1_degeneracy_tau: float = 1.0e-3
    # Atom-local learned-l=2 salt mode.  This gate is evaluated on the
    # unsalted learned tensor itself; unlike the SG-1 mode it has no global
    # molecular geometry input.  The laboratory salt is the sole initial
    # frame and fades as the learned eigenspectrum resolves.
    frame_learned_degeneracy_tau: float = 1.0e-3
    frame_laboratory_salt_scale: float = 1.0e-4
    # Zero-jet salted Gram--Schmidt controls.  ``frame_output_scale`` is
    # gamma_GS, while these values set the Gram-determinant confidence scale
    # and the magnitude of the two fixed laboratory seed vectors.
    frame_gs_degeneracy_tau: float = 0.3
    frame_gs_salt_scale: float = 1.0
    frame_gs_salt_floor_fraction: float = 1.0
    frame_axis_samples: int = 4
    frame_isotropic_samples: int = 8
    protected_core_shells: tuple[int, ...] = (0, 0, 0)
    xc_reweight_mode: str = "none"
    direct_xc_reweights: bool = False
    condition_direct_xc_reweights: bool = False
    minimum_xc_reweight: float = 0.5
    maximum_xc_reweight: float = 2.0
    measure_down_channels: int = 8
    measure_radial_channels: int = 8
    measure_hidden_channels: int = 128
    residual_energy_mode: str = "none"
    residual_backbone_mode: str = "shared"
    residual_backbone_initialization: str = "copy"
    residual_down_channels: int = 8
    residual_radial_channels: int = 8
    residual_point_channels: int = 24
    residual_l_max: int = 4
    residual_cycles: int = 1
    residual_message_layers: int = 2
    residual_hidden_channels: int = 128
    residual_energy_scale_ha: float = 0.01
    state_conditioning: str = "none"
    state_conditioning_scale: float = 0.05

    def __post_init__(self) -> None:
        if self.backbone not in {"nequip-xl", "equiformer-v3", "injected"}:
            raise ValueError(f"unsupported hub backbone {self.backbone!r}")
        if self.radial_mode not in {"residual", "absolute"}:
            raise ValueError("hub radial mode must be residual or absolute")
        if self.radial_chart not in {"triangle", "stick", "quantile"}:
            raise ValueError("hub radial chart must be triangle, stick, or quantile")
        if self.radial_chart in {"stick", "quantile"} and self.radial_mode != "residual":
            raise ValueError("the stick and quantile radial charts are identity-residual only")
        if self.quantile_bins not in {4, 6, 8, 12, 16}:
            raise ValueError("quantile RQS bins must be one of 4, 6, 8, 12, or 16")
        if self.quantile_direct_scale and self.radial_chart != "quantile":
            raise ValueError("the direct spoke-scale readout requires a quantile chart")
        if self.quantile_direct_parameters and self.radial_chart != "quantile":
            raise ValueError("direct CDF parameters require a quantile chart")
        if self.quantile_direct_parameters and self.quantile_direct_scale:
            raise ValueError(
                "direct CDF parameters replace, rather than augment, the "
                "legacy direct-scale readout"
            )
        if (
            min(
                self.quantile_height_logit_bound,
                self.quantile_derivative_log_bound,
                self.quantile_scale_log_bound,
            )
            <= 0.0
        ):
            raise ValueError("direct quantile bounds must be positive")
        if self.l_max < 0:
            raise ValueError("hub maximum degree cannot be negative")
        if len(self.feature_widths) != self.l_max + 1:
            raise ValueError("hub feature widths must contain one value per l")
        if min(self.feature_widths) < 1:
            raise ValueError("hub feature widths must be positive")
        if (
            min(
                self.slot_embedding_channels,
                self.weight_hidden_channels,
            )
            < 1
        ):
            raise ValueError("hub decoder widths must be positive")
        if self.cutoff_angstrom <= 0.0:
            raise ValueError("hub cutoff must be positive")
        if self.average_neighbors <= 0.0:
            raise ValueError("average neighbor count must be positive")
        if self.residual_log_scale <= 0.0:
            raise ValueError("residual log scale must be positive")
        if self.spoke_field_scale <= 0.0:
            raise ValueError("spoke field scale must be positive")
        if self.density_derivative_floor <= 0.0:
            raise ValueError("density derivative floor must be positive")
        if self.frame_epsilon <= 0.0:
            raise ValueError("frame epsilon must be positive")
        if self.frame_mode not in {
            "global-sg1",
            "global-sg1-two-vector",
            "global-sg1-legacy-two-vector",
            "legacy-two-vector",
            "canonical-two-vector",
            "canonical-seeded-two-vector",
            "canonical-quaternion",
            "canonical-l2",
            "equivariant-two-vector",
            "two-vector",
            "l1-lie",
            "symmetry-gated-lie",
            "reference-free-lie",
            "reference-free-l1-l2",
            "atom-feature-l1-l2",
            "sg1-l2",
            "learned-l2-salt",
            "salted-two-vector",
        }:
            raise ValueError("unknown atomwise frame mode")
        if self.frame_mode in {
            "reference-free-l1-l2",
            "reference-free-lie",
            "atom-feature-l1-l2",
            "sg1-l2",
            "learned-l2-salt",
        } and self.l_max < 2:
            raise ValueError("the selected reference-free frame requires Equiformer l=2")
        if not 0.0 < self.frame_maximum_angle_degrees < 45.0:
            raise ValueError("the residual frame angle must lie inside one symmetry cell")
        if self.frame_symmetry_threshold <= 0.0:
            raise ValueError("the frame symmetry threshold must be positive")
        if self.frame_moment_absolute_floor < 0.0:
            raise ValueError("the absolute frame-moment floor cannot be negative")
        if self.direct_irrep_norm_floor <= 0.0:
            raise ValueError("the direct-CDF irrep normalization floor must be positive")
        if self.irrep_norm_mode not in ("clamp", "c1", "smooth"):
            raise ValueError("irrep_norm_mode must be clamp, c1 or smooth")
        if self.irrep_norm_floor <= 0.0:
            raise ValueError("the irrep normalization floor must be positive")
        if self.frame_seed_scale <= 0.0:
            raise ValueError("the deterministic frame seed scale must be positive")
        if self.frame_output_scale <= 0.0:
            raise ValueError("the frame output scale must be positive")
        if self.frame_moment_channels < 1:
            raise ValueError("the frame needs at least one moment channel")
        if not 0.0 < self.frame_moment_hierarchy < 1.0:
            raise ValueError("the frame moment hierarchy must lie in (0,1)")
        if not 0.0 < self.frame_degeneracy_threshold < 1.0:
            raise ValueError("the frame degeneracy threshold must lie in (0,1)")
        if self.frame_eigenline_gauge not in {"signed-vector", "projector-column"}:
            raise ValueError("invalid frame eigenline gauge")
        if not 0.0 < self.frame_sg1_degeneracy_tau < 1.0:
            raise ValueError("the SG-1 degeneracy scale must lie in (0,1)")
        if not 0.0 < self.frame_learned_degeneracy_tau < 1.0:
            raise ValueError("the learned-l=2 degeneracy scale must lie in (0,1)")
        if not 0.0 < self.frame_gs_degeneracy_tau <= 1.0:
            raise ValueError("the Gram--Schmidt degeneracy scale must lie in (0,1]")
        if self.frame_gs_salt_scale <= 0.0:
            raise ValueError("the Gram--Schmidt laboratory salt must be positive")
        if not 0.0 < self.frame_gs_salt_floor_fraction <= 1.0:
            raise ValueError("the G--S salt floor fraction must lie in (0,1]")
        if not 0.0 < self.frame_laboratory_salt_scale < 1.0:
            raise ValueError("the laboratory salt scale must lie in (0,1)")
        if min(self.frame_axis_samples, self.frame_isotropic_samples) < 1:
            raise ValueError("symmetry-audit sample counts must be positive")
        if self.quantile_direct_parameters and self.direct_spokes:
            raise ValueError(
                "direct per-frame spokes are incompatible with the shared direct-CDF decoder"
            )
        if self.quantile_direct_parameters and self.state_conditioning != "none":
            raise ValueError("electronic-state adapters are not defined for direct CDF parameters")
        if self.tie_direct_spoke_evaluations and not self.direct_spokes:
            raise ValueError("tied direct spoke evaluations require direct-spoke mode")
        if self.enable_frame_id_embedding and self.direct_spokes:
            raise ValueError("frame-ID conditioning is incompatible with direct-spoke mode")
        if len(self.protected_core_shells) != len(self.elements):
            raise ValueError("protected core-shell counts must match the element list")
        if min(self.protected_core_shells) < 0:
            raise ValueError("protected core-shell counts cannot be negative")
        if self.xc_reweight_mode not in {
            "none",
            "bounded",
            "unbounded",
        }:
            raise ValueError("unknown hub XC reweight mode")
        if self.direct_xc_reweights and self.xc_reweight_mode == "none":
            raise ValueError("direct XC reweights require an active XC reweight mode")
        if self.condition_direct_xc_reweights and not self.direct_xc_reweights:
            raise ValueError("conditioned direct XC reweights require a direct weight table")
        if (
            min(
                self.measure_down_channels,
                self.measure_radial_channels,
                self.measure_hidden_channels,
            )
            < 1
        ):
            raise ValueError("hub measure-head channels must be positive")
        if self.xc_reweight_mode == "bounded" and not (
            0.0 < self.minimum_xc_reweight < 1.0 < self.maximum_xc_reweight
        ):
            raise ValueError("bounded hub XC reweights must strictly contain one")
        if self.residual_energy_mode not in {
            "none",
            "atom_only",
            "grid_only",
            "grid_pooled",
        }:
            raise ValueError("unknown hub residual-energy mode")
        if self.residual_backbone_mode not in {"shared", "independent"}:
            raise ValueError("unknown hub residual-backbone mode")
        if self.residual_backbone_initialization not in {"copy", "fresh"}:
            raise ValueError("unknown hub residual-backbone initialization")
        if (
            min(
                self.residual_down_channels,
                self.residual_radial_channels,
                self.residual_point_channels,
                self.residual_hidden_channels,
            )
            < 1
        ):
            raise ValueError("hub residual channel counts must be positive")
        if self.residual_l_max < 0 or (
            self.residual_energy_mode != "none" and self.residual_l_max > self.l_max
        ):
            raise ValueError("hub residual TP-up degree must lie between zero and hub l_max")
        if self.residual_message_layers < 0:
            raise ValueError("hub residual atom-message layer count cannot be negative")
        if self.residual_cycles not in {1, 2}:
            raise ValueError("hub residual supports one or two TP cycles")
        if self.residual_energy_scale_ha <= 0.0:
            raise ValueError("hub residual energy scale must be positive")
        if self.state_conditioning not in {"none", "charge-spin"}:
            raise ValueError("unknown hub state-conditioning mode")
        if self.state_conditioning != "none" and self.radial_chart != "quantile":
            raise ValueError("charge/spin conditioning currently requires a quantile chart")
        if self.state_conditioning_scale <= 0.0:
            raise ValueError("state-conditioning scale must be positive")
        if self.residual_energy_mode != "none" and self.direct_spokes:
            raise ValueError("hub residual energy requires geometry-dependent hub features")


class _HubGaussianRBF(nn.Module):
    """Small differentiable Gaussian radial basis used by Branch B."""

    def __init__(self, minimum: float, maximum: float, channels: int) -> None:
        super().__init__()
        if channels < 2 or maximum <= minimum:
            raise ValueError("invalid hub residual Gaussian RBF")
        centers = torch.linspace(
            minimum,
            maximum,
            channels,
            dtype=torch.float32,
        )
        spacing = float(centers[1] - centers[0])
        self.register_buffer("centers", centers)
        self.inverse_width = 1.0 / max(spacing, 1.0e-6)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        difference = (values.to(self.centers)[..., None] - self.centers) * self.inverse_width
        return torch.exp(-difference.square())


class HubResidualXCMeasureHead(nn.Module):
    """Positive geometry-only residual XC measure on Hub/Spoke points.

    Atom irreps are contracted with the live point directions (TP-down), then
    combined with radial and transported-measure metadata.  The scalar output
    is initialized to the exact identity ratio.  Molecular partition-aware
    per-atom normalization remains centralized in the XC functional.
    """

    def __init__(
        self,
        template: ClassicalGridTemplate | Any,
        config: HubSpokeGridConfig,
    ) -> None:
        super().__init__()
        self.mode = str(config.xc_reweight_mode)
        self.l_max = int(config.l_max)
        down_channels = int(config.measure_down_channels)
        radial_channels = int(config.measure_radial_channels)
        hidden_channels = int(config.measure_hidden_channels)
        self.maximum_radius = 1.25 * float(torch.linalg.vector_norm(template.offsets, dim=-1).max())
        self.down_projections = nn.ModuleList(
            [
                nn.Linear(config.feature_widths[degree], down_channels).float()
                for degree in range(self.l_max + 1)
            ]
        )
        self.radial_rbf = _HubGaussianRBF(
            0.0,
            self.maximum_radius,
            radial_channels,
        )
        inputs = (self.l_max + 1) * down_channels + radial_channels + 3
        self.network = nn.Sequential(
            nn.Linear(inputs, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
        ).float()
        self.readout = nn.Linear(hidden_channels, 1).float()
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.minimum = float(config.minimum_xc_reweight)
        self.maximum = float(config.maximum_xc_reweight)
        if self.mode == "bounded":
            probability = (1.0 - self.minimum) / (self.maximum - self.minimum)
            self.identity_logit_shift = math.log(probability / (1.0 - probability))
        else:
            self.identity_logit_shift = 0.0

    def forward(
        self,
        features: list[torch.Tensor],
        radii: torch.Tensor,
        transported_atomic_weights: torch.Tensor,
        directions: torch.Tensor,
        parent_atoms: torch.Tensor,
        atoms: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        unbatched = radii.ndim == 1
        if unbatched:
            radii = radii.unsqueeze(0)
            transported_atomic_weights = transported_atomic_weights.unsqueeze(0)
            directions = directions.unsqueeze(0)
            features = [value.unsqueeze(0) for value in features]
        harmonic_rows = [
            o3.spherical_harmonics(
                degree,
                directions.to(dtype=torch.float32),
                normalize=True,
                normalization="component",
            )
            for degree in range(self.l_max + 1)
        ]
        down_rows = []
        for degree, (feature, projection, harmonic) in enumerate(
            zip(
                features[: self.l_max + 1],
                self.down_projections,
                harmonic_rows,
                strict=True,
            )
        ):
            compressed = projection(feature.transpose(-1, -2).to(dtype=torch.float32))
            down_rows.append(
                torch.einsum(
                    "bpmd,bpm->bpd",
                    compressed[:, parent_atoms],
                    harmonic,
                )
                / math.sqrt(float(2 * degree + 1))
            )
        radial = self.radial_rbf(radii)
        absolute_weight = transported_atomic_weights.abs()
        atom_weight_mean = _segment_sum_batch(
            absolute_weight,
            parent_atoms,
            atoms,
        ) / _segment_sum_batch(
            torch.ones_like(absolute_weight),
            parent_atoms,
            atoms,
        ).clamp_min(1.0)
        relative_weight = absolute_weight / atom_weight_mean[:, parent_atoms].clamp_min(1.0e-30)
        point_inputs = torch.cat(
            (
                *down_rows,
                radial,
                (radii / self.maximum_radius).to(radial).unsqueeze(-1),
                torch.log(relative_weight.clamp_min(1.0e-30)).to(radial).unsqueeze(-1),
                transported_atomic_weights.sign().to(radial).unsqueeze(-1),
            ),
            dim=-1,
        )
        logits = self.readout(self.network(point_inputs)).squeeze(-1) / math.sqrt(
            float(self.network[0].out_features)
        )
        if self.mode == "unbounded":
            ratio = torch.exp(logits)
        elif self.mode == "bounded":
            ratio = self.minimum + (self.maximum - self.minimum) * torch.sigmoid(
                logits + self.identity_logit_shift
            )
        else:  # pragma: no cover - construction contract
            raise RuntimeError("inactive XC measure head was evaluated")
        if unbatched:
            return ratio.squeeze(0), logits.squeeze(0)
        return ratio, logits


class HubGridPooledResidualEnergy(nn.Module):
    """Geometry-only TP-down/TP-up residual energy on a Hub/Spoke grid.

    The existing NequIP atom irreps are first contracted with the current
    atom-to-point directions (TP-down).  Learned scalar point states are then
    pooled back into atom-centred spherical moments with the normalized
    transported quadrature measure (TP-up).  Invariant moment norms and the
    original scalar atom features feed a distance-conditioned atom message
    network and an atomwise scalar energy.

    The final readout is zero initialized.  Attaching this module to an
    existing learned grid is therefore an exact function-preserving lift.
    """

    bohr_to_angstrom = 0.529177210903

    def __init__(
        self,
        template: ClassicalGridTemplate | Any,
        config: HubSpokeGridConfig,
        *,
        backbone: nn.Module,
    ) -> None:
        super().__init__()
        self.mode = str(config.residual_energy_mode)
        self.independent_backbone = config.residual_backbone_mode == "independent"
        self.backbone = copy.deepcopy(backbone) if self.independent_backbone else None
        self.l_max = int(config.residual_l_max)
        self.cycles = int(config.residual_cycles)
        self.energy_scale_ha = float(config.residual_energy_scale_ha)
        self.maximum_radius = 1.25 * float(torch.linalg.vector_norm(template.offsets, dim=-1).max())
        down_channels = int(config.residual_down_channels)
        radial_channels = int(config.residual_radial_channels)
        point_channels = int(config.residual_point_channels)
        hidden_channels = int(config.residual_hidden_channels)
        self.down_projections = nn.ModuleList(
            [
                nn.Linear(config.feature_widths[degree], down_channels).float()
                for degree in range(self.l_max + 1)
            ]
        )
        self.radial_rbf = _HubGaussianRBF(
            0.0,
            self.maximum_radius,
            radial_channels,
        )
        point_inputs = (self.l_max + 1) * down_channels + radial_channels + 3
        self.point_projection = nn.Sequential(
            nn.Linear(point_inputs, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, point_channels),
            nn.SiLU(),
        ).float()
        self.cycle_point_projection = copy.deepcopy(self.point_projection)
        moment_multiplicity = radial_channels * point_channels
        self.up_projections = nn.ModuleList(
            [
                nn.Linear(
                    moment_multiplicity,
                    config.feature_widths[degree],
                ).float()
                for degree in range(self.l_max + 1)
            ]
        )
        self.equivariant_self = nn.ModuleList(
            [
                nn.Linear(width, width, bias=False).float()
                for width in config.feature_widths[: self.l_max + 1]
            ]
        )
        self.equivariant_neighbor = nn.ModuleList(
            [
                nn.Linear(width, width, bias=False).float()
                for width in config.feature_widths[: self.l_max + 1]
            ]
        )
        self.equivariant_radial_gate = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(radial_channels, width),
                    nn.SiLU(),
                    nn.Linear(width, width),
                ).float()
                for width in config.feature_widths[: self.l_max + 1]
            ]
        )
        invariant_channels = (self.l_max + 1) * radial_channels * point_channels
        self.moment_projection = nn.Sequential(
            nn.Linear(invariant_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        ).float()
        self.feature_projection = nn.Sequential(
            nn.Linear(sum(config.feature_widths), hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        ).float()
        self.atom_normalization = nn.LayerNorm(hidden_channels).float()
        cutoff_bohr = config.cutoff_angstrom / self.bohr_to_angstrom
        self.cutoff_bohr = float(cutoff_bohr)
        self.distance_rbf = _HubGaussianRBF(
            0.0,
            cutoff_bohr,
            radial_channels,
        )
        self.message_layers = nn.ModuleList()
        for _ in range(config.residual_message_layers):
            self.message_layers.append(
                nn.ModuleDict(
                    {
                        "message": nn.Sequential(
                            nn.Linear(
                                hidden_channels + radial_channels,
                                hidden_channels,
                            ),
                            nn.SiLU(),
                            nn.Linear(hidden_channels, hidden_channels),
                        ).float(),
                        "update_block": nn.Sequential(
                            nn.LayerNorm(hidden_channels),
                            nn.Linear(hidden_channels, hidden_channels),
                            nn.SiLU(),
                            nn.Linear(hidden_channels, hidden_channels),
                        ).float(),
                    }
                )
            )
        self.energy_head = nn.Linear(hidden_channels, 1).float()
        nn.init.zeros_(self.energy_head.weight)
        nn.init.zeros_(self.energy_head.bias)

    @staticmethod
    def _as_batch(
        values: torch.Tensor,
        expected_unbatched_ndim: int,
    ) -> tuple[torch.Tensor, bool]:
        unbatched = values.ndim == expected_unbatched_ndim
        return (values.unsqueeze(0) if unbatched else values), unbatched

    def forward(
        self,
        features: list[torch.Tensor],
        radii: torch.Tensor,
        transported_atomic_weights: torch.Tensor,
        directions: torch.Tensor,
        positions: torch.Tensor,
        parent_atoms: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        radii, unbatched = self._as_batch(radii, 1)
        weights, weights_unbatched = self._as_batch(
            transported_atomic_weights,
            1,
        )
        directions, directions_unbatched = self._as_batch(directions, 2)
        positions, positions_unbatched = self._as_batch(positions, 2)
        if not (unbatched == weights_unbatched == directions_unbatched == positions_unbatched):
            raise ValueError("hub residual inputs mix batched and unbatched values")
        if self.backbone is not None:
            if unbatched:
                if cell is None:
                    features = self.backbone.hub_features(
                        positions.squeeze(0),
                        atomic_numbers,
                    )[: self.l_max + 1]
                else:
                    features = self.backbone.hub_features_batch(
                        positions,
                        atomic_numbers,
                        cell_bohr=cell,
                    )[: self.l_max + 1]
            elif hasattr(self.backbone, "hub_features_batch"):
                feature_arguments = {}
                if cell is not None:
                    feature_arguments["cell_bohr"] = cell
                features = self.backbone.hub_features_batch(
                    positions,
                    atomic_numbers,
                    **feature_arguments,
                )[: self.l_max + 1]
            else:
                rows = [
                    self.backbone.hub_features(
                        value,
                        atomic_numbers,
                    )[: self.l_max + 1]
                    for value in positions
                ]
                features = [
                    torch.stack([row[degree] for row in rows]) for degree in range(self.l_max + 1)
                ]
        batched_features = [
            value.unsqueeze(0) if unbatched else value for value in features[: self.l_max + 1]
        ]
        batch_size, points = radii.shape
        atoms = positions.shape[1]
        if (
            weights.shape != radii.shape
            or directions.shape != (batch_size, points, 3)
            or parent_atoms.shape != (points,)
        ):
            raise ValueError("hub residual point-cloud shapes are inconsistent")

        feature_invariants = []
        for degree, feature in enumerate(batched_features):
            if feature.ndim != 4 or feature.shape[-1] != 2 * degree + 1:
                raise ValueError(f"hub l={degree} feature has an invalid shape")
            feature = feature.to(dtype=torch.float32)
            feature_invariants.append(
                feature.squeeze(-1)
                if degree == 0
                else feature.square().sum(dim=-1).add(1.0e-16).sqrt()
            )
        feature_state = self.feature_projection(torch.cat(feature_invariants, dim=-1))
        moment_rms: list[torch.Tensor] = []
        point_state_rms = feature_state.new_zeros(())
        if self.mode in {"grid_only", "grid_pooled"}:
            harmonic_rows = [
                o3.spherical_harmonics(
                    degree,
                    directions.to(dtype=torch.float32),
                    normalize=True,
                    normalization="component",
                )
                for degree in range(self.l_max + 1)
            ]
            down_rows = []
            for degree, (feature, projection, harmonic) in enumerate(
                zip(
                    batched_features,
                    self.down_projections,
                    harmonic_rows,
                    strict=True,
                )
            ):
                compressed = projection(feature.transpose(-1, -2).to(dtype=torch.float32))
                down_rows.append(
                    torch.einsum(
                        "bpmd,bpm->bpd",
                        compressed[:, parent_atoms],
                        harmonic,
                    )
                    / math.sqrt(float(2 * degree + 1))
                )

            radial = self.radial_rbf(radii)
            atom_weight_sum = _segment_sum_batch(
                weights.abs(),
                parent_atoms,
                atoms,
            ).clamp_min(1.0e-30)
            atom_weight_mean = atom_weight_sum / _segment_sum_batch(
                torch.ones_like(weights),
                parent_atoms,
                atoms,
            ).clamp_min(1.0)
            relative_weight = weights.abs() / atom_weight_mean[:, parent_atoms]
            point_inputs = torch.cat(
                (
                    *down_rows,
                    radial,
                    (radii / self.maximum_radius).to(radial).unsqueeze(-1),
                    torch.log(relative_weight.clamp_min(1.0e-30)).to(radial).unsqueeze(-1),
                    weights.sign().to(radial).unsqueeze(-1),
                ),
                dim=-1,
            )
            point_state = self.point_projection(point_inputs)
            point_state_rms = point_state.square().mean().sqrt()

            normalized_weight = (
                weights
                / _segment_sum_batch(
                    weights,
                    parent_atoms,
                    atoms,
                ).clamp_min(1.0e-30)[:, parent_atoms]
            ).to(point_state)
            weighted_radial_state = (
                normalized_weight[..., None, None]
                * point_state[..., :, None]
                * radial[..., None, :]
            )
            invariant_rows = []
            moments = []
            for degree, harmonic in enumerate(harmonic_rows):
                moment = _segment_sum_batch(
                    weighted_radial_state[..., None] * harmonic[..., None, None, :],
                    parent_atoms,
                    atoms,
                )
                moments.append(moment)
                moment_rms.append(moment.square().mean().sqrt())
                invariant = (
                    moment.squeeze(-1)
                    if degree == 0
                    else moment.square().sum(dim=-1).add(1.0e-16).sqrt()
                )
                invariant_rows.append(invariant.flatten(start_dim=2))
            if self.cycles == 2:
                displacement = positions[:, :, None] - positions[:, None, :]
                distance = torch.linalg.vector_norm(
                    displacement,
                    dim=-1,
                )
                edge_mask = (distance < self.cutoff_bohr) & ~torch.eye(
                    atoms,
                    dtype=torch.bool,
                    device=distance.device,
                )[None]
                distance_features = self.distance_rbf(distance)
                neighbor_count = edge_mask.sum(
                    dim=-1,
                    keepdim=True,
                ).clamp_min(1)
                updated_features = []
                for degree, (
                    feature,
                    moment,
                    up_projection,
                    self_projection,
                    neighbor_projection,
                    radial_gate,
                ) in enumerate(
                    zip(
                        batched_features,
                        moments,
                        self.up_projections,
                        self.equivariant_self,
                        self.equivariant_neighbor,
                        self.equivariant_radial_gate,
                        strict=True,
                    )
                ):
                    up = up_projection(
                        moment.permute(0, 1, 4, 2, 3).flatten(start_dim=-2)
                    ).transpose(-1, -2)
                    base = feature.to(dtype=torch.float32) + up
                    self_message = self_projection(base.transpose(-1, -2)).transpose(-1, -2)
                    neighbor_values = neighbor_projection(base.transpose(-1, -2)).transpose(-1, -2)
                    gate = radial_gate(distance_features)
                    neighbor_message = (
                        neighbor_values[:, None]
                        * gate[..., None]
                        * edge_mask[..., None, None].to(neighbor_values.dtype)
                    ).sum(dim=2) / neighbor_count[..., None]
                    updated_features.append(
                        base + (self_message + neighbor_message) / math.sqrt(2.0)
                    )

                cycle_down = []
                for degree, (
                    feature,
                    projection,
                    harmonic,
                ) in enumerate(
                    zip(
                        updated_features,
                        self.down_projections,
                        harmonic_rows,
                        strict=True,
                    )
                ):
                    compressed = projection(feature.transpose(-1, -2))
                    cycle_down.append(
                        torch.einsum(
                            "bpmd,bpm->bpd",
                            compressed[:, parent_atoms],
                            harmonic,
                        )
                        / math.sqrt(float(2 * degree + 1))
                    )
                cycle_inputs = torch.cat(
                    (
                        *cycle_down,
                        radial,
                        (radii / self.maximum_radius).to(radial).unsqueeze(-1),
                        torch.log(relative_weight.clamp_min(1.0e-30)).to(radial).unsqueeze(-1),
                        weights.sign().to(radial).unsqueeze(-1),
                    ),
                    dim=-1,
                )
                point_state = self.cycle_point_projection(cycle_inputs)
                point_state_rms = point_state.square().mean().sqrt()
                weighted_radial_state = (
                    normalized_weight[..., None, None]
                    * point_state[..., :, None]
                    * radial[..., None, :]
                )
                invariant_rows = []
                moment_rms = []
                for degree, harmonic in enumerate(harmonic_rows):
                    moment = _segment_sum_batch(
                        weighted_radial_state[..., None] * harmonic[..., None, None, :],
                        parent_atoms,
                        atoms,
                    )
                    moment_rms.append(moment.square().mean().sqrt())
                    invariant = (
                        moment.squeeze(-1)
                        if degree == 0
                        else moment.square().sum(dim=-1).add(1.0e-16).sqrt()
                    )
                    invariant_rows.append(invariant.flatten(start_dim=2))
            moment_state = self.moment_projection(torch.cat(invariant_rows, dim=-1))
            feature_state = (
                moment_state if self.mode == "grid_only" else feature_state + moment_state
            )
        state = self.atom_normalization(feature_state)

        displacement = positions[:, :, None] - positions[:, None, :]
        if cell is not None:
            batch_cell = cell.to(displacement)
            if batch_cell.ndim == 2:
                batch_cell = batch_cell.unsqueeze(0).expand(batch_size, -1, -1)
            if batch_cell.shape != (batch_size, 3, 3):
                raise ValueError("hub residual periodic cell has an invalid shape")
            inverse_cell = torch.linalg.inv(batch_cell)
            fractional = torch.einsum(
                "baic,bcd->baid", displacement, inverse_cell
            )
            fractional = fractional - torch.round(fractional.detach())
            displacement = torch.einsum(
                "baic,bcd->baid", fractional, batch_cell
            )
        # The diagonal self-displacements are exactly zero.  A raw vector
        # norm has a finite first derivative there but an undefined Hessian,
        # even after its contribution is masked.  The clamped squared norm
        # gives the inactive diagonal a constant higher-order jet.
        distance = displacement.square().sum(dim=-1).clamp_min(self.epsilon**2).sqrt()
        edge_mask = (distance < self.cutoff_bohr) & ~torch.eye(
            atoms,
            dtype=torch.bool,
            device=distance.device,
        )[None]
        distance_features = self.distance_rbf(distance)
        normalizer = edge_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        for layer in self.message_layers:
            neighbor = state[:, None].expand(-1, atoms, -1, -1)
            message = layer["message"](torch.cat((neighbor, distance_features), dim=-1))
            message = (message * edge_mask[..., None].to(message.dtype)).sum(dim=2) / normalizer
            state = state + layer["update_block"](state + message)
        atomic_energy = self.energy_scale_ha * self.energy_head(state).squeeze(-1)
        energy = atomic_energy.sum(dim=-1)
        diagnostics = {
            "geometry_residual_atomic_energy": atomic_energy,
            "geometry_residual_moment_rms_by_l": (
                torch.stack(moment_rms) if moment_rms else state.new_zeros(self.l_max + 1)
            ),
            "geometry_residual_state_rms": state.square().mean().sqrt(),
            "geometry_residual_point_state_rms": point_state_rms,
        }
        if unbatched:
            energy = energy.squeeze(0)
            diagnostics["geometry_residual_atomic_energy"] = atomic_energy.squeeze(0)
        return energy, diagnostics


def two_vector_rotation_frame(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    epsilon: float = 1.0e-10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Construct a differentiable right-handed frame from two polar vectors.

    The returned matrices store the three axes as columns, so applying the
    frame to a canonical Lebedev direction is ``U @ u``.
    """

    if first.shape != second.shape or first.shape[-1] != 3:
        raise ValueError("frame vectors must have matching [...,3] shapes")
    first_norm = torch.linalg.vector_norm(first, dim=-1)
    second_norm = torch.linalg.vector_norm(second, dim=-1)
    e1 = first / first_norm[..., None].clamp_min(epsilon)
    transverse = second - (e1 * second).sum(dim=-1, keepdim=True) * e1
    transverse_norm = torch.linalg.vector_norm(transverse, dim=-1)
    e2 = transverse / transverse_norm[..., None].clamp_min(epsilon)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    # This reorthogonalization limits accumulated roundoff after the cross
    # product while preserving a positive determinant.
    e2 = torch.linalg.cross(e3, e1, dim=-1)
    frame = torch.stack((e1, e2, e3), dim=-1)
    quality = torch.linalg.vector_norm(torch.linalg.cross(first, second, dim=-1), dim=-1) / (
        first_norm * second_norm
    ).clamp_min(epsilon)
    identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
    orthogonality = torch.linalg.matrix_norm(frame.mT @ frame - identity, dim=(-2, -1))
    cosine = ((torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return frame, {
        "frame_first_norm": first_norm,
        "frame_second_norm": second_norm,
        "frame_quality": quality,
        "frame_orthogonality_error": orthogonality,
        "frame_determinant": torch.linalg.det(frame),
        "frame_rotation_angle": torch.acos(cosine),
    }


def rotation_vector_to_matrix(rotation: torch.Tensor) -> torch.Tensor:
    """Stable Rodrigues exponential for an axis-angle vector.

    ``torch.sinc`` supplies the analytic zero-angle limits of both Rodrigues
    coefficients, so this primitive never normalizes an undefined axis and
    remains composable under the controller's forward-over-reverse first jet.
    """

    if rotation.shape[-1] != 3:
        raise ValueError("rotation vectors must have shape [...,3]")
    x, y, z = rotation.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack(
        (
            zero,
            -z,
            y,
            z,
            zero,
            -x,
            -y,
            x,
            zero,
        ),
        dim=-1,
    ).reshape(*rotation.shape[:-1], 3, 3)
    # Express both Rodrigues coefficients as analytic functions of theta^2.
    # Calling ``vector_norm`` at the exactly zero cold-start vector gives a
    # valid first derivative but an undefined reverse-over-forward mixed rule
    # in PyTorch (the norm's Hessian contains 0/0).  The clamped generic branch
    # plus the explicit even series keeps both branches finite before
    # ``where`` selects the exact small-angle polynomial.
    angle_square = rotation.square().sum(dim=-1)
    safe_angle_square = angle_square.clamp_min(1.0e-8)
    safe_angle = safe_angle_square.sqrt()
    sine_generic = torch.sin(safe_angle) / safe_angle
    cosine_generic = (1.0 - torch.cos(safe_angle)) / safe_angle_square
    sine_series = 1.0 - angle_square / 6.0 + angle_square.square() / 120.0
    cosine_series = 0.5 - angle_square / 24.0 + angle_square.square() / 720.0
    small = angle_square < 1.0e-8
    sine_over_angle = torch.where(small, sine_series, sine_generic)
    one_minus_cosine_over_angle_square = torch.where(small, cosine_series, cosine_generic)
    identity = torch.eye(3, dtype=rotation.dtype, device=rotation.device).expand(
        *rotation.shape[:-1], 3, 3
    )
    return (
        identity
        + sine_over_angle[..., None, None] * skew
        + one_minus_cosine_over_angle_square[..., None, None] * (skew @ skew)
    )


def _bounded_rotation_vector(value: torch.Tensor, maximum_angle: float) -> torch.Tensor:
    """Smoothly bound an axis-angle vector with a finite mixed jet at zero."""

    scaled_square = value.square().sum(dim=-1) / maximum_angle**2
    series = 1.0 - scaled_square / 3.0 + 2.0 * scaled_square.square() / 15.0
    safe_magnitude = scaled_square.clamp_min(1.0e-8).sqrt()
    generic = torch.tanh(safe_magnitude) / safe_magnitude
    multiplier = torch.where(scaled_square < 1.0e-8, series, generic)
    return value * multiplier[..., None]


def proper_octahedral_rotations(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return the 24 proper signed-permutation rotations of a cube."""

    rows: list[torch.Tensor] = []
    import itertools

    for permutation in itertools.permutations(range(3)):
        base = torch.zeros(3, 3, dtype=dtype, device=device)
        base[
            torch.arange(3, device=base.device),
            torch.as_tensor(permutation, device=base.device),
        ] = 1
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            candidate = torch.as_tensor(signs, dtype=dtype, device=device)[:, None] * base
            if float(torch.linalg.det(candidate)) > 0.0:
                rows.append(candidate)
    result = torch.stack(rows)
    if result.shape != (24, 3, 3):  # pragma: no cover - construction proof
        raise RuntimeError("proper octahedral group construction failed")
    return result


def lebedev_octahedral_permutations(
    directions: torch.Tensor,
    *,
    tolerance: float = 1.0e-10,
) -> torch.Tensor:
    """Return the point permutation induced by every proper cube rotation."""

    directions = torch.as_tensor(directions)
    if directions.ndim != 2 or directions.shape[-1] != 3:
        raise ValueError("Lebedev directions must have shape [points,3]")
    directions = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True).clamp_min(
        1.0e-30
    )
    group = proper_octahedral_rotations(dtype=directions.dtype, device=directions.device)
    rotated = torch.einsum("gij,pj->gpi", group, directions)
    distance = torch.cdist(rotated.reshape(-1, 3), directions).reshape(
        len(group), len(directions), len(directions)
    )
    minimum, permutation = distance.min(dim=-1)
    if float(minimum.max().detach().cpu()) > tolerance:
        raise ValueError("direction set is not closed under the cube group")
    expected = torch.arange(len(directions), device=directions.device)
    for row in permutation:
        if not torch.equal(row.sort().values, expected):
            raise ValueError("cube action does not induce a point permutation")
    return permutation


def _quotient_so3_orientation_design(
    samples: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    candidates: int = 512,
) -> torch.Tensor:
    """Nested farthest-point design on the orientation quotient SO(3)/O.

    A low-discrepancy Haar-SO(3) candidate bank is mapped from cube
    coordinates by the Shoemake quaternion transform.  Greedy selection uses
    the geodesic distance minimized over right multiplication by all 24
    proper octahedral symmetries.  Consequently the small design spends its
    samples on physically distinct Lebedev orientations instead of wasting
    them on cube-equivalent rotations.
    """

    if samples < 1:
        raise ValueError("orientation design needs at least one sample")
    if candidates < samples:
        raise ValueError("orientation candidate bank is too small")
    index = torch.arange(candidates - 1, dtype=dtype, device=device)
    u = (index + 0.5) / float(candidates - 1)
    inverse_golden = (math.sqrt(5.0) - 1.0) * 0.5
    v = torch.frac((index + 0.5) * inverse_golden)
    w = torch.frac((index + 0.5) * inverse_golden**2)
    quaternion = torch.stack(
        (
            torch.sqrt(1.0 - u) * torch.sin(2.0 * math.pi * v),
            torch.sqrt(1.0 - u) * torch.cos(2.0 * math.pi * v),
            torch.sqrt(u) * torch.sin(2.0 * math.pi * w),
            torch.sqrt(u) * torch.cos(2.0 * math.pi * w),
        ),
        dim=-1,
    )
    qx, qy, qz, qw = quaternion.unbind(dim=-1)
    rotations = torch.stack(
        (
            1.0 - 2.0 * (qy.square() + qz.square()),
            2.0 * (qx * qy - qz * qw),
            2.0 * (qx * qz + qy * qw),
            2.0 * (qx * qy + qz * qw),
            1.0 - 2.0 * (qx.square() + qz.square()),
            2.0 * (qy * qz - qx * qw),
            2.0 * (qx * qz - qy * qw),
            2.0 * (qy * qz + qx * qw),
            1.0 - 2.0 * (qx.square() + qy.square()),
        ),
        dim=-1,
    ).reshape(candidates - 1, 3, 3)
    rotations = torch.cat((torch.eye(3, dtype=dtype, device=device)[None], rotations), dim=0)
    cube = proper_octahedral_rotations(dtype=dtype, device=device)
    selected = [0]
    while len(selected) < samples:
        chosen = rotations[selected]
        relative = chosen.mT[None, :, None] @ rotations[:, None, None] @ cube[None, None]
        cosine = (torch.diagonal(relative, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
        # For every candidate, the nearest selected quotient point has the
        # largest cube-aligned cosine.  The farthest candidate minimizes it.
        nearest_cosine = cosine.max(dim=-1).values.max(dim=-1).values
        nearest_cosine[torch.as_tensor(selected, device=device)] = torch.inf
        selected.append(int(nearest_cosine.argmin().detach().cpu()))
    return rotations[torch.as_tensor(selected, device=device)]


def expand_symmetry_averaged_template(
    template: Any,
    *,
    axis_samples: int = 4,
    isotropic_samples: int = 4,
) -> Any:
    """Expand a consistent Lebedev template into operator-mixture copies.

    Copy zero is the fully oriented rule.  The following ``axis_samples``
    copies sample the C4 azimuthal fundamental interval, and the remaining
    copies form a small fixed SO(3)/O isotropic design.  Raw weights are not
    divided between copies: the geometry-dependent operator coefficients,
    which sum to one per original point, are applied after the exact Becke
    partition.

    The transformation is deliberately in-place and must run before any
    radial chart or decoder binds the template.  This retains the established
    template type and AO basis while making the enlarged topology explicit.
    """

    if getattr(template, "symmetry_operator_expanded", False):
        if int(template.symmetry_axis_samples) != int(axis_samples) or int(
            template.symmetry_isotropic_samples
        ) != int(isotropic_samples):
            raise ValueError("template was expanded with different sample counts")
        return template
    if not hasattr(template, "point_index"):
        raise TypeError("symmetry averaging requires a consistent-Lebedev template")
    if min(int(axis_samples), int(isotropic_samples)) < 1:
        raise ValueError("symmetry averaging needs positive sample counts")

    axis_samples = int(axis_samples)
    isotropic_samples = int(isotropic_samples)
    copies = 1 + axis_samples + isotropic_samples
    old_directions = int(template.maximum_directions)
    atoms = len(template.atomic_numbers)
    old_point_index = template.point_index.detach().clone()
    old_offsets = template.offsets.detach().clone()
    old_weights = template.raw_weights.detach().clone()

    offsets: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    parents: list[torch.Tensor] = []
    point_blocks: list[torch.Tensor] = []
    point_shells: list[torch.Tensor] = []
    point_kinds: list[torch.Tensor] = []
    point_samples: list[torch.Tensor] = []
    point_index = torch.full(
        (atoms, copies * old_directions, template.maximum_shells),
        -1,
        dtype=torch.long,
        device=old_offsets.device,
    )
    cursor = 0
    for atom in range(atoms):
        shell_count = int(template.element_shell_counts[template.atom_element_indices[atom]])
        for shell in range(shell_count):
            source = old_point_index[atom, :old_directions, shell]
            if bool((source < 0).any()):
                raise RuntimeError("source Lebedev spoke topology is incomplete")
            block = int(template.point_blocks[source[0]])
            for copy_index in range(copies):
                start = cursor
                stop = start + old_directions
                offsets.append(old_offsets[source])
                weights.append(old_weights[source])
                parents.append(
                    torch.full(
                        (old_directions,),
                        atom,
                        dtype=torch.long,
                        device=old_offsets.device,
                    )
                )
                point_blocks.append(
                    torch.full(
                        (old_directions,),
                        block,
                        dtype=torch.long,
                        device=old_offsets.device,
                    )
                )
                point_shells.append(
                    torch.full(
                        (old_directions,),
                        shell,
                        dtype=torch.long,
                        device=old_offsets.device,
                    )
                )
                if copy_index == 0:
                    kind, sample = 0, 0
                elif copy_index <= axis_samples:
                    kind, sample = 1, copy_index - 1
                else:
                    kind, sample = 2, copy_index - 1 - axis_samples
                point_kinds.append(
                    torch.full(
                        (old_directions,),
                        kind,
                        dtype=torch.long,
                        device=old_offsets.device,
                    )
                )
                point_samples.append(
                    torch.full(
                        (old_directions,),
                        sample,
                        dtype=torch.long,
                        device=old_offsets.device,
                    )
                )
                direction_start = copy_index * old_directions
                point_index[
                    atom,
                    direction_start : direction_start + old_directions,
                    shell,
                ] = torch.arange(start, stop, dtype=torch.long, device=old_offsets.device)
                cursor = stop

    template.offsets = torch.cat(offsets)
    template.raw_weights = torch.cat(weights)
    template.parent_atoms = torch.cat(parents)
    template.point_blocks = torch.cat(point_blocks)
    template.point_shells = torch.cat(point_shells)
    template.atomic_grid_sizes = template.atomic_grid_sizes * copies
    template.block_sizes = template.block_sizes * copies
    template.maximum_atom_grid_size = int(template.atomic_grid_sizes.max().detach().cpu())
    template.maximum_directions = copies * old_directions
    template.element_direction_counts = template.element_direction_counts * copies
    template.direction_mask = (
        torch.arange(
            template.maximum_directions,
            device=old_offsets.device,
        )[None]
        < template.element_direction_counts[:, None]
    )
    template.lebedev_directions = template.lebedev_directions.repeat(1, copies, 1)
    template.lebedev_weights = template.lebedev_weights.repeat(1, copies)
    template.point_index = point_index
    template.structured_valid_mask = point_index >= 0
    template.structured_valid_indices = torch.nonzero(
        template.structured_valid_mask.reshape(-1), as_tuple=False
    ).flatten()
    template.structured_physical_indices = point_index[template.structured_valid_mask]
    structured_parent_weights = old_weights.new_zeros(point_index.shape)
    structured_parent_weights[template.structured_valid_mask] = template.raw_weights[
        template.structured_physical_indices
    ]
    template.structured_parent_weights = structured_parent_weights
    radius = torch.linalg.vector_norm(template.offsets, dim=-1)
    template.point_directions = template.offsets / radius[:, None].clamp_min(1.0e-30)
    template.register_buffer("symmetry_orientation_kind", torch.cat(point_kinds))
    template.register_buffer("symmetry_orientation_sample", torch.cat(point_samples))
    phases = (
        math.pi
        * (torch.arange(axis_samples, dtype=old_offsets.dtype, device=old_offsets.device) + 0.5)
        / (2.0 * axis_samples)
    )
    zero = torch.zeros_like(phases)
    axis_vectors = torch.stack((zero, zero, phases), dim=-1)
    template.register_buffer("symmetry_axis_rotations", rotation_vector_to_matrix(axis_vectors))
    template.register_buffer(
        "symmetry_isotropic_rotations",
        _quotient_so3_orientation_design(
            isotropic_samples,
            dtype=old_offsets.dtype,
            device=old_offsets.device,
        ),
    )
    template.symmetry_operator_expanded = True
    template.symmetry_axis_samples = axis_samples
    template.symmetry_isotropic_samples = isotropic_samples
    template.symmetry_original_directions = old_directions
    return template


def l2_spherical_to_cartesian_tensor(values: torch.Tensor) -> torch.Tensor:
    """Convert component-normalized e3nn ``l=2`` rows to ST tensors.

    The fixed map follows the real-harmonic ordering used by e3nn and the
    Equiformer adapter.  In particular, applying it to
    ``Y_2(u)`` returns ``u u^T - I/3``.  That identity fixes both the basis
    convention and normalization and is covered by rotation tests.
    """

    if values.shape[-1] != 5:
        raise ValueError("l=2 features must end in five real components")
    q0, q1, q2, q3, q4 = values.unbind(dim=-1)
    inverse_sqrt_15 = 1.0 / math.sqrt(15.0)
    inverse_sqrt_5 = 1.0 / math.sqrt(5.0)
    xx = -q2 * inverse_sqrt_5 / 3.0 - q4 * inverse_sqrt_15
    yy = 2.0 * q2 * inverse_sqrt_5 / 3.0
    zz = -q2 * inverse_sqrt_5 / 3.0 + q4 * inverse_sqrt_15
    xy = q1 * inverse_sqrt_15
    xz = q0 * inverse_sqrt_15
    yz = q3 * inverse_sqrt_15
    return torch.stack(
        (
            xx,
            xy,
            xz,
            xy,
            yy,
            yz,
            xz,
            yz,
            zz,
        ),
        dim=-1,
    ).reshape(*values.shape[:-1], 3, 3)


class AtomwiseSG1L2Frame(nn.Module):
    """One SG-1-salted learned ``l=2`` orientation per atom.

    The positive-charge second moment supplies one common molecular frame.
    A single global equivariant projection of the Equiformer ``l=2``
    channels supplies the atom-local correction.  That projection is exactly
    zero initialized, so the learned tensor has zero value and zero geometry
    jet at cold start.  A fixed laboratory symmetric-traceless tensor enters
    only through a smooth SG-1 eigengap-discriminant gate.

    The eigendecomposition is deliberately left in its octahedral quotient:
    eigenvector signs and proper signed-axis permutations merely permute the
    Lebedev-50 point set.  No laboratory-coordinate eigenvector sign rule is
    imposed.
    """

    def __init__(
        self,
        tensor_channels: int,
        *,
        sg1_scale: float,
        output_scale: float,
        degeneracy_tau: float = 1.0e-3,
        laboratory_salt_scale: float = 1.0e-4,
        epsilon: float = 1.0e-10,
    ) -> None:
        super().__init__()
        if tensor_channels < 1:
            raise ValueError("the SG-1 frame needs positive l=2 channels")
        if min(sg1_scale, output_scale, degeneracy_tau, laboratory_salt_scale, epsilon) <= 0:
            raise ValueError("SG-1 frame scales must be positive")
        if degeneracy_tau >= 1.0:
            raise ValueError("the SG-1 degeneracy scale must be less than one")
        if laboratory_salt_scale >= 1.0:
            raise ValueError("the laboratory salt scale must be less than one")
        self.tensor_channels = int(tensor_channels)
        self.sg1_scale = float(sg1_scale)
        self.output_scale = float(output_scale)
        self.degeneracy_tau = float(degeneracy_tau)
        self.laboratory_salt_scale = float(laboratory_salt_scale)
        self.epsilon = float(epsilon)
        # This is the unique global l=2 -> l=2 equivariant linear map across
        # channel multiplicities.  No scalar-conditioned mixing is used.
        self.tensor_projection = nn.Parameter(torch.zeros(tensor_channels, dtype=torch.float32))
        self.register_buffer("activation", torch.ones((), dtype=torch.float32), persistent=True)
        laboratory = torch.diag(torch.tensor((1.0, 0.0, -1.0), dtype=torch.float64))
        self.register_buffer(
            "laboratory_tensor",
            laboratory / math.sqrt(2.0),
            persistent=True,
        )

    def set_activation(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("frame activation must lie in [0,1]")
        self.activation.fill_(float(value))

    def _base_second_moment(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        cell: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the normalized traceless SG-1 or periodic-cell tensor."""

        if positions.ndim not in {2, 3} or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [atom,3] or [batch,atom,3]")
        atoms = positions.shape[-2]
        if atomic_numbers.shape != (atoms,):
            raise ValueError("atomic numbers do not match frame positions")
        if cell is not None:
            if cell.shape[-2:] != (3, 3):
                raise ValueError("periodic cell must end in [3,3]")
            if positions.ndim == 3 and cell.ndim == 2:
                cell = cell.unsqueeze(0).expand(positions.shape[0], -1, -1)
            if cell.ndim != positions.ndim:
                raise ValueError("periodic cell batch does not match positions")
            second = cell @ cell.mT
        else:
            charge = atomic_numbers.to(positions)
            total_charge = charge.sum().clamp_min(self.epsilon)
            center = torch.einsum("...ai,a->...i", positions, charge) / total_charge
            centered = positions - center[..., None, :]
            second = torch.einsum("a,...ai,...aj->...ij", charge, centered, centered)
        trace = torch.diagonal(second, dim1=-2, dim2=-1).sum(dim=-1)
        identity = torch.eye(3, dtype=positions.dtype, device=positions.device)
        traceless = second - trace[..., None, None] * identity / 3.0
        return traceless / trace.clamp_min(self.epsilon)[..., None, None]

    @staticmethod
    def _minimum_eigengap(eigenvalues: torch.Tensor) -> torch.Tensor:
        return (eigenvalues[..., 1:] - eigenvalues[..., :-1]).abs().min(dim=-1).values

    @staticmethod
    def _determinant_3x3(value: torch.Tensor) -> torch.Tensor:
        """Polynomial 3x3 determinant with a finite Hessian at zero."""

        return (
            value[..., 0, 0]
            * (value[..., 1, 1] * value[..., 2, 2] - value[..., 1, 2] * value[..., 2, 1])
            - value[..., 0, 1]
            * (value[..., 1, 0] * value[..., 2, 2] - value[..., 1, 2] * value[..., 2, 0])
            + value[..., 0, 2]
            * (value[..., 1, 0] * value[..., 2, 1] - value[..., 1, 1] * value[..., 2, 0])
        )

    def _spectral_projector_frame(
        self,
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract ordered eigenlines without the fused ``eigh`` vector rule.

        PyTorch's fused eigenvector mixed derivative is not composable for the
        forward-over-reverse force path.  For a nondegenerate symmetric 3x3
        tensor, each eigenprojector is instead the quadratic polynomial

            P_i = prod_{j != i} (T-lambda_j I)/(lambda_i-lambda_j).

        Projecting any nonorthogonal Cartesian candidate onto ``P_i`` selects
        the same eigenline; the detached strongest-candidate choice can only
        change its sign.  That sign is an octahedral permutation of the
        Lebedev rule and therefore has no physical spoke-label meaning.
        """

        eigenvalues = torch.linalg.eigvalsh(tensor)
        identity = torch.eye(3, dtype=tensor.dtype, device=tensor.device)
        projectors = []
        for index in range(3):
            others = [other for other in range(3) if other != index]
            left = tensor - eigenvalues[..., others[0], None, None] * identity
            right = tensor - eigenvalues[..., others[1], None, None] * identity
            denominator = (
                (eigenvalues[..., index] - eigenvalues[..., others[0]])
                * (eigenvalues[..., index] - eigenvalues[..., others[1]])
            )
            projector = (left @ right) / denominator[..., None, None]
            projectors.append(0.5 * (projector + projector.mT))
        projector = torch.stack(projectors, dim=-3)
        diagonal = torch.diagonal(projector, dim1=-2, dim2=-1)
        candidate_index = diagonal.detach().argmax(dim=-1)
        candidate = F.one_hot(candidate_index, num_classes=3).to(tensor)
        eigenline = torch.einsum("...kij,...kj->...ki", projector, candidate)
        eigenline = eigenline / torch.linalg.vector_norm(
            eigenline, dim=-1, keepdim=True
        ).clamp_min(self.epsilon)
        first = eigenline[..., 0, :]
        second = eigenline[..., 1, :]
        third = torch.linalg.cross(first, second, dim=-1)
        third = third / torch.linalg.vector_norm(third, dim=-1, keepdim=True).clamp_min(
            self.epsilon
        )
        second = torch.linalg.cross(third, first, dim=-1)
        frame = torch.stack((first, second, third), dim=-1)
        return eigenvalues, frame

    def _salted_sg1(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        cell: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        base = self._base_second_moment(positions, atomic_numbers, cell=cell)
        eigenvalues = torch.linalg.eigvalsh(base)
        # For a traceless 3x3 tensor the squared eigenvalue discriminant is
        # 4*(tr(S^2)/2)^3 - 27*det(S)^2.  This polynomial form is smooth even
        # at exact degeneracy, unlike differentiating an eigensolver merely
        # to construct the gate.
        quadratic = 0.5 * base.square().sum(dim=(-2, -1))
        discriminant = (
            4.0 * quadratic.pow(3) - 27.0 * self._determinant_3x3(base).square()
        ).clamp_min(0.0)
        tau_six = positions.new_tensor(self.degeneracy_tau).pow(6)
        laboratory_gate = tau_six / (discriminant + tau_six)
        laboratory = self.laboratory_tensor.to(base)
        salted = base + laboratory_gate[..., None, None] * self.laboratory_salt_scale * laboratory
        salted_values = torch.linalg.eigvalsh(salted)
        return salted, {
            "frame_sg1_discriminant": discriminant,
            "frame_laboratory_salt_gate": laboratory_gate,
            "frame_sg1_eigengap": self._minimum_eigengap(eigenvalues),
            "frame_salted_sg1_eigengap": self._minimum_eigengap(salted_values),
        }

    def forward(
        self,
        tensor_features: torch.Tensor,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if tensor_features.shape[-2:] != (self.tensor_channels, 5):
            raise ValueError("l=2 hub features have an invalid shape")
        if tensor_features.shape[:-2] != positions.shape[:-1]:
            raise ValueError("l=2 hub features do not match frame positions")
        tensor_channels = l2_spherical_to_cartesian_tensor(tensor_features)
        learned = torch.einsum(
            "c,...cij->...ij",
            self.tensor_projection.to(tensor_channels),
            tensor_channels,
        ) / math.sqrt(self.tensor_channels)
        # Frame geometry is cancellation sensitive and tiny eigengaps are the
        # explicit object of this construction, so carry it in FP64 even when
        # the Equiformer representation is FP32.
        learned = learned.to(torch.float64)
        salted, sg1_diagnostics = self._salted_sg1(
            positions.to(torch.float64),
            atomic_numbers,
            cell=None if cell is None else cell.to(torch.float64),
        )
        atoms = positions.shape[-2]
        if positions.ndim == 2:
            salted_by_atom = salted.unsqueeze(0).expand(atoms, -1, -1)
            sg1_by_atom = {
                name: value.expand(atoms) for name, value in sg1_diagnostics.items()
            }
        else:
            salted_by_atom = salted[:, None].expand(-1, atoms, -1, -1)
            sg1_by_atom = {
                name: value[:, None].expand(-1, atoms)
                for name, value in sg1_diagnostics.items()
            }
        activation = self.activation.to(learned)
        learned_term = activation * self.output_scale * learned
        sg1_term = self.sg1_scale * salted_by_atom
        frame_tensor = learned_term + sg1_term
        eigenvalues, frame = self._spectral_projector_frame(frame_tensor)
        final_gap = self._minimum_eigengap(eigenvalues)
        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        orthogonality = torch.linalg.matrix_norm(frame.mT @ frame - identity, dim=(-2, -1))
        cosine = ((torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(
            -1.0, 1.0
        )
        learned_norm = torch.sqrt(0.5 * learned_term.square().sum(dim=(-2, -1)))
        sg1_norm = torch.sqrt(0.5 * sg1_term.square().sum(dim=(-2, -1)))
        final_norm = torch.sqrt(0.5 * frame_tensor.square().sum(dim=(-2, -1)))
        quality = final_gap / final_norm.clamp_min(self.epsilon)
        laboratory_gate = sg1_by_atom["frame_laboratory_salt_gate"]
        degenerate = laboratory_gate > 0.5
        return frame, {
            "frame_first_norm": sg1_by_atom["frame_salted_sg1_eigengap"],
            "frame_second_norm": final_gap,
            "frame_quality": quality,
            "frame_orthogonality_error": orthogonality,
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": torch.acos(cosine),
            "frame_activation": activation.expand_as(final_gap),
            "frame_sg1_discriminant": sg1_by_atom["frame_sg1_discriminant"],
            "frame_laboratory_salt_gate": laboratory_gate,
            "frame_sg1_eigengap": sg1_by_atom["frame_sg1_eigengap"],
            "frame_salted_sg1_eigengap": sg1_by_atom["frame_salted_sg1_eigengap"],
            "frame_final_eigengap": final_gap,
            "frame_learned_tensor_norm": learned_norm,
            "frame_sg1_tensor_norm": sg1_norm,
            "frame_learned_to_sg1_ratio": learned_norm / sg1_norm.clamp_min(self.epsilon),
            "frame_tensor_norm": final_norm,
            "frame_degenerate": degenerate.to(final_gap),
            "frame_level3_dummy": degenerate.to(final_gap),
        }


class AtomwiseGlobalSG1Frame(nn.Module):
    """One salt-free deterministic SG-1 orientation shared by all atoms.

    The frame is extracted directly from the instantaneous positive-charge
    second moment.  It has no parameters, learned residual, stored reference,
    atom matching, or laboratory-coordinate perturbation.  Eigenvector signs
    remain an octahedral gauge of the Lebedev rule.
    """

    def __init__(self, *, epsilon: float = 1.0e-10) -> None:
        super().__init__()
        if epsilon <= 0.0:
            raise ValueError("the global SG-1 epsilon must be positive")
        self.epsilon = float(epsilon)

    _minimum_eigengap = staticmethod(AtomwiseSG1L2Frame._minimum_eigengap)
    _spectral_projector_frame = AtomwiseSG1L2Frame._spectral_projector_frame

    def _base_second_moment(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        cell: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if positions.ndim not in {2, 3} or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [atom,3] or [batch,atom,3]")
        atoms = positions.shape[-2]
        if atomic_numbers.shape != (atoms,):
            raise ValueError("atomic numbers do not match frame positions")
        if cell is not None:
            if cell.shape[-2:] != (3, 3):
                raise ValueError("periodic cell must end in [3,3]")
            if positions.ndim == 3 and cell.ndim == 2:
                cell = cell.unsqueeze(0).expand(positions.shape[0], -1, -1)
            if cell.ndim != positions.ndim:
                raise ValueError("periodic cell batch does not match positions")
            second = cell @ cell.mT
        else:
            charge = atomic_numbers.to(positions)
            total_charge = charge.sum().clamp_min(self.epsilon)
            center = torch.einsum("...ai,a->...i", positions, charge) / total_charge
            centered = positions - center[..., None, :]
            second = torch.einsum("a,...ai,...aj->...ij", charge, centered, centered)
        trace = torch.diagonal(second, dim1=-2, dim2=-1).sum(dim=-1)
        identity = torch.eye(3, dtype=positions.dtype, device=positions.device)
        traceless = second - trace[..., None, None] * identity / 3.0
        return traceless / trace.clamp_min(self.epsilon)[..., None, None]

    def forward(
        self,
        tensor_features: torch.Tensor,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del tensor_features
        base = self._base_second_moment(
            positions.to(torch.float64),
            atomic_numbers,
            cell=None if cell is None else cell.to(torch.float64),
        )
        eigenvalues, molecular_frame = self._spectral_projector_frame(base)
        gap = self._minimum_eigengap(eigenvalues)
        norm = torch.sqrt(0.5 * base.square().sum(dim=(-2, -1)))
        quality = gap / norm.clamp_min(self.epsilon)
        atoms = positions.shape[-2]
        if positions.ndim == 2:
            frame = molecular_frame.unsqueeze(0).expand(atoms, -1, -1)
            gap_by_atom = gap.expand(atoms)
            norm_by_atom = norm.expand(atoms)
            quality_by_atom = quality.expand(atoms)
        else:
            frame = molecular_frame[:, None].expand(-1, atoms, -1, -1)
            gap_by_atom = gap[:, None].expand(-1, atoms)
            norm_by_atom = norm[:, None].expand(-1, atoms)
            quality_by_atom = quality[:, None].expand(-1, atoms)
        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        orthogonality = torch.linalg.matrix_norm(
            frame.mT @ frame - identity, dim=(-2, -1)
        )
        cosine = (
            (torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
        ).clamp(-1.0, 1.0)
        return frame, {
            "frame_first_norm": gap_by_atom,
            "frame_second_norm": gap_by_atom,
            "frame_quality": quality_by_atom,
            "frame_orthogonality_error": orthogonality,
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": torch.acos(cosine),
            "frame_activation": gap_by_atom.new_ones(gap_by_atom.shape),
            "frame_sg1_eigengap": gap_by_atom,
            "frame_final_eigengap": gap_by_atom,
            "frame_sg1_tensor_norm": norm_by_atom,
        }


class AtomwiseLearnedL2SaltFrame(AtomwiseSG1L2Frame):
    """One learned local ``l=2`` frame with a degeneracy-triggered lab salt.

    There is no SG-1 or other molecular seed.  The unsalted equivariant tensor
    is a zero-initialized global projection of the Equiformer ``l=2`` channel
    multiplicity.  A fixed laboratory tensor selects the identity frame only
    while the learned tensor has a collapsed eigenspectrum::

        T_frame = T_learned + alpha(T_learned) * eta_lab * L_lab.

    The polynomial discriminant makes ``d alpha / d T`` exactly zero at the
    origin.  Consequently the cold frame is exactly identity and its learned
    geometry jet is exactly zero, while the projection weights receive a
    nonzero parameter gradient immediately.  Once the learned eigengaps are
    large relative to ``degeneracy_tau``, the salt tends to zero and the frame
    becomes equivariant modulo the octahedral symmetry of Lebedev-50.
    """

    def __init__(
        self,
        tensor_channels: int,
        *,
        output_scale: float,
        degeneracy_tau: float = 1.0e-3,
        laboratory_salt_scale: float = 3.0e-3,
        epsilon: float = 1.0e-10,
    ) -> None:
        # Do not initialize the SG-1 state from the parent class.  Its stable
        # spectral-projector and polynomial determinant routines are reused.
        nn.Module.__init__(self)
        if tensor_channels < 1:
            raise ValueError("the learned-l=2 frame needs positive l=2 channels")
        if min(output_scale, degeneracy_tau, laboratory_salt_scale, epsilon) <= 0:
            raise ValueError("learned-l=2 frame scales must be positive")
        if degeneracy_tau >= 1.0:
            raise ValueError("the learned-l=2 degeneracy scale must be less than one")
        if laboratory_salt_scale >= 1.0:
            raise ValueError("the laboratory salt scale must be less than one")
        self.tensor_channels = int(tensor_channels)
        self.output_scale = float(output_scale)
        self.degeneracy_tau = float(degeneracy_tau)
        self.laboratory_salt_scale = float(laboratory_salt_scale)
        self.epsilon = float(epsilon)
        self.tensor_projection = nn.Parameter(torch.zeros(tensor_channels, dtype=torch.float32))
        self.register_buffer("activation", torch.ones((), dtype=torch.float32), persistent=True)
        # Ascending eigenvalue order is (-x, 0*y, +z), hence the cold frame
        # returned by the ordered spectral projectors is exactly I.
        laboratory = torch.diag(torch.tensor((-1.0, 0.0, 1.0), dtype=torch.float64))
        self.register_buffer(
            "laboratory_tensor",
            laboratory / math.sqrt(2.0),
            persistent=True,
        )

    def forward(
        self,
        tensor_features: torch.Tensor,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del cell
        if tensor_features.shape[-2:] != (self.tensor_channels, 5):
            raise ValueError("l=2 hub features have an invalid shape")
        if tensor_features.shape[:-2] != positions.shape[:-1]:
            raise ValueError("l=2 hub features do not match frame positions")
        if atomic_numbers.shape != (positions.shape[-2],):
            raise ValueError("atomic numbers do not match frame positions")

        tensor_channels = l2_spherical_to_cartesian_tensor(tensor_features)
        learned = torch.einsum(
            "c,...cij->...ij",
            self.tensor_projection.to(tensor_channels),
            tensor_channels,
        ) / math.sqrt(self.tensor_channels)
        learned = learned.to(torch.float64)
        activation = self.activation.to(learned)
        learned_term = activation * self.output_scale * learned

        quadratic = 0.5 * learned_term.square().sum(dim=(-2, -1))
        discriminant = (
            4.0 * quadratic.pow(3)
            - 27.0 * self._determinant_3x3(learned_term).square()
        ).clamp_min(0.0)
        tau_six = learned_term.new_tensor(self.degeneracy_tau).pow(6)
        laboratory_gate = tau_six / (discriminant + tau_six)
        laboratory_term = (
            laboratory_gate[..., None, None]
            * self.laboratory_salt_scale
            * self.laboratory_tensor.to(learned_term)
        )
        frame_tensor = learned_term + laboratory_term
        learned_values = torch.linalg.eigvalsh(learned_term)
        eigenvalues, frame = self._spectral_projector_frame(frame_tensor)
        learned_gap = self._minimum_eigengap(learned_values)
        final_gap = self._minimum_eigengap(eigenvalues)

        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        orthogonality = torch.linalg.matrix_norm(frame.mT @ frame - identity, dim=(-2, -1))
        cosine = ((torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(
            -1.0, 1.0
        )
        learned_norm = torch.sqrt(0.5 * learned_term.square().sum(dim=(-2, -1)))
        salt_norm = torch.sqrt(0.5 * laboratory_term.square().sum(dim=(-2, -1)))
        final_norm = torch.sqrt(0.5 * frame_tensor.square().sum(dim=(-2, -1)))
        quality = final_gap / final_norm.clamp_min(self.epsilon)
        degenerate = laboratory_gate > 0.5
        return frame, {
            "frame_first_norm": learned_gap,
            "frame_second_norm": final_gap,
            "frame_quality": quality,
            "frame_orthogonality_error": orthogonality,
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": torch.acos(cosine),
            "frame_activation": activation.expand_as(final_gap),
            "frame_learned_discriminant": discriminant,
            "frame_laboratory_salt_gate": laboratory_gate,
            "frame_learned_eigengap": learned_gap,
            "frame_final_eigengap": final_gap,
            "frame_learned_tensor_norm": learned_norm,
            "frame_salt_tensor_norm": salt_norm,
            "frame_learned_to_salt_ratio": learned_norm / salt_norm.clamp_min(self.epsilon),
            "frame_tensor_norm": final_norm,
            "frame_degenerate": degenerate.to(final_gap),
            "frame_level3_dummy": degenerate.to(final_gap),
        }


class AtomwiseReferenceFreeFrame(nn.Module):
    """One reference-free ``l=1/l=2`` frame per atom.

    Three scale-separated local moments define the ordinary deterministic
    frame.  Zero-initialized Equiformer projections add learned vector and
    symmetric-traceless residuals, with seed confidence controlling only
    those residuals.  It never blends quadrature operators: every atom gets
    exactly one frame and therefore one Lebedev rule.

    The returned columns are ``[t, n x t, n]``.  Sign or transverse-line
    changes are deliberately not fixed in laboratory coordinates because
    they are proper-octahedral permutations of Lebedev-50.  A secondary
    equivariant vector handles weak transverse tensors; only an exact local
    degeneracy reaches the explicitly diagnosed Cartesian dummy.
    """

    def __init__(
        self,
        scalar_channels: int,
        vector_channels: int,
        tensor_channels: int,
        *,
        cutoff_bohr: float,
        strength_threshold: float,
        absolute_strength_floor: float = 0.0,
        seed_scale: float,
        output_scale: float,
        moment_channels: int = 3,
        moment_hierarchy: float = 1.0 / 8.0,
        degeneracy_threshold: float = 1.0e-6,
        epsilon: float = 1.0e-10,
    ) -> None:
        super().__init__()
        if min(scalar_channels, vector_channels, tensor_channels) < 1:
            raise ValueError("reference-free frame channels must be positive")
        if (
            min(
                cutoff_bohr,
                strength_threshold,
                seed_scale,
                output_scale,
                epsilon,
            )
            <= 0
        ):
            raise ValueError("reference-free frame scales must be positive")
        if moment_channels < 1:
            raise ValueError("reference-free frame needs moment channels")
        if not 0.0 < moment_hierarchy < 1.0:
            raise ValueError("moment hierarchy must lie in (0,1)")
        if not 0.0 < degeneracy_threshold < 1.0:
            raise ValueError("degeneracy threshold must lie in (0,1)")
        if absolute_strength_floor < 0.0:
            raise ValueError("absolute reference-free moment floor cannot be negative")
        self.scalar_channels = int(scalar_channels)
        self.vector_channels = int(vector_channels)
        self.tensor_channels = int(tensor_channels)
        self.cutoff_bohr = float(cutoff_bohr)
        self.strength_threshold = float(strength_threshold)
        self.absolute_strength_floor = float(absolute_strength_floor)
        self.seed_scale = float(seed_scale)
        self.output_scale = float(output_scale)
        self.moment_channels = int(moment_channels)
        self.moment_hierarchy = float(moment_hierarchy)
        self.degeneracy_threshold = float(degeneracy_threshold)
        self.epsilon = float(epsilon)
        self.scalar_norm = nn.LayerNorm(scalar_channels).float()
        self.vector_coefficients = nn.Linear(scalar_channels, vector_channels).float()
        self.tensor_coefficients = nn.Linear(scalar_channels, tensor_channels).float()
        nn.init.zeros_(self.vector_coefficients.weight)
        nn.init.zeros_(self.vector_coefficients.bias)
        nn.init.zeros_(self.tensor_coefficients.weight)
        nn.init.zeros_(self.tensor_coefficients.bias)
        self.register_buffer("activation", torch.ones((), dtype=torch.float32), persistent=True)

    def set_activation(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("frame activation must lie in [0,1]")
        self.activation.fill_(float(value))

    def _safe_vector_norm(self, value: torch.Tensor) -> torch.Tensor:
        square = value.square().sum(dim=-1)
        safe = square.clamp_min(self.epsilon**2).sqrt()
        return torch.where(square > self.epsilon**2, safe, torch.zeros_like(safe))

    def _safe_frobenius_norm(self, value: torch.Tensor) -> torch.Tensor:
        square = value.square().sum(dim=(-2, -1))
        safe = square.clamp_min(self.epsilon**2).sqrt()
        return torch.where(square > self.epsilon**2, safe, torch.zeros_like(safe))

    def _geometric_moments(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unbatched = positions.ndim == 2
        if unbatched:
            positions = positions.unsqueeze(0)
        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [atom,3] or [batch,atom,3]")
        atoms = positions.shape[1]
        if atomic_numbers.shape != (atoms,):
            raise ValueError("atomic numbers do not match frame positions")
        displacement = positions[:, None, :, :] - positions[:, :, None, :]
        # Self edges have exactly zero displacement.  Clamping the squared
        # norm before sqrt gives those masked entries a finite Hessian.
        distance = displacement.square().sum(dim=-1).clamp_min(self.epsilon**2).sqrt()
        eye = torch.eye(atoms, dtype=torch.bool, device=positions.device)[None]
        active = (~eye) & (distance < self.cutoff_bohr)
        unit = displacement / distance[..., None].clamp_min(self.epsilon)
        reduced = (distance / self.cutoff_bohr).clamp(0.0, 1.0)
        cutoff = 0.5 * (1.0 + torch.cos(math.pi * reduced))
        # Q ordinary scales plus one deliberately unused vector scale for the
        # transverse tie-breaker.  Larger exponents emphasize nearest
        # neighbours while the final scale sees the outer cutoff region.
        channel = torch.arange(
            self.moment_channels + 1,
            dtype=positions.dtype,
            device=positions.device,
        )
        beta = 4.0 * torch.pow(0.5, channel)
        neighbor_z = atomic_numbers.to(positions)[None, None, :, None]
        species = 1.0 + (0.015 + 0.005 * channel[None, None, None, :]) * neighbor_z
        vector_weight = (
            cutoff[..., None]
            * torch.exp(-reduced[..., None] * beta)
            * species
            * active[..., None].to(positions.dtype)
        )
        first = torch.einsum("banq,bani->baqi", vector_weight, unit)
        first = first / vector_weight.sum(dim=-2)[..., None].clamp_min(self.epsilon)
        identity = torch.eye(3, dtype=positions.dtype, device=positions.device)
        dyad = unit[..., :, None] * unit[..., None, :] - identity / 3.0
        tensor_beta = 3.0 * torch.pow(0.5, channel[: self.moment_channels])
        tensor_species = 1.0 + (
            0.0025
            * (1.0 + channel[: self.moment_channels])[None, None, None, :]
            * neighbor_z.square()
        )
        tensor_weight = (
            cutoff[..., None]
            * torch.exp(-reduced[..., None] * tensor_beta)
            * (0.5 + reduced[..., None])
            * tensor_species
            * active[..., None].to(positions.dtype)
        )
        second = torch.einsum("banq,banij->baqij", tensor_weight, dyad)
        second = second / tensor_weight.sum(dim=-2)[..., None, None].clamp_min(self.epsilon)
        seed_vectors = first[..., : self.moment_channels, :]
        tie_vector = first[..., self.moment_channels, :]
        if unbatched:
            return (
                seed_vectors.squeeze(0),
                second.squeeze(0),
                tie_vector.squeeze(0),
            )
        return seed_vectors, second, tie_vector

    def _seed_axis(
        self,
        seed_vector: torch.Tensor,
        vector_candidates: torch.Tensor,
        vector_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use the hierarchy, then its strongest equivariant candidate."""

        primary_norm = self._safe_vector_norm(seed_vector)
        candidate_norm = self._safe_vector_norm(vector_candidates)
        strongest_index = candidate_norm.detach().argmax(dim=-1)
        strongest = torch.gather(
            vector_candidates,
            -2,
            strongest_index[..., None, None].expand(*strongest_index.shape, 1, 3),
        ).squeeze(-2)
        primary_good = primary_norm > (self.degeneracy_threshold * vector_scale)
        selected = torch.where(primary_good[..., None], seed_vector, strongest)
        selected_norm = self._safe_vector_norm(selected)
        selected_good = selected_norm > (self.degeneracy_threshold * vector_scale)
        axis = selected / selected_norm.clamp_min(self.epsilon)[..., None]
        dummy = torch.zeros_like(axis)
        dummy[..., 2] = 1.0
        axis = torch.where(selected_good[..., None], axis, dummy)
        return axis, ~selected_good

    def _transverse_fallback(
        self,
        axis: torch.Tensor,
        candidates: torch.Tensor,
        candidate_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return an equivariant local tie-breaker or a diagnosed dummy."""

        projected = (
            candidates
            - (candidates * axis[..., None, :]).sum(dim=-1, keepdim=True) * axis[..., None, :]
        )
        norms = self._safe_vector_norm(projected)
        index = norms.detach().argmax(dim=-1)
        selected = torch.gather(
            projected,
            -2,
            index[..., None, None].expand(*index.shape, 1, 3),
        ).squeeze(-2)
        selected_norm = self._safe_vector_norm(selected)
        good = selected_norm > (self.degeneracy_threshold * candidate_scale)
        transverse = selected / selected_norm.clamp_min(self.epsilon)[..., None]

        # Exact symmetry admits no globally equivariant representative.  The
        # least-aligned Cartesian axis is finite and maximizes the projection;
        # it is used only on explicitly marked Level-3 rows.
        dummy_index = axis.abs().detach().argmin(dim=-1)
        dummy = F.one_hot(dummy_index, num_classes=3).to(axis)
        dummy = dummy - (dummy * axis).sum(dim=-1, keepdim=True) * axis
        dummy = dummy / torch.linalg.vector_norm(dummy, dim=-1, keepdim=True).clamp_min(
            self.epsilon
        )
        return torch.where(good[..., None], transverse, dummy), ~good

    def forward(
        self,
        scalar_features: torch.Tensor,
        vector_features: torch.Tensor,
        tensor_features: torch.Tensor,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if scalar_features.shape[-2:] != (self.scalar_channels, 1):
            raise ValueError("l=0 hub features have an invalid shape")
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features have an invalid shape")
        if tensor_features.shape[-2:] != (self.tensor_channels, 5):
            raise ValueError("l=2 hub features have an invalid shape")
        scalar = self.scalar_norm(scalar_features.squeeze(-1).to(self.scalar_norm.weight.dtype))
        vector_coefficient = self.vector_coefficients(scalar)
        tensor_coefficient = self.tensor_coefficients(scalar)
        vector_residual = torch.einsum(
            "...c,...cm->...m",
            vector_coefficient.to(vector_features),
            vector_features,
        ) / math.sqrt(self.vector_channels)
        tensor_channels = l2_spherical_to_cartesian_tensor(tensor_features)
        tensor_residual = torch.einsum(
            "...c,...cij->...ij",
            tensor_coefficient.to(tensor_channels),
            tensor_channels,
        ) / math.sqrt(self.tensor_channels)
        vector_candidates, tensor_candidates, tie_vector = self._geometric_moments(
            positions.to(torch.float64), atomic_numbers
        )
        hierarchy = torch.pow(
            positions.new_tensor(self.moment_hierarchy, dtype=torch.float64),
            torch.arange(
                self.moment_channels,
                dtype=torch.float64,
                device=positions.device,
            ),
        )
        seed_vector = torch.einsum("q,...qi->...i", hierarchy, vector_candidates)
        seed_tensor = torch.einsum("q,...qij->...ij", hierarchy, tensor_candidates)
        vector_scale = torch.sqrt(
            torch.einsum(
                "q,...q->...",
                hierarchy.square(),
                vector_candidates.square().sum(dim=-1),
            )
            + self.epsilon**2
        )
        seed_axis, seed_axis_dummy = self._seed_axis(seed_vector, vector_candidates, vector_scale)
        seed_rho1 = self._safe_vector_norm(seed_vector)
        # At local symmetry all candidate moments can vanish together. Their
        # relative scale then produces false confidence and a singular force.
        confidence_vector_scale = torch.sqrt(
            vector_scale.square() + self.absolute_strength_floor**2)
        normalized_rho1 = seed_rho1 / confidence_vector_scale
        threshold_square = self.strength_threshold**2
        confidence1 = normalized_rho1.square() / (normalized_rho1.square() + threshold_square)

        identity = torch.eye(3, dtype=seed_axis.dtype, device=seed_axis.device)
        seed_projector = identity - seed_axis[..., :, None] * seed_axis[..., None, :]
        seed_plane = seed_projector @ seed_tensor @ seed_projector
        seed_plane_trace = torch.diagonal(seed_plane, dim1=-2, dim2=-1).sum(dim=-1)
        seed_anisotropy = seed_plane - (0.5 * seed_plane_trace[..., None, None] * seed_projector)
        seed_rho2 = self._safe_frobenius_norm(seed_anisotropy) / math.sqrt(2.0)
        seed_tensor_scale = torch.sqrt(
            0.5 * seed_plane.square().sum(dim=(-2, -1)) + self.epsilon**2
        )
        confidence_tensor_scale = torch.sqrt(
            seed_tensor_scale.square() + self.absolute_strength_floor**2)
        normalized_rho2 = seed_rho2 / confidence_tensor_scale
        confidence2 = normalized_rho2.square() / (normalized_rho2.square() + threshold_square)
        # A transverse learned residual has no reference-free meaning when a
        # principal axis is absent.
        confidence2 = confidence1 * confidence2
        activation = self.activation.to(seed_vector)
        n_raw = self.seed_scale * seed_vector + activation * self.output_scale * confidence1[
            ..., None
        ] * vector_residual.to(seed_vector)
        tensor = self.seed_scale * seed_tensor + activation * self.output_scale * confidence2[
            ..., None, None
        ] * tensor_residual.to(seed_tensor)

        rho1 = self._safe_vector_norm(n_raw)
        raw_scale = (
            self.seed_scale * vector_scale
            + activation
            * self.output_scale
            * confidence1
            * self._safe_vector_norm(vector_residual.to(seed_vector))
        ).clamp_min(self.epsilon)
        raw_good = rho1 > self.degeneracy_threshold * raw_scale
        n = n_raw / rho1.clamp_min(self.epsilon)[..., None]
        n = torch.where(raw_good[..., None], n, seed_axis)
        axis_dummy = (~raw_good) & seed_axis_dummy
        projector = identity - n[..., :, None] * n[..., None, :]
        plane_tensor = projector @ tensor @ projector
        plane_trace = torch.diagonal(plane_tensor, dim1=-2, dim2=-1).sum(dim=-1)
        anisotropy = plane_tensor - 0.5 * plane_trace[..., None, None] * projector
        rho2 = self._safe_frobenius_norm(anisotropy) / math.sqrt(2.0)
        tensor_scale = torch.sqrt(0.5 * plane_tensor.square().sum(dim=(-2, -1)) + self.epsilon**2)
        transverse_good = rho2 > (self.degeneracy_threshold * tensor_scale)

        tie_candidates = torch.cat((tie_vector[..., None, :], vector_candidates), dim=-2)
        tie_scale = torch.sqrt(tie_candidates.square().sum(dim=(-2, -1)) + self.epsilon**2)
        transverse, tie_dummy = self._transverse_fallback(n, tie_candidates, tie_scale)

        # In the transverse plane A has eigenvalues +/-rho2, hence
        # 1/2(P+A/rho2) is exactly the projector onto its positive eigenline.
        # This is equivalent to the desired eigencross but, unlike the fused
        # linalg.eigh rule, composes under forward-over-reverse mixed AD.
        positive_projector = 0.5 * (
            projector + anisotropy / rho2.clamp_min(self.epsilon)[..., None, None]
        )
        # Fix the eigenline sign with a covariant local vector whenever one
        # exists.  Mixing laboratory Cartesian candidates into the same
        # argmax made the representative jump by an octahedral sign under a
        # rigid rotation.  That is harmless for a bare Lebedev set, but it is
        # not a valid gauge for a learned body-frame residual.
        projected_local = torch.einsum(
            "...ij,...qj->...qi", positive_projector, tie_candidates
        )
        projected_local_norm = self._safe_vector_norm(projected_local)
        local_index = projected_local_norm.detach().argmax(dim=-1)
        local_eigenvector = torch.gather(
            projected_local,
            -2,
            local_index[..., None, None].expand(*local_index.shape, 1, 3),
        ).squeeze(-2)
        local_eigen_norm = self._safe_vector_norm(local_eigenvector)
        local_eigen_good = local_eigen_norm > (self.degeneracy_threshold * tie_scale)
        local_eigenvector = local_eigenvector / local_eigen_norm.clamp_min(self.epsilon)[..., None]

        cartesian = identity.expand(*n.shape[:-1], 3, 3)
        projected_cartesian = torch.einsum(
            "...ij,...qj->...qi", positive_projector, cartesian
        )
        projected_cartesian_norm = self._safe_vector_norm(projected_cartesian)
        cartesian_index = projected_cartesian_norm.detach().argmax(dim=-1)
        cartesian_eigenvector = torch.gather(
            projected_cartesian,
            -2,
            cartesian_index[..., None, None].expand(*cartesian_index.shape, 1, 3),
        ).squeeze(-2)
        cartesian_eigenvector = cartesian_eigenvector / self._safe_vector_norm(
            cartesian_eigenvector
        ).clamp_min(self.epsilon)[..., None]
        eigenvector = torch.where(
            local_eigen_good[..., None], local_eigenvector, cartesian_eigenvector
        )
        active = raw_good & transverse_good
        transverse = torch.where(active[..., None], eigenvector, transverse)
        binormal = torch.linalg.cross(n, transverse, dim=-1)
        binormal = binormal / torch.linalg.vector_norm(binormal, dim=-1, keepdim=True).clamp_min(
            self.epsilon
        )
        transverse = torch.linalg.cross(binormal, n, dim=-1)
        frame = torch.stack((transverse, binormal, n), dim=-1)
        axis_tie = (~raw_good) & (~seed_axis_dummy)
        level2 = axis_tie | (raw_good & (~transverse_good) & (~tie_dummy))
        level3 = axis_dummy | ((~transverse_good) & tie_dummy)
        eigenline_dummy = active & (~local_eigen_good)
        orthogonality = torch.linalg.matrix_norm(frame.mT @ frame - identity, dim=(-2, -1))
        cosine = ((torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(
            -1.0, 1.0
        )
        return frame, {
            "frame_first_norm": rho1,
            "frame_second_norm": rho2,
            "frame_quality": confidence2,
            "frame_orthogonality_error": orthogonality,
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": torch.acos(cosine),
            "frame_activation": activation.expand_as(rho1),
            "frame_axis_strength": rho1,
            "frame_transverse_strength": rho2,
            "frame_axis_gate": confidence1,
            "frame_transverse_gate": confidence2,
            "frame_normalized_axis_strength": normalized_rho1,
            "frame_normalized_transverse_strength": normalized_rho2,
            "frame_principal_axis": n,
            "frame_transverse_tensor": anisotropy,
            "frame_seed_axis_strength": seed_rho1,
            "frame_seed_tensor_strength": seed_rho2,
            "frame_level2_tie_breaker": level2.to(rho1),
            "frame_level3_dummy": level3.to(rho1),
            "frame_eigenline_dummy": eigenline_dummy.to(rho1),
            "frame_degenerate": level3.to(rho1),
        }


class AtomwiseL1ResidualRotation(nn.Module):
    """Bounded residual Lie rotation read directly from hub ``l=1`` fields.

    Scalar hub features predict invariant mixing coefficients for the
    equivariant vector channels.  Their contraction is itself an equivariant
    axis-angle vector, so its norm supplies the natural confidence: when the
    ``l=1`` fields vanish by symmetry, the rotation vanishes without a
    separate geometry moment, eigendecomposition, or symmetry gate.

    The coefficient projection is initialized to exactly zero.  Thus the
    cold controller has both the parent angular values and the parent angular
    geometry derivative, while a fully active head receives useful parameter
    gradients on the first optimizer update.
    """

    def __init__(
        self,
        scalar_channels: int,
        vector_channels: int,
        *,
        maximum_angle_degrees: float,
        output_scale: float,
    ) -> None:
        super().__init__()
        if min(scalar_channels, vector_channels) < 1:
            raise ValueError("residual rotation requires scalar and vector channels")
        self.scalar_channels = int(scalar_channels)
        self.vector_channels = int(vector_channels)
        self.maximum_angle = math.radians(float(maximum_angle_degrees))
        self.output_scale = float(output_scale)
        self.scalar_norm = nn.LayerNorm(scalar_channels).float()
        self.coefficients = nn.Linear(scalar_channels, vector_channels).float()
        nn.init.zeros_(self.coefficients.weight)
        nn.init.zeros_(self.coefficients.bias)
        # The head is active immediately.  Optional training curricula may
        # still change this buffer for legacy ablations.
        self.register_buffer("activation", torch.ones((), dtype=torch.float32), persistent=True)

    def set_activation(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("rotation activation must lie in [0,1]")
        self.activation.fill_(float(value))

    def forward(
        self,
        scalar_features: torch.Tensor,
        vector_features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if scalar_features.shape[-2:] != (self.scalar_channels, 1):
            raise ValueError("l=0 hub features have an invalid shape")
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features have an invalid shape")
        scalar = self.scalar_norm(scalar_features.squeeze(-1).to(self.scalar_norm.weight.dtype))
        coefficient = self.output_scale * self.coefficients(scalar)
        raw = torch.einsum(
            "...c,...cm->...m",
            coefficient.to(vector_features),
            vector_features,
        ) / math.sqrt(self.vector_channels)
        raw = raw.to(torch.float64)
        raw_norm = torch.linalg.vector_norm(raw, dim=-1)
        bounded = _bounded_rotation_vector(raw, self.maximum_angle)
        activation = self.activation.to(bounded)
        rotation = activation * bounded
        rotation_norm = torch.linalg.vector_norm(rotation, dim=-1)
        frame = rotation_vector_to_matrix(rotation)
        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        orthogonality = torch.linalg.matrix_norm(frame.mT @ frame - identity, dim=(-2, -1))
        return frame, {
            "frame_first_norm": raw_norm,
            "frame_second_norm": raw_norm,
            "frame_quality": (rotation_norm / self.maximum_angle).clamp(0.0, 1.0),
            "frame_orthogonality_error": orthogonality,
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": rotation_norm,
            "frame_activation": activation.expand_as(raw_norm),
            "frame_raw_rotation_norm": raw_norm,
            "frame_rotation_vector": rotation,
        }


class AtomwiseReferenceFreeLieFrame(nn.Module):
    """A gauge-safe local seed followed by a directly accessible Lie residual.

    The deterministic ``l=1/l=2`` moment frame supplies a well-conditioned,
    fully atom-local orientation.  A zero-initialized equivariant ``l=1``
    vector then left-rotates that seed.  If the molecule is rigidly rotated by
    ``U``, the residual matrix transforms by conjugation and the seed by left
    multiplication, so the final frame obeys ``Q(UR) = U Q(R)`` (modulo the
    proper-octahedral representative of the Lebedev rule).

    This chart has the full three-dimensional local SO(3) tangent of the
    historical two-vector G--S head, but it never normalizes two learned
    vectors.  At initialization the residual rotation and its geometry jet
    are exactly zero; only the deterministic local seed contributes to the
    cold angular response.
    """

    def __init__(
        self,
        scalar_channels: int,
        vector_channels: int,
        tensor_channels: int,
        *,
        cutoff_bohr: float,
        strength_threshold: float,
        seed_scale: float,
        output_scale: float,
        maximum_angle_degrees: float,
        moment_channels: int = 3,
        moment_hierarchy: float = 1.0 / 8.0,
        degeneracy_threshold: float = 1.0e-6,
        epsilon: float = 1.0e-10,
    ) -> None:
        super().__init__()
        self.seed_frame = AtomwiseReferenceFreeFrame(
            scalar_channels,
            vector_channels,
            tensor_channels,
            cutoff_bohr=cutoff_bohr,
            strength_threshold=strength_threshold,
            seed_scale=seed_scale,
            output_scale=output_scale,
            moment_channels=moment_channels,
            moment_hierarchy=moment_hierarchy,
            degeneracy_threshold=degeneracy_threshold,
            epsilon=epsilon,
        )
        # The seed is deliberately geometric.  Its zero-initialized learned
        # projections would duplicate the Lie correction and make the early
        # angular optimizer unnecessarily ill-conditioned.
        self.seed_frame.set_activation(0.0)
        for parameter in self.seed_frame.parameters():
            parameter.requires_grad_(False)
        self.residual = AtomwiseL1ResidualRotation(
            scalar_channels,
            vector_channels,
            maximum_angle_degrees=maximum_angle_degrees,
            output_scale=output_scale,
        )

    def set_activation(self, value: float) -> None:
        self.residual.set_activation(value)

    def forward(
        self,
        scalar_features: torch.Tensor,
        vector_features: torch.Tensor,
        tensor_features: torch.Tensor,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        seed, diagnostics = self.seed_frame(
            # The seed's learned projections are frozen at zero and its
            # activation is identically zero.  Detaching these unused feature
            # arguments prevents a duplicate Equiformer higher-order tape
            # while preserving the complete geometry derivative of the local
            # moment seed through ``positions``.
            scalar_features.detach(),
            vector_features.detach(),
            tensor_features.detach(),
            positions,
            atomic_numbers,
        )
        residual, residual_diagnostics = self.residual(
            scalar_features,
            vector_features,
        )
        frame = residual @ seed
        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        cosine = ((torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) / 2.0).clamp(
            -1.0, 1.0
        )
        diagnostics = dict(diagnostics)
        diagnostics.update(
            {
                "frame_orthogonality_error": torch.linalg.matrix_norm(
                    frame.mT @ frame - identity,
                    dim=(-2, -1),
                ),
                "frame_determinant": torch.linalg.det(frame),
                "frame_rotation_angle": torch.acos(cosine),
                "frame_activation": residual_diagnostics["frame_activation"],
                "frame_residual_rotation_angle": residual_diagnostics[
                    "frame_rotation_angle"
                ],
                "frame_residual_raw_norm": residual_diagnostics[
                    "frame_raw_rotation_norm"
                ],
                "frame_residual_rotation_vector": residual_diagnostics[
                    "frame_rotation_vector"
                ],
            }
        )
        return frame, diagnostics


class AtomwiseSymmetryGatedResidualRotation(nn.Module):
    """Bounded zero-first-jet Lie rotation with a symmetry confidence gate."""

    def __init__(
        self,
        scalar_channels: int,
        vector_channels: int,
        *,
        cutoff_bohr: float,
        maximum_angle_degrees: float,
        symmetry_threshold: float,
        output_scale: float,
    ) -> None:
        super().__init__()
        if min(scalar_channels, vector_channels) < 1:
            raise ValueError("residual rotation requires scalar and vector channels")
        self.scalar_channels = int(scalar_channels)
        self.vector_channels = int(vector_channels)
        self.cutoff_bohr = float(cutoff_bohr)
        self.maximum_angle = math.radians(float(maximum_angle_degrees))
        self.symmetry_threshold = float(symmetry_threshold)
        self.output_scale = float(output_scale)
        hidden = max(32, scalar_channels)
        self.scalar_norm = nn.LayerNorm(scalar_channels).float()
        self.coefficients = nn.Sequential(
            nn.Linear(scalar_channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, vector_channels),
        ).float()
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)
        # A training curriculum changes this buffer from zero to one.  It is
        # part of the checkpoint so a resumed run preserves the exact angular
        # function rather than silently re-freezing the frame.
        self.register_buffer("activation", torch.zeros((), dtype=torch.float32), persistent=True)

    def set_activation(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("rotation activation must lie in [0,1]")
        self.activation.fill_(float(value))

    def _symmetry_confidence(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        unbatched = positions.ndim == 2
        if unbatched:
            positions = positions.unsqueeze(0)
        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [atom,3] or [batch,atom,3]")
        atoms = positions.shape[1]
        displacement = positions[:, None, :, :] - positions[:, :, None, :]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        eye = torch.eye(atoms, dtype=torch.bool, device=positions.device)[None]
        active = (~eye) & (distance < self.cutoff_bohr)
        unit = displacement / distance[..., None].clamp_min(1.0e-12)
        reduced = (distance / self.cutoff_bohr).clamp(0.0, 1.0)
        weight = 0.5 * (1.0 + torch.cos(math.pi * reduced))
        weight = weight * active.to(weight.dtype)
        moment = torch.einsum("ban,bani,banj->baij", weight, unit, unit)
        moment = moment / weight.sum(dim=-1)[..., None, None].clamp_min(1.0e-12)
        trace = torch.diagonal(moment, dim1=-2, dim2=-1).sum(dim=-1)
        trace_square = (moment * moment.mT).sum(dim=(-2, -1))
        second = 0.5 * (trace.square() - trace_square)
        determinant = torch.linalg.det(moment)
        discriminant = (
            trace.square() * second.square()
            - 4.0 * second.pow(3)
            - 4.0 * trace.pow(3) * determinant
            - 27.0 * determinant.square()
            + 18.0 * trace * second * determinant
        ).clamp_min(0.0)
        threshold = self.symmetry_threshold**6
        confidence = discriminant / (discriminant + threshold)
        if unbatched:
            return confidence.squeeze(0), discriminant.squeeze(0)
        return confidence, discriminant

    def forward(
        self,
        scalar_features: torch.Tensor,
        vector_features: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if scalar_features.shape[-2:] != (self.scalar_channels, 1):
            raise ValueError("l=0 hub features have an invalid shape")
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features have an invalid shape")
        scalar = self.scalar_norm(scalar_features.squeeze(-1).to(self.scalar_norm.weight.dtype))
        vector_scale = (
            vector_features.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1.0e-6)
        )
        normalized_vectors = vector_features / vector_scale
        coefficient = self.output_scale * self.coefficients(scalar)
        raw = torch.einsum(
            "...c,...cm->...m", coefficient.to(normalized_vectors), normalized_vectors
        ).to(torch.float64)
        raw_norm = raw.square().sum(dim=-1).sqrt()
        bounded = _bounded_rotation_vector(raw, self.maximum_angle)
        confidence, discriminant = self._symmetry_confidence(positions.to(torch.float64))
        activation = self.activation.to(bounded)
        rotation = activation * confidence[..., None] * bounded
        frame = rotation_vector_to_matrix(rotation)
        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        orthogonality = torch.linalg.matrix_norm(frame.mT @ frame - identity, dim=(-2, -1))
        return frame, {
            "frame_first_norm": raw_norm,
            "frame_second_norm": raw_norm,
            "frame_quality": confidence,
            "frame_orthogonality_error": orthogonality,
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": torch.linalg.vector_norm(rotation, dim=-1),
            "frame_activation": activation.expand_as(raw_norm),
            "frame_symmetry_discriminant": discriminant,
            "frame_raw_rotation_norm": raw_norm,
            "frame_rotation_vector": rotation,
        }


class AtomwiseTwoVectorFrame(nn.Module):
    """Two equivariant vectors behind an identity-Jacobian activation gate.

    A zero radial readout is not sufficient to recover the deterministic
    parent grid when the angular frame is already geometry dependent.  The
    former initialization selected two nonzero backbone channels directly;
    consequently the grid values were radially identical but their angular
    coordinates and nuclear Jacobian were not.  ``activation`` now blends
    from the fixed Cartesian frame to that learned frame.  At its fresh value
    of zero, both the angular displacement and its geometry derivative vanish
    exactly.  The scalar activation itself remains trainable, so force/Fock
    supervision can release the learned rotation continuously.

    Legacy checkpoints predate this scalar and therefore represent the fully
    active learned frame.  The state-dict migration below inserts one for
    those checkpoints, preserving their released function.
    """

    def __init__(
        self,
        vector_channels: int,
        *,
        epsilon: float,
        activation_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if vector_channels < 2:
            raise ValueError("two-vector frames require at least two l=1 channels")
        if activation_scale <= 0.0:
            raise ValueError("two-vector activation scale must be positive")
        self.vector_channels = int(vector_channels)
        self.epsilon = float(epsilon)
        self.activation_scale = float(activation_scale)
        # The established hub already contains multiple l=1 channels.  Use
        # two distinct channels as the nonzero base and learn only residual
        # channel combinations from zero.
        self.first_residual = nn.Parameter(torch.zeros(vector_channels, dtype=torch.float32))
        self.second_residual = nn.Parameter(torch.zeros(vector_channels, dtype=torch.float32))
        self.activation = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        activation_key = f"{prefix}activation"
        if activation_key not in state_dict:
            state_dict[activation_key] = torch.ones_like(self.activation)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(
        self, vector_features: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features must have shape [...,channels,3]")
        scale = vector_features.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1.0e-6)
        normalized = vector_features / scale
        learned_first = normalized[..., 0, :] + torch.einsum(
            "...cm,c->...m",
            normalized,
            self.first_residual.to(normalized),
        )
        learned_second = normalized[..., 1, :] + torch.einsum(
            "...cm,c->...m",
            normalized,
            self.second_residual.to(normalized),
        )
        identity_first = torch.zeros_like(learned_first)
        identity_second = torch.zeros_like(learned_second)
        identity_first[..., 0] = 1.0
        identity_second[..., 1] = 1.0
        activation = self.activation_scale * self.activation.to(normalized)
        first = identity_first + activation * (learned_first - identity_first)
        second = identity_second + activation * (learned_second - identity_second)
        # Neural features end at this boundary.  Frame construction and all
        # subsequent grid geometry use the physical FP64 representation.
        frame, diagnostics = two_vector_rotation_frame(
            first.to(torch.float64),
            second.to(torch.float64),
            epsilon=self.epsilon,
        )
        diagnostics["frame_activation"] = activation.to(frame).expand(frame.shape[:-2])
        return frame, diagnostics


class AtomwiseEquivariantTwoVectorFrame(nn.Module):
    """Immediately active atom-local G--S frame from Equiformer irreps.

    Unlike :class:`AtomwiseTwoVectorFrame`, this production candidate never
    interpolates from fixed Cartesian axes.  Two invariant channel-mixing
    rows contract the normalized atomwise ``l=1`` block, so both predicted
    vectors -- and therefore the complete Gram--Schmidt frame -- transform
    equivariantly under every proper rigid rotation.  A zero-initialized
    scalar-conditioned correction makes the channel mixture environment
    dependent without changing the reproducible cold frame.

    A reference-free equivariant frame cannot be both identically oriented
    and zero-jet at cold start.  The deterministic DCT rows below instead use
    all vector channels and are immediately active.  The angular-first
    training curriculum is responsible for conditioning this unavoidable
    initial geometry response before radial deformation is released.
    """

    def __init__(
        self,
        scalar_channels: int,
        vector_channels: int,
        *,
        epsilon: float,
    ) -> None:
        super().__init__()
        if min(scalar_channels, vector_channels) < 1:
            raise ValueError("equivariant two-vector frame channels must be positive")
        if vector_channels < 2:
            raise ValueError("equivariant two-vector frames need at least two l=1 channels")
        if epsilon <= 0.0:
            raise ValueError("equivariant two-vector frame epsilon must be positive")
        self.scalar_channels = int(scalar_channels)
        self.vector_channels = int(vector_channels)
        self.epsilon = float(epsilon)

        # The first two orthonormal DCT-II rows are deterministic, spread
        # across every channel, and avoid making the cold frame depend on two
        # arbitrarily selected feature channels.
        channel = torch.arange(vector_channels, dtype=torch.float32) + 0.5
        first = torch.full((vector_channels,), 1.0 / math.sqrt(vector_channels))
        second = math.sqrt(2.0 / vector_channels) * torch.cos(
            math.pi * channel / vector_channels
        )
        self.global_coefficients = nn.Parameter(torch.stack((first, second)))
        self.scalar_norm = nn.LayerNorm(scalar_channels)
        self.conditioned_coefficients = nn.Linear(
            scalar_channels,
            2 * vector_channels,
        )
        nn.init.zeros_(self.conditioned_coefficients.weight)
        nn.init.zeros_(self.conditioned_coefficients.bias)

    def forward(
        self,
        scalar_features: torch.Tensor,
        vector_features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if scalar_features.shape[-2:] != (self.scalar_channels, 1):
            raise ValueError("l=0 hub features have an invalid shape")
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features have an invalid shape")
        if scalar_features.shape[:-2] != vector_features.shape[:-2]:
            raise ValueError("scalar and vector hub features have incompatible batches")

        # This is the RMS over all 3*C components from the specification.  It
        # is invariant, hence division preserves the l=1 transformation law.
        vector_scale = vector_features.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        normalized = vector_features / vector_scale.clamp_min(self.epsilon)
        scalar = self.scalar_norm(
            scalar_features.squeeze(-1).to(self.scalar_norm.weight.dtype)
        )
        correction = self.conditioned_coefficients(scalar).reshape(
            *scalar.shape[:-1], 2, self.vector_channels
        )
        coefficients = self.global_coefficients.to(correction) + correction
        vectors = torch.einsum(
            "...kc,...cm->...km",
            coefficients.to(normalized),
            normalized,
        ) / math.sqrt(self.vector_channels)

        first = vectors[..., 0, :].to(torch.float64)
        second = vectors[..., 1, :].to(torch.float64)
        frame, diagnostics = two_vector_rotation_frame(
            first,
            second,
            epsilon=self.epsilon,
        )
        e1 = first / torch.linalg.vector_norm(first, dim=-1, keepdim=True).clamp_min(
            self.epsilon
        )
        transverse = second - (e1 * second).sum(dim=-1, keepdim=True) * e1
        diagnostics["frame_raw_second_norm"] = diagnostics["frame_second_norm"]
        diagnostics["frame_second_norm"] = torch.linalg.vector_norm(transverse, dim=-1)
        diagnostics["frame_activation"] = torch.ones_like(
            diagnostics["frame_first_norm"]
        )
        diagnostics["frame_vector_rms"] = vector_scale.squeeze(-1).squeeze(-1).to(frame)
        diagnostics["frame_coefficient_rms"] = coefficients.square().mean(
            dim=(-2, -1)
        ).sqrt().to(frame)
        return frame, diagnostics


class AtomwiseFeatureL1L2Frame(nn.Module):
    """Reference-free frame read directly from atomwise Equiformer irreps.

    The Equiformer atom state has already aggregated its local environment.
    This head therefore performs no second geometric-neighbour reduction.  A
    vector readout supplies the principal axis, a symmetric-traceless tensor
    readout supplies the transverse eigenline, and a second vector readout
    fixes that eigenline's covariant sign.  All channel mixtures are invariant
    scalars, so the resulting frame is equivariant (up to the proper
    octahedral permutations of Lebedev-50).

    Deterministic DCT channel rows make the frame nondegenerate and active at
    cold start.  Zero-initialized scalar-conditioned corrections subsequently
    let each atom choose environment-dependent mixtures without changing the
    initial readout.
    """

    def __init__(
        self,
        scalar_channels: int,
        vector_channels: int,
        tensor_channels: int,
        *,
        degeneracy_threshold: float = 1.0e-6,
        epsilon: float = 1.0e-10,
        eigenline_gauge: str = "signed-vector",
        absolute_strength_floor: float = 0.0,
    ) -> None:
        super().__init__()
        if min(scalar_channels, vector_channels, tensor_channels) < 1:
            raise ValueError("atom-feature l=1/l=2 frame channels must be positive")
        if vector_channels < 2:
            raise ValueError("atom-feature l=1/l=2 frames need two vector channels")
        if not 0.0 < degeneracy_threshold < 1.0:
            raise ValueError("frame degeneracy threshold must lie in (0,1)")
        if eigenline_gauge not in {"signed-vector", "projector-column"}:
            raise ValueError("invalid frame eigenline gauge")
        self.eigenline_gauge = eigenline_gauge
        if absolute_strength_floor < 0:
            raise ValueError("frame absolute strength floor must be nonnegative")
        self.absolute_strength_floor = float(absolute_strength_floor)
        if epsilon <= 0.0:
            raise ValueError("frame epsilon must be positive")
        self.scalar_channels = int(scalar_channels)
        self.vector_channels = int(vector_channels)
        self.tensor_channels = int(tensor_channels)
        self.degeneracy_threshold = float(degeneracy_threshold)
        self.epsilon = float(epsilon)

        vector_index = torch.arange(vector_channels, dtype=torch.float32) + 0.5
        vector_first = torch.full(
            (vector_channels,), 1.0 / math.sqrt(vector_channels)
        )
        vector_second = math.sqrt(2.0 / vector_channels) * torch.cos(
            math.pi * vector_index / vector_channels
        )
        tensor_index = torch.arange(tensor_channels, dtype=torch.float32) + 0.5
        tensor_first = math.sqrt(2.0 / tensor_channels) * torch.cos(
            math.pi * tensor_index / (2.0 * tensor_channels)
        )
        tensor_first = tensor_first / torch.linalg.vector_norm(tensor_first)
        self.vector_coefficients = nn.Parameter(
            torch.stack((vector_first, vector_second))
        )
        self.tensor_coefficients = nn.Parameter(tensor_first)
        self.scalar_norm = nn.LayerNorm(scalar_channels)
        self.conditioned_coefficients = nn.Linear(
            scalar_channels,
            2 * vector_channels + tensor_channels,
        )
        nn.init.zeros_(self.conditioned_coefficients.weight)
        nn.init.zeros_(self.conditioned_coefficients.bias)

    def _safe_norm(self, value: torch.Tensor, dim) -> torch.Tensor:
        square = value.square().sum(dim=dim)
        safe = square.clamp_min(self.epsilon**2).sqrt()
        return torch.where(square > self.epsilon**2, safe, torch.zeros_like(safe))

    def forward(
        self,
        scalar_features: torch.Tensor,
        vector_features: torch.Tensor,
        tensor_features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if scalar_features.shape[-2:] != (self.scalar_channels, 1):
            raise ValueError("l=0 hub features have an invalid shape")
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features have an invalid shape")
        if tensor_features.shape[-2:] != (self.tensor_channels, 5):
            raise ValueError("l=2 hub features have an invalid shape")
        if not (
            scalar_features.shape[:-2]
            == vector_features.shape[:-2]
            == tensor_features.shape[:-2]
        ):
            raise ValueError("atom-feature frame batches are incompatible")

        scalar = self.scalar_norm(
            scalar_features.squeeze(-1).to(self.scalar_norm.weight.dtype)
        )
        correction = self.conditioned_coefficients(scalar)
        vector_correction, tensor_correction = torch.split(
            correction,
            (2 * self.vector_channels, self.tensor_channels),
            dim=-1,
        )
        vector_coefficients = self.vector_coefficients.to(correction) + vector_correction.reshape(
            *scalar.shape[:-1], 2, self.vector_channels
        )
        tensor_coefficients = self.tensor_coefficients.to(correction) + tensor_correction

        vector_scale = vector_features.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        normalized_vectors = vector_features / vector_scale.clamp_min(self.epsilon)
        vectors = torch.einsum(
            "...kc,...cm->...km",
            vector_coefficients.to(normalized_vectors),
            normalized_vectors,
        ) / math.sqrt(self.vector_channels)

        tensor_channels = l2_spherical_to_cartesian_tensor(tensor_features)
        tensor_scale = tensor_channels.square().mean(dim=(-3, -2, -1), keepdim=True).sqrt()
        normalized_tensors = tensor_channels / tensor_scale.clamp_min(self.epsilon)
        tensor = torch.einsum(
            "...c,...cij->...ij",
            tensor_coefficients.to(normalized_tensors),
            normalized_tensors,
        ) / math.sqrt(self.tensor_channels)

        # Keep the cancellation-sensitive frame algebra in FP64 while the
        # Equiformer representation and channel readout remain in FP32.
        principal = vectors[..., 0, :].to(torch.float64)
        tie = vectors[..., 1, :].to(torch.float64)
        tensor = tensor.to(torch.float64)
        principal_norm = self._safe_norm(principal, -1)
        principal_good = principal_norm > self.degeneracy_threshold
        # A normalized vector can have unit length even when its entire
        # source irrep is FP32 roundoff at a symmetric site. Check the raw
        # feature magnitude too, before accepting the orientation/force jet.
        raw_vector_strength = vector_scale.squeeze(-1).squeeze(-1).to(principal_norm)
        raw_tensor_strength = tensor_scale.squeeze(-1).squeeze(-1).squeeze(-1).to(principal_norm)
        principal_good = principal_good & (raw_vector_strength > self.absolute_strength_floor)
        axis = principal / principal_norm.clamp_min(self.epsilon)[..., None]

        identity = torch.eye(3, dtype=axis.dtype, device=axis.device)
        dummy_axis = torch.zeros_like(axis)
        dummy_axis[..., 2] = 1.0
        axis = torch.where(principal_good[..., None], axis, dummy_axis)
        projector = identity - axis[..., :, None] * axis[..., None, :]
        plane = projector @ tensor @ projector
        plane_trace = torch.diagonal(plane, dim1=-2, dim2=-1).sum(dim=-1)
        anisotropy = plane - 0.5 * plane_trace[..., None, None] * projector
        transverse_strength = self._safe_norm(anisotropy, (-2, -1)) / math.sqrt(2.0)
        plane_scale = self._safe_norm(plane, (-2, -1)) / math.sqrt(2.0)
        tensor_good = transverse_strength > (
            self.degeneracy_threshold * plane_scale.clamp_min(self.epsilon)
        )
        tensor_good = tensor_good & (raw_tensor_strength > self.absolute_strength_floor)
        normalized_anisotropy = (
            anisotropy
            / transverse_strength.clamp_min(self.epsilon)[..., None, None]
        )
        positive_projector = 0.5 * (projector + normalized_anisotropy)
        negative_projector = 0.5 * (projector - normalized_anisotropy)
        positive_eigenvector = torch.einsum(
            "...ij,...j->...i", positive_projector, tie
        )
        negative_eigenvector = torch.einsum(
            "...ij,...j->...i", negative_projector, tie
        )
        positive_eigen_norm = self._safe_norm(positive_eigenvector, -1)
        negative_eigen_norm = self._safe_norm(negative_eigenvector, -1)
        # The two transverse eigenlines differ by a quarter turn about the
        # principal axis.  Lebedev-50 is closed under that proper octahedral
        # action, so choosing the better-conditioned representative only
        # permutes the physical angular rule.  This is a quotient gauge
        # choice, not a switch to a different quadrature operator.
        use_positive_eigenline = positive_eigen_norm >= negative_eigen_norm
        eigenvector = torch.where(
            use_positive_eigenline[..., None],
            positive_eigenvector,
            negative_eigenvector,
        )
        eigen_norm = torch.maximum(positive_eigen_norm, negative_eigen_norm)
        if self.eigenline_gauge == "projector-column":
            # An l=2 eigenspace is an unoriented line. A second vector is
            # unnecessary when the angular rule is invariant to its sign.
            # Choose the strongest column of the rank-one positive projector:
            # its norm is >=1/sqrt(3), even if every l=1 channel is parallel.
            # Under SO(3) this representative changes only by a sign. The
            # resulting 180-degree frame turn permutes the complete angular
            # rule. The discrete choice carries no derivative; the selected
            # projector column and all physical coordinates remain live.
            column = positive_projector.square().sum(dim=-2).argmax(dim=-1)
            eigenvector = positive_projector.gather(
                -1, column[..., None, None].expand(*column.shape, 3, 1)
            ).squeeze(-1)
            eigen_norm = self._safe_norm(eigenvector, -1)
            use_positive_eigenline = torch.ones_like(use_positive_eigenline)
        eigen_good = eigen_norm > self.degeneracy_threshold
        eigenvector = eigenvector / eigen_norm.clamp_min(self.epsilon)[..., None]

        resolved = principal_good & tensor_good & eigen_good
        if not bool(resolved.detach().all().item()):
            unresolved_principal = int((~principal_good).detach().sum().item())
            unresolved_tensor = int((~tensor_good).detach().sum().item())
            unresolved_eigenline = int((~eigen_good).detach().sum().item())
            tensor_ratio = (
                transverse_strength / plane_scale.clamp_min(self.epsilon)
            )
            tie_transverse_norm = self._safe_norm(
                torch.einsum("...ij,...j->...i", projector, tie), -1
            )
            raise RuntimeError(
                "atom-feature l=1/l=2 frame is unresolved and physical-frame "
                "fallback is disabled: "
                f"principal={unresolved_principal}, "
                f"tensor={unresolved_tensor}, "
                f"eigenline={unresolved_eigenline}; "
                f"threshold={self.degeneracy_threshold:.3e}; "
                "minima=("
                f"raw_vector={float(raw_vector_strength.detach().min()):.3e}, "
                f"raw_tensor={float(raw_tensor_strength.detach().min()):.3e}, "
                f"principal={float(principal_norm.detach().min()):.3e}, "
                f"tensor_ratio={float(tensor_ratio.detach().min()):.3e}, "
                f"tie_transverse={float(tie_transverse_norm.detach().min()):.3e}, "
                f"eta_positive={float(positive_eigen_norm.detach().min()):.3e}, "
                f"eta_negative={float(negative_eigen_norm.detach().min()):.3e}, "
                f"eta_selected={float(eigen_norm.detach().min()):.3e})"
            )

        # The selected l=2 eigenline is always resolved.  Earlier l=1 and
        # Cartesian fallbacks are intentionally fail-closed so that a new
        # molecular regime cannot silently change the angular operator.
        transverse = eigenvector
        binormal = torch.linalg.cross(axis, transverse, dim=-1)
        binormal = binormal / self._safe_norm(binormal, -1).clamp_min(self.epsilon)[..., None]
        transverse = torch.linalg.cross(binormal, axis, dim=-1)
        frame = torch.stack((transverse, binormal, axis), dim=-1)
        orthogonality = torch.linalg.matrix_norm(
            frame.mT @ frame - identity, dim=(-2, -1)
        )
        cosine = ((torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(
            -1.0, 1.0
        )
        inactive = torch.zeros_like(principal_good, dtype=frame.dtype)
        return frame, {
            "frame_first_norm": principal_norm,
            "frame_second_norm": transverse_strength,
            "frame_quality": (
                transverse_strength
                / plane_scale.clamp_min(self.epsilon)
            ).clamp(0.0, 1.0),
            "frame_orthogonality_error": orthogonality,
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": torch.acos(cosine),
            "frame_activation": torch.ones_like(principal_norm),
            "frame_axis_strength": principal_norm,
            "frame_transverse_strength": transverse_strength,
            "frame_eigenline_strength": eigen_norm,
            "frame_positive_eigenline_strength": positive_eigen_norm,
            "frame_negative_eigenline_strength": negative_eigen_norm,
            "frame_positive_eigenline_fraction": use_positive_eigenline.to(frame).mean(),
            "frame_vector_rms": vector_scale.squeeze(-1).squeeze(-1).to(frame),
            "frame_tensor_rms": tensor_scale.squeeze(-1).squeeze(-1).squeeze(-1).to(frame),
            "frame_level2_tie_breaker": inactive,
            "frame_level3_dummy": inactive,
            "frame_eigenline_dummy": inactive,
            "frame_degenerate": inactive,
        }


class AtomwiseGlobalSG1TwoVectorFrame(nn.Module):
    """Historical G--S residual evaluated in a salt-free global SG-1 body.

    The instantaneous positive-charge second moment supplies one common
    molecular frame.  Equivariant ``l=1`` features are transformed into that
    body system and passed through the established two-vector controller.
    Its scalar activation is initialized to zero, so the cold residual frame
    is exactly identity and has zero geometry jet even though its full-strength
    historical two-vector target is already available.  The physical frame is
    ``Q_SG1 @ Q_body``.  There is no laboratory salt or external ramp.
    """

    def __init__(
        self,
        vector_channels: int,
        *,
        output_scale: float = 1.0,
        epsilon: float = 1.0e-10,
    ) -> None:
        super().__init__()
        if min(output_scale, epsilon) <= 0.0:
            raise ValueError("SG-1 two-vector frame scales must be positive")
        self.vector_channels = int(vector_channels)
        self.epsilon = float(epsilon)
        self.sg1_frame = AtomwiseGlobalSG1Frame(epsilon=epsilon)
        self.body_frame = AtomwiseTwoVectorFrame(
            vector_channels,
            epsilon=epsilon,
            activation_scale=output_scale,
        )

    def forward(
        self,
        vector_features: torch.Tensor,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features must have shape [...,channels,3]")
        seed_frame, seed_diagnostics = self.sg1_frame(
            vector_features,
            positions,
            atomic_numbers,
            cell=cell,
        )
        # Q stores body axes as laboratory-frame columns, hence Q^T h.
        body_features = torch.einsum(
            "...ij,...ci->...cj",
            seed_frame.to(vector_features),
            vector_features,
        )
        body_frame, body_diagnostics = self.body_frame(body_features)
        frame = seed_frame @ body_frame.to(seed_frame)
        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        orthogonality = torch.linalg.matrix_norm(
            frame.mT @ frame - identity,
            dim=(-2, -1),
        )
        cosine = (
            (torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
        ).clamp(-1.0, 1.0)
        return frame, {
            "frame_first_norm": body_diagnostics["frame_first_norm"],
            "frame_second_norm": body_diagnostics["frame_second_norm"],
            "frame_quality": body_diagnostics["frame_quality"],
            "frame_orthogonality_error": orthogonality,
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": torch.acos(cosine),
            "frame_activation": body_diagnostics["frame_activation"],
            "frame_sg1_eigengap": seed_diagnostics["frame_sg1_eigengap"],
            "frame_sg1_tensor_norm": seed_diagnostics["frame_sg1_tensor_norm"],
            "frame_body_first_norm": body_diagnostics["frame_first_norm"],
            "frame_body_second_norm": body_diagnostics["frame_second_norm"],
            "frame_body_quality": body_diagnostics["frame_quality"],
            "frame_residual_rotation_angle": body_diagnostics["frame_rotation_angle"],
        }


class AtomwiseLegacyTwoVectorFrame(nn.Module):
    """Historical immediately active two-vector Gram--Schmidt frame.

    This explicit reproducibility control selects the first two normalized
    l=1 backbone channels at initialization, exactly as the ethanol run that
    reached 14.26 meV/Angstrom did.  Its cold frame and geometry derivative
    are intentionally geometry dependent; production alternatives can be
    compared against it without silently changing the radial decoder.
    """

    def __init__(self, vector_channels: int, *, epsilon: float) -> None:
        super().__init__()
        if vector_channels < 2:
            raise ValueError("legacy two-vector frames require at least two l=1 channels")
        self.vector_channels = int(vector_channels)
        self.epsilon = float(epsilon)
        self.first_residual = nn.Parameter(torch.zeros(vector_channels, dtype=torch.float32))
        self.second_residual = nn.Parameter(torch.zeros(vector_channels, dtype=torch.float32))

    def forward(
        self, vector_features: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features must have shape [...,channels,3]")
        scale = vector_features.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(
            1.0e-6
        )
        normalized = vector_features / scale
        first = normalized[..., 0, :] + torch.einsum(
            "...cm,c->...m",
            normalized,
            self.first_residual.to(normalized),
        )
        second = normalized[..., 1, :] + torch.einsum(
            "...cm,c->...m",
            normalized,
            self.second_residual.to(normalized),
        )
        frame, diagnostics = two_vector_rotation_frame(
            first.to(torch.float64),
            second.to(torch.float64),
            epsilon=self.epsilon,
        )
        diagnostics["frame_activation"] = torch.ones_like(
            diagnostics["frame_first_norm"]
        )
        return frame, diagnostics


class AtomwiseCanonicalTwoVectorFrame(nn.Module):
    """Body-coordinate G--S readout with unrestricted Cartesian mixing.

    This head is intended only after a molecule has been placed in a
    deterministic canonical body frame.  Unlike an equivariant l=1 channel
    projection, its channel-by-Cartesian matrices do not commute with an
    arbitrary rotation of that body coordinate system.  SG-1 therefore
    supplies persistent labelled spoke semantics instead of cancelling when
    the resulting grid is mapped back to the laboratory frame.

    The initial matrices select the first two l=1 channels through identity
    maps, exactly reproducing the historical G--S frame at step zero.  The
    larger body-aware tangent space is available from the first update.
    """

    def __init__(self, vector_channels: int, *, epsilon: float) -> None:
        super().__init__()
        if vector_channels < 2:
            raise ValueError("canonical two-vector frames require at least two l=1 channels")
        self.vector_channels = int(vector_channels)
        self.epsilon = float(epsilon)
        first = torch.zeros(vector_channels, 3, 3, dtype=torch.float32)
        second = torch.zeros_like(first)
        first[0] = torch.eye(3, dtype=first.dtype)
        second[1] = torch.eye(3, dtype=second.dtype)
        self.first_projection = nn.Parameter(first)
        self.second_projection = nn.Parameter(second)

    def forward(
        self, vector_features: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features must have shape [...,channels,3]")
        scale = vector_features.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(
            1.0e-6
        )
        normalized = vector_features / scale
        first = torch.einsum(
            "...cm,cmn->...n",
            normalized,
            self.first_projection.to(normalized),
        )
        second = torch.einsum(
            "...cm,cmn->...n",
            normalized,
            self.second_projection.to(normalized),
        )
        frame, diagnostics = two_vector_rotation_frame(
            first.to(torch.float64),
            second.to(torch.float64),
            epsilon=self.epsilon,
        )
        diagnostics["frame_activation"] = torch.ones_like(
            diagnostics["frame_first_norm"]
        )
        return frame, diagnostics


class AtomwiseCanonicalSeededTwoVectorFrame(nn.Module):
    """Zero-first-jet G--S residual in a labelled molecular body frame.

    Scalar atom features predict Cartesian vector components because the
    surrounding molecular canonicalizer supplies their coordinate semantics.
    The two final projections are exactly zero initialized around ``e_x`` and
    ``e_y``.  Thus the residual frame is identity with zero learned geometry
    jet at cold start, while both projections learn on the first update.
    """

    def __init__(
        self,
        scalar_channels: int,
        *,
        output_scale: float,
        epsilon: float,
    ) -> None:
        super().__init__()
        if min(scalar_channels, output_scale, epsilon) <= 0:
            raise ValueError("canonical seeded G--S dimensions must be positive")
        self.scalar_channels = int(scalar_channels)
        self.output_scale = float(output_scale)
        self.epsilon = float(epsilon)
        self.scalar_norm = nn.LayerNorm(self.scalar_channels).float()
        self.first_projection = nn.Linear(self.scalar_channels, 3).float()
        self.second_projection = nn.Linear(self.scalar_channels, 3).float()
        nn.init.zeros_(self.first_projection.weight)
        nn.init.zeros_(self.first_projection.bias)
        nn.init.zeros_(self.second_projection.weight)
        nn.init.zeros_(self.second_projection.bias)
        self.register_buffer(
            "body_first",
            torch.tensor((1.0, 0.0, 0.0), dtype=torch.float64),
        )
        self.register_buffer(
            "body_second",
            torch.tensor((0.0, 1.0, 0.0), dtype=torch.float64),
        )

    def forward(
        self, scalar_features: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if scalar_features.shape[-2:] != (self.scalar_channels, 1):
            raise ValueError("l=0 hub features must have shape [...,channels,1]")
        scalar = self.scalar_norm(
            scalar_features.squeeze(-1).to(self.scalar_norm.weight.dtype)
        )
        first = self.body_first.to(scalar) + self.output_scale * self.first_projection(scalar)
        second = self.body_second.to(scalar) + self.output_scale * self.second_projection(scalar)
        frame, diagnostics = two_vector_rotation_frame(
            first.to(torch.float64),
            second.to(torch.float64),
            epsilon=self.epsilon,
        )
        diagnostics["frame_activation"] = torch.ones_like(
            diagnostics["frame_first_norm"]
        )
        return frame, diagnostics


class AtomwiseCanonicalQuaternionFrame(nn.Module):
    """Zero-jet learned unit quaternion in a labelled molecular body frame."""

    def __init__(
        self,
        scalar_channels: int,
        *,
        output_scale: float,
        epsilon: float,
    ) -> None:
        super().__init__()
        if min(scalar_channels, output_scale, epsilon) <= 0:
            raise ValueError("canonical quaternion dimensions must be positive")
        self.scalar_channels = int(scalar_channels)
        self.output_scale = float(output_scale)
        self.epsilon = float(epsilon)
        self.scalar_norm = nn.LayerNorm(self.scalar_channels).float()
        self.projection = nn.Linear(self.scalar_channels, 4).float()
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.register_buffer(
            "identity_quaternion",
            torch.tensor((1.0, 0.0, 0.0, 0.0), dtype=torch.float64),
        )

    def forward(
        self, scalar_features: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if scalar_features.shape[-2:] != (self.scalar_channels, 1):
            raise ValueError("l=0 hub features must have shape [...,channels,1]")
        scalar = self.scalar_norm(
            scalar_features.squeeze(-1).to(self.scalar_norm.weight.dtype)
        )
        raw = self.identity_quaternion.to(scalar) + self.output_scale * self.projection(scalar)
        raw_norm = torch.linalg.vector_norm(raw, dim=-1)
        quaternion = raw / raw_norm[..., None].clamp_min(self.epsilon)
        w, x, y, z = quaternion.unbind(dim=-1)
        two = quaternion.new_tensor(2.0)
        frame = torch.stack(
            (
                1 - two * (y * y + z * z),
                two * (x * y - z * w),
                two * (x * z + y * w),
                two * (x * y + z * w),
                1 - two * (x * x + z * z),
                two * (y * z - x * w),
                two * (x * z - y * w),
                two * (y * z + x * w),
                1 - two * (x * x + y * y),
            ),
            dim=-1,
        ).reshape(*quaternion.shape[:-1], 3, 3).to(torch.float64)
        vector_norm = torch.linalg.vector_norm(quaternion[..., 1:], dim=-1)
        angle = 2.0 * torch.atan2(vector_norm, quaternion[..., 0].abs())
        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        ones = torch.ones_like(raw_norm, dtype=frame.dtype)
        return frame, {
            "frame_first_norm": raw_norm.to(frame),
            "frame_second_norm": raw_norm.to(frame),
            "frame_quality": ones,
            "frame_orthogonality_error": torch.linalg.matrix_norm(
                frame.mT @ frame - identity, dim=(-2, -1)
            ),
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": angle.to(frame),
            "frame_activation": ones,
        }


class AtomwiseCanonicalL2Frame(nn.Module):
    """Zero-jet symmetric-traceless eigenframe in body coordinates."""

    def __init__(
        self,
        scalar_channels: int,
        *,
        output_scale: float,
        epsilon: float,
    ) -> None:
        super().__init__()
        if min(scalar_channels, output_scale, epsilon) <= 0:
            raise ValueError("canonical l=2 frame dimensions must be positive")
        self.scalar_channels = int(scalar_channels)
        self.output_scale = float(output_scale)
        self.epsilon = float(epsilon)
        self.scalar_norm = nn.LayerNorm(self.scalar_channels).float()
        self.projection = nn.Linear(self.scalar_channels, 5).float()
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.register_buffer(
            "identity_seed_tensor",
            torch.diag(torch.tensor((-1.0, 0.0, 1.0), dtype=torch.float64)),
        )

    def forward(
        self, scalar_features: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if scalar_features.shape[-2:] != (self.scalar_channels, 1):
            raise ValueError("l=0 hub features must have shape [...,channels,1]")
        scalar = self.scalar_norm(
            scalar_features.squeeze(-1).to(self.scalar_norm.weight.dtype)
        )
        coefficients = self.projection(scalar)
        learned = l2_spherical_to_cartesian_tensor(coefficients).to(torch.float64)
        tensor = self.identity_seed_tensor.to(learned) + self.output_scale * learned
        eigenvalues, frame = torch.linalg.eigh(tensor)
        handedness = torch.where(
            torch.linalg.det(frame) < 0,
            eigenvalues.new_tensor(-1.0),
            eigenvalues.new_tensor(1.0),
        )
        frame = frame @ torch.diag_embed(
            torch.stack(
                (torch.ones_like(handedness), torch.ones_like(handedness), handedness),
                dim=-1,
            )
        )
        gap = torch.diff(eigenvalues, dim=-1).abs().amin(dim=-1)
        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        cosine = (
            (torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
        ).clamp(-1.0, 1.0)
        return frame, {
            "frame_first_norm": gap,
            "frame_second_norm": gap,
            "frame_quality": gap / tensor.square().sum(dim=(-2, -1)).sqrt().clamp_min(
                self.epsilon
            ),
            "frame_orthogonality_error": torch.linalg.matrix_norm(
                frame.mT @ frame - identity, dim=(-2, -1)
            ),
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": torch.acos(cosine),
            "frame_activation": torch.ones_like(gap),
            "frame_final_eigengap": gap,
        }


class LearnedGlobalMomentFrame(nn.Module):
    """Reference-free trainable molecular frame from invariant atom scores.

    Two global polar vectors are weighted sums of centered nuclear positions.
    The weights depend only on elements and smooth radial environment
    fingerprints, so the construction is permutation invariant and exactly
    covariant.  Analytic fixed moments provide a conditioned cold frame; a
    zero-initialized MLP can then learn more stationary anchors without a
    stored reference geometry.
    """

    def __init__(
        self,
        *,
        elements: tuple[int, ...],
        hidden_channels: int = 32,
        output_scale: float = 0.1,
        epsilon: float = 1.0e-10,
    ) -> None:
        super().__init__()
        if not elements or min(hidden_channels, output_scale, epsilon) <= 0:
            raise ValueError("global moment-frame dimensions must be positive")
        self.elements = tuple(int(value) for value in elements)
        self.output_scale = float(output_scale)
        self.epsilon = float(epsilon)
        self.register_buffer(
            "radial_exponents",
            torch.tensor((0.2, 0.5, 1.0, 2.0), dtype=torch.float64),
        )
        feature_channels = len(self.elements) * (1 + len(self.radial_exponents))
        self.score_head = nn.Sequential(
            nn.Linear(feature_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 2),
        ).float()
        nn.init.zeros_(self.score_head[-1].weight)
        nn.init.zeros_(self.score_head[-1].bias)

    def _single(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        charges = atomic_numbers.to(positions)
        center = torch.einsum("i,ij->j", charges / charges.sum(), positions)
        centered = positions - center
        active = ~torch.eye(
            len(positions), dtype=torch.bool, device=positions.device
        )
        # ``torch.cdist``'s fused CUDA backward does not implement the second
        # derivative required by exact force-loss training.  Form the tiny
        # molecular distance matrix explicitly instead.  Giving the diagonal
        # a constant positive squared distance keeps ``sqrt`` regular there;
        # the diagonal is masked out immediately below and has identically
        # zero coordinate derivative.
        displacement = positions[:, None, :] - positions[None, :, :]
        squared_distance = displacement.square().sum(dim=-1)
        squared_distance = squared_distance + (~active).to(positions)
        distance = squared_distance.sqrt()
        neighbor_element = torch.stack(
            [(atomic_numbers == element).to(positions) for element in self.elements],
            dim=-1,
        )
        radial = torch.exp(
            -distance[..., None] * self.radial_exponents.to(positions)
        ) * active[..., None].to(positions)
        environment = torch.einsum("ijq,je->iqe", radial, neighbor_element).flatten(-2)
        self_element = torch.stack(
            [(atomic_numbers == element).to(positions) for element in self.elements],
            dim=-1,
        )
        fingerprint = torch.cat((self_element, environment), dim=-1)
        learned_scores = self.score_head(
            fingerprint.to(self.score_head[0].weight.dtype)
        ).to(positions)

        radius = torch.linalg.vector_norm(centered, dim=-1)
        base_first = charges.pow(1.5) * radius
        base_second = charges.pow(3.0) * radius.pow(3.0)
        scores = torch.stack((base_first, base_second), dim=-1)
        # Normalize each analytic score so the learned correction has a
        # molecule-size-independent scale.
        score_scale = scores.square().mean(dim=0).sqrt().clamp_min(self.epsilon)
        scores = scores / score_scale + self.output_scale * learned_scores
        vectors = torch.einsum("ik,ij->kj", scores, centered)
        axes, diagnostics = two_vector_rotation_frame(
            vectors[0].to(torch.float64),
            vectors[1].to(torch.float64),
            epsilon=self.epsilon,
        )
        body = centered @ axes
        return body, axes, center, diagnostics

    def forward(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if positions.ndim == 2:
            return self._single(positions, atomic_numbers)
        if positions.ndim != 3:
            raise ValueError("global moment-frame positions must be batched or unbatched")
        rows = [self._single(value, atomic_numbers) for value in positions]
        return (
            torch.stack([row[0] for row in rows]),
            torch.stack([row[1] for row in rows]),
            torch.stack([row[2] for row in rows]),
            {
                name: torch.stack([row[3][name] for row in rows])
                for name in rows[0][3]
            },
        )


class AtomwiseGlobalSG1LegacyTwoVectorFrame(AtomwiseGlobalSG1TwoVectorFrame):
    """Immediately active historical G--S controller in the SG-1 body.

    This is the exact reference-free analogue of the historical two-vector
    controller: SG-1 supplies a common instantaneous body coordinate system,
    while the first two normalized body-frame ``l=1`` channels define the
    atomwise residual frame without an activation gate or laboratory salt.
    """

    def __init__(self, vector_channels: int, *, epsilon: float = 1.0e-10) -> None:
        nn.Module.__init__(self)
        if epsilon <= 0.0:
            raise ValueError("SG-1 legacy two-vector epsilon must be positive")
        self.vector_channels = int(vector_channels)
        self.epsilon = float(epsilon)
        self.sg1_frame = AtomwiseGlobalSG1Frame(epsilon=epsilon)
        self.body_frame = AtomwiseLegacyTwoVectorFrame(
            vector_channels,
            epsilon=epsilon,
        )


class AtomwiseSaltedTwoVectorFrame(nn.Module):
    """Zero-jet two-vector Gram--Schmidt frame with a fading lab salt.

    Two zero-initialized global projections span exactly the same pair of
    equivariant ``l=1`` channel mixtures as the historical two-vector frame.
    A Gram-determinant gate supplies fixed ``e_z`` and ``e_x`` representatives
    only while the learned pair is unresolved.  The cold frame is therefore
    exactly identity in the ``[t,b,n]`` convention and its learned geometry
    jet is exactly zero, while both projections receive a parameter gradient
    on the first update.
    """

    def __init__(
        self,
        vector_channels: int,
        *,
        output_scale: float,
        degeneracy_tau: float = 0.3,
        laboratory_salt_scale: float = 1.0,
        epsilon: float = 1.0e-10,
    ) -> None:
        super().__init__()
        if vector_channels < 2:
            raise ValueError("salted two-vector frames require at least two l=1 channels")
        if min(output_scale, degeneracy_tau, laboratory_salt_scale, epsilon) <= 0.0:
            raise ValueError("salted two-vector frame scales must be positive")
        if degeneracy_tau > 1.0:
            raise ValueError("the Gram--Schmidt degeneracy scale must not exceed one")
        self.vector_channels = int(vector_channels)
        self.output_scale = float(output_scale)
        self.degeneracy_tau = float(degeneracy_tau)
        self.laboratory_salt_scale = float(laboratory_salt_scale)
        self.epsilon = float(epsilon)
        # These are the two unrestricted channel projections of the old G--S
        # controller, expressed without its nonzero random/base channels.
        self.first_projection = nn.Parameter(torch.zeros(vector_channels, dtype=torch.float32))
        self.second_projection = nn.Parameter(torch.zeros(vector_channels, dtype=torch.float32))
        self.register_buffer(
            "laboratory_first",
            torch.tensor((0.0, 0.0, 1.0), dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "laboratory_second",
            torch.tensor((1.0, 0.0, 0.0), dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "salt_multiplier",
            torch.ones((), dtype=torch.float64),
            persistent=False,
        )

    def set_salt_multiplier(self, value: float) -> None:
        if not 0.0 < value <= 1.0:
            raise ValueError("the G--S salt multiplier must lie in (0,1]")
        self.salt_multiplier.fill_(float(value))

    def forward(
        self, vector_features: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if vector_features.shape[-2:] != (self.vector_channels, 3):
            raise ValueError("l=1 hub features must have shape [...,channels,3]")
        scale = vector_features.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(
            1.0e-6
        )
        normalized = vector_features / scale
        coefficient_scale = self.output_scale / math.sqrt(self.vector_channels)
        learned_first = coefficient_scale * torch.einsum(
            "...cm,c->...m",
            normalized,
            self.first_projection.to(normalized),
        )
        learned_second = coefficient_scale * torch.einsum(
            "...cm,c->...m",
            normalized,
            self.second_projection.to(normalized),
        )
        learned_first = learned_first.to(torch.float64)
        learned_second = learned_second.to(torch.float64)

        learned_cross = torch.linalg.cross(learned_first, learned_second, dim=-1)
        gram_determinant = learned_cross.square().sum(dim=-1)
        tau_four = learned_first.new_tensor(self.degeneracy_tau).pow(4)
        laboratory_gate = tau_four / (gram_determinant + tau_four)
        effective_salt_scale = self.laboratory_salt_scale * self.salt_multiplier.to(
            learned_first
        )
        salt = laboratory_gate[..., None] * effective_salt_scale
        first = learned_first + salt * self.laboratory_first.to(learned_first)
        second = learned_second + salt * self.laboratory_second.to(learned_second)

        first_norm = torch.linalg.vector_norm(first, dim=-1)
        normal = first / first_norm[..., None].clamp_min(self.epsilon)
        transverse = second - (normal * second).sum(dim=-1, keepdim=True) * normal
        transverse_norm = torch.linalg.vector_norm(transverse, dim=-1)
        tangent = transverse / transverse_norm[..., None].clamp_min(self.epsilon)
        binormal = torch.linalg.cross(normal, tangent, dim=-1)
        tangent = torch.linalg.cross(binormal, normal, dim=-1)
        # With the cold seeds n=e_z and t=e_x, [t,b,n] is exactly I.
        frame = torch.stack((tangent, binormal, normal), dim=-1)

        second_norm = torch.linalg.vector_norm(second, dim=-1)
        quality = torch.linalg.vector_norm(
            torch.linalg.cross(first, second, dim=-1), dim=-1
        ) / (first_norm * second_norm).clamp_min(self.epsilon)
        identity = torch.eye(3, dtype=frame.dtype, device=frame.device)
        orthogonality = torch.linalg.matrix_norm(frame.mT @ frame - identity, dim=(-2, -1))
        cosine = (
            (torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
        ).clamp(-1.0, 1.0)
        learned_first_norm = torch.linalg.vector_norm(learned_first, dim=-1)
        learned_second_norm = torch.linalg.vector_norm(learned_second, dim=-1)
        degenerate = laboratory_gate > 0.5
        return frame, {
            "frame_first_norm": first_norm,
            "frame_second_norm": transverse_norm,
            "frame_quality": quality,
            "frame_orthogonality_error": orthogonality,
            "frame_determinant": torch.linalg.det(frame),
            "frame_rotation_angle": torch.acos(cosine),
            "frame_activation": torch.ones_like(first_norm),
            "frame_laboratory_salt_gate": laboratory_gate,
            "frame_laboratory_salt_multiplier": self.salt_multiplier.to(first_norm).expand_as(
                first_norm
            ),
            "frame_laboratory_salt_effective_scale": effective_salt_scale.expand_as(first_norm),
            "frame_unsalted_gram_determinant": gram_determinant,
            "frame_learned_first_norm": learned_first_norm,
            "frame_learned_second_norm": learned_second_norm,
            "frame_final_first_norm": first_norm,
            "frame_final_transverse_norm": transverse_norm,
            "frame_degenerate": degenerate.to(first_norm),
        }


class ResolutionAwareAngularMask(nn.Module):
    """Conservative angular-band mask derived from Lebedev rule size."""

    # Algebraic precision of the standard Lebedev-Laikov sequence.  The model
    # degree is capped directly by this precision.  Unknown rules use the
    # conservative O(sqrt(N)) lower bound below.
    _LEBEDEV_PRECISION = {
        6: 3,
        14: 5,
        26: 7,
        38: 9,
        50: 11,
        74: 13,
        86: 15,
        110: 17,
        146: 19,
        170: 21,
        194: 23,
        230: 25,
        266: 27,
        302: 29,
        350: 31,
        434: 35,
        590: 41,
        770: 47,
        974: 53,
        1202: 59,
        1454: 65,
        1730: 71,
        2030: 77,
        2354: 83,
        2702: 89,
        3074: 95,
        3470: 101,
        3890: 107,
        4334: 113,
        4802: 119,
        5294: 125,
        5810: 131,
    }

    def __init__(self, resolutions: torch.Tensor, l_max: int) -> None:
        super().__init__()
        values = torch.as_tensor(resolutions, dtype=torch.long)
        allowed = []
        for value in values.detach().cpu().tolist():
            precision = self._LEBEDEV_PRECISION.get(
                int(value),
                max(0, int(math.sqrt(max(int(value), 1))) - 2),
            )
            allowed.append(min(int(l_max), int(precision)))
        self.register_buffer("resolutions", values)
        self.register_buffer(
            "allowed_l",
            torch.as_tensor(allowed, dtype=torch.long),
        )
        self.l_max = int(l_max)

    def forward(self, resolution_ids: torch.Tensor) -> torch.Tensor:
        """Return a ``[items, l_max+1]`` Boolean mask."""

        allowed = self.allowed_l[resolution_ids]
        degree = torch.arange(
            self.l_max + 1,
            device=resolution_ids.device,
            dtype=allowed.dtype,
        )
        return degree[None] <= allowed[:, None]


class NequIPXLHubAdapter(nn.Module):
    """Official NequIP atom representation exposed before scalar readout.

    ``preset="XL"`` preserves the historical grid-controller contract.
    Smaller official presets are also supported for consumers such as the
    adaptive support-basis model.
    """

    bohr_to_angstrom = 0.529177210903

    def __init__(
        self,
        *,
        cutoff_angstrom: float = 5.0,
        average_neighbors: float = 8.0,
        seed: int = 20260724,
        elements: tuple[int, ...] = (1, 6, 8),
        preset: str = "XL",
    ) -> None:
        super().__init__()
        try:
            from nequip.model import PresetNequIPGNNModel
            from nequip.utils.global_state import (
                global_state_initialized,
                set_global_state,
            )
        except ImportError as error:  # pragma: no cover - environment contract
            raise ImportError(
                "NequIPXLHubAdapter requires the official nequip package; "
                "install nequip 0.18 in a separate environment"
            ) from error

        if not global_state_initialized():
            set_global_state()
        self.elements = tuple(elements)
        self.register_buffer(
            "_element_numbers",
            torch.as_tensor(self.elements, dtype=torch.long),
            persistent=False,
        )
        self.cutoff_angstrom = float(cutoff_angstrom)
        preset = preset.upper()
        layouts = {
            "S": (2, (128, 64)),
            "M": (4, (128, 64, 32)),
            "L": (6, (128, 64, 32, 32)),
            "XL": (6, (320, 96, 64, 32, 32)),
        }
        if preset not in layouts:
            raise ValueError(f"unsupported official NequIP preset {preset!r}")
        self.preset = preset
        self.use_complete_graph = False
        self.register_buffer(
            "_complete_graph_first",
            torch.empty(0, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_complete_graph_second",
            torch.empty(0, dtype=torch.long),
            persistent=False,
        )
        self.interaction_layers, self.feature_widths = layouts[preset]
        self.output_layer_name = f"layer{self.interaction_layers - 1}_convnet"
        type_names = [self._element_name(value) for value in self.elements]
        zeros = {name: 0.0 for name in type_names}
        ones = {name: 1.0 for name in type_names}
        self.nequip = PresetNequIPGNNModel(
            preset=preset,
            seed=seed,
            model_dtype="float32",
            type_names=type_names,
            r_max=float(cutoff_angstrom),
            avg_num_neighbors=float(average_neighbors),
            per_type_energy_shifts=zeros,
            per_type_energy_scales=ones,
            do_derivatives=False,
        )
        self.l_max = len(self.feature_widths) - 1
        self.feature_irreps = o3.Irreps(
            [
                (width, (degree, 1 if degree % 2 == 0 else -1))
                for degree, width in enumerate(self.feature_widths)
            ]
        )
        # The last interaction is the task-specific scalar projection; the
        # complete equivariant hub is the preceding layer output.
        freeze = False
        for name, module in self._sequential_model().named_children():
            if name == self.output_layer_name:
                freeze = True
            if freeze:
                for parameter in module.parameters():
                    parameter.requires_grad_(False)

    @staticmethod
    def _element_name(atomic_number: int) -> str:
        names = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}
        try:
            return names[int(atomic_number)]
        except KeyError as error:
            raise ValueError(f"unsupported NequIP-XL element {atomic_number}") from error

    def _sequential_model(self) -> nn.Module:
        model = self.nequip.model
        return getattr(model, "func", model)

    def _apply(self, function):
        """Keep NequIP's input-cast metadata aligned with its parameters."""

        super()._apply(function)
        # GraphModel uses this attribute to cast graph fields on entry.  A
        # plain ``module.double()`` changes parameters but not this metadata.
        self.nequip.model_dtype = module_floating_dtype(self)
        return self

    def _atom_types(self, numbers: torch.Tensor) -> torch.Tensor:
        supported = self._element_numbers.to(device=numbers.device, dtype=numbers.dtype)
        matches = numbers[..., None] == supported
        if not self.use_complete_graph and not bool(matches.any(dim=-1).all()):
            raise ValueError("atomic numbers include an unsupported element")
        return matches.to(torch.long).argmax(dim=-1)

    def set_complete_graph_topology(self, atoms: int, *, enabled: bool = True) -> None:
        """Use a fixed all-pairs molecular graph for capture-safe inference.

        This is exact only while every distinct atomic pair lies inside the
        configured NequIP cutoff.  The deployment caller owns that geometric
        qualification; the method merely removes dynamic ``cdist/nonzero``
        topology construction from a fixed-composition hot path.
        """

        atoms = int(atoms)
        if atoms < 1:
            raise ValueError("complete graph needs at least one atom")
        device = next(self.parameters()).device
        indices = torch.arange(atoms, dtype=torch.long, device=device)
        first = indices[:, None].expand(atoms, atoms).reshape(-1)
        second = indices[None, :].expand(atoms, atoms).reshape(-1)
        active = first != second
        self._complete_graph_first = first[active]
        self._complete_graph_second = second[active]
        self.use_complete_graph = bool(enabled)

    @staticmethod
    def _cast_graph_floating(
        graph: dict[str, torch.Tensor], dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        # Some NequIP preprocessing modules retain their construction dtype
        # (notably spherical harmonics and Bessel encodings) after
        # ``module.double()``.  The explicit cast is needed only by the small
        # authoritative FP64 qualification lane and is a no-op in production.
        return {
            key: (
                value.to(dtype=dtype)
                if torch.is_tensor(value) and value.is_floating_point()
                else value
            )
            for key, value in graph.items()
        }

    def _flat_features(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        from nequip.data import AtomicDataDict

        device = next(self.parameters()).device
        neural_dtype = module_floating_dtype(self)
        positions = positions_bohr.to(device=device, dtype=neural_dtype) * self.bohr_to_angstrom
        numbers = atomic_numbers.to(device=device, dtype=torch.long)
        if self.use_complete_graph:
            first = self._complete_graph_first
            second = self._complete_graph_second
            if len(first) != len(positions) * (len(positions) - 1):
                raise ValueError("fixed complete-graph topology has the wrong atom count")
        else:
            distance = torch.cdist(positions, positions)
            active = (distance < self.cutoff_angstrom) & (distance > 1.0e-7)
            first, second = active.nonzero(as_tuple=True)
        graph = {
            AtomicDataDict.POSITIONS_KEY: positions,
            AtomicDataDict.ATOMIC_NUMBERS_KEY: numbers,
            AtomicDataDict.ATOM_TYPE_KEY: self._atom_types(numbers),
            AtomicDataDict.EDGE_INDEX_KEY: torch.stack((first, second)),
            AtomicDataDict.EDGE_CELL_SHIFT_KEY: positions.new_zeros((len(first), 3)),
            AtomicDataDict.CELL_KEY: torch.eye(3, dtype=positions.dtype, device=device) * 100.0,
            AtomicDataDict.PBC_KEY: torch.zeros(3, dtype=torch.bool, device=device),
        }
        for name, module in self._sequential_model().named_children():
            if name == self.output_layer_name:
                break
            graph = module(graph)
            graph = self._cast_graph_floating(graph, neural_dtype)
        features = graph[AtomicDataDict.NODE_FEATURES_KEY]
        if features.shape[-1] != self.feature_irreps.dim:
            raise RuntimeError(
                "official NequIP-XL feature layout changed: "
                f"{features.shape[-1]} != {self.feature_irreps.dim}"
            )
        return features

    def _flat_features_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate one disconnected NequIP graph for a homogeneous batch."""

        from nequip.data import AtomicDataDict

        if positions_bohr.ndim != 3 or positions_bohr.shape[-1] != 3:
            raise ValueError("batched positions must have shape [batch,atoms,3]")
        batch_size, atoms, _ = positions_bohr.shape
        if atomic_numbers.ndim == 1:
            if atomic_numbers.shape != (atoms,):
                raise ValueError("atomic numbers do not match batched positions")
            numbers = atomic_numbers.unsqueeze(0).expand(batch_size, -1)
        elif atomic_numbers.shape == (batch_size, atoms):
            numbers = atomic_numbers
        else:
            raise ValueError("atomic numbers must have shape [atoms] or [batch,atoms]")

        device = next(self.parameters()).device
        neural_dtype = module_floating_dtype(self)
        positions = positions_bohr.to(device=device, dtype=neural_dtype) * self.bohr_to_angstrom
        numbers = numbers.to(device=device, dtype=torch.long)
        if self.use_complete_graph:
            base_first = self._complete_graph_first
            base_second = self._complete_graph_second
            if len(base_first) != atoms * (atoms - 1):
                raise ValueError("fixed complete-graph topology has the wrong atom count")
            frame = torch.arange(batch_size, dtype=torch.long, device=device).repeat_interleave(
                len(base_first)
            )
            first = base_first.repeat(batch_size)
            second = base_second.repeat(batch_size)
        else:
            distance = torch.cdist(positions, positions)
            active = (distance < self.cutoff_angstrom) & (distance > 1.0e-7)
            frame, first, second = active.nonzero(as_tuple=True)
        offsets = frame * atoms
        flat_positions = positions.reshape(batch_size * atoms, 3)
        flat_numbers = numbers.reshape(batch_size * atoms)
        batch = torch.arange(batch_size, dtype=torch.long, device=device).repeat_interleave(atoms)
        graph = {
            AtomicDataDict.POSITIONS_KEY: flat_positions,
            AtomicDataDict.ATOMIC_NUMBERS_KEY: flat_numbers,
            AtomicDataDict.ATOM_TYPE_KEY: self._atom_types(flat_numbers),
            AtomicDataDict.EDGE_INDEX_KEY: torch.stack((offsets + first, offsets + second)),
            AtomicDataDict.EDGE_CELL_SHIFT_KEY: flat_positions.new_zeros((len(first), 3)),
            AtomicDataDict.CELL_KEY: torch.eye(3, dtype=flat_positions.dtype, device=device).expand(
                batch_size, -1, -1
            )
            * 100.0,
            AtomicDataDict.PBC_KEY: torch.zeros((batch_size, 3), dtype=torch.bool, device=device),
            AtomicDataDict.BATCH_KEY: batch,
            AtomicDataDict.NUM_NODES_KEY: torch.full(
                (batch_size,), atoms, dtype=torch.long, device=device
            ),
        }
        for name, module in self._sequential_model().named_children():
            if name == self.output_layer_name:
                break
            graph = module(graph)
            graph = self._cast_graph_floating(graph, neural_dtype)
        features = graph[AtomicDataDict.NODE_FEATURES_KEY]
        if features.shape[-1] != self.feature_irreps.dim:
            raise RuntimeError(
                "official NequIP-XL feature layout changed: "
                f"{features.shape[-1]} != {self.feature_irreps.dim}"
            )
        return features.reshape(batch_size, atoms, -1)

    def hub_features(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[torch.Tensor]:
        flat = self._flat_features(positions_bohr, atomic_numbers)
        result = []
        for degree, (width, irrep), feature_slice in zip(
            range(self.l_max + 1),
            self.feature_irreps,
            self.feature_irreps.slices(),
            strict=True,
        ):
            if irrep.l != degree:
                raise RuntimeError("unexpected NequIP-XL irrep ordering")
            result.append(flat[:, feature_slice].reshape(len(flat), width, 2 * degree + 1))
        return result

    def hub_features_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[torch.Tensor]:
        flat = self._flat_features_batch(positions_bohr, atomic_numbers)
        result = []
        for degree, (width, irrep), feature_slice in zip(
            range(self.l_max + 1),
            self.feature_irreps,
            self.feature_irreps.slices(),
            strict=True,
        ):
            if irrep.l != degree:
                raise RuntimeError("unexpected NequIP-XL irrep ordering")
            result.append(
                flat[..., feature_slice].reshape(
                    flat.shape[0],
                    flat.shape[1],
                    width,
                    2 * degree + 1,
                )
            )
        return result


@dataclass(frozen=True)
class EquiformerV3SharedPreparation:
    """Geometry-dependent Equiformer inputs shared by independent trunks.

    XC and learned-J normally own different network parameters, but their
    periodic neighbor graph, edge vectors, Gaussian radial basis and Wigner
    preparation are identical whenever their geometric contracts match.  A
    preparation is deliberately scoped to one model evaluation: its tensors
    retain the coordinate graph, while the mutable caches only memoize exact
    deterministic transforms of those tensors for another frozen trunk.
    """

    batch_size: int
    atoms: int
    flat_positions: torch.Tensor
    flat_numbers: torch.Tensor
    edge_index: torch.Tensor
    edge_vector: torch.Tensor
    edge_distance: torch.Tensor
    batch: torch.Tensor
    frame: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    cutoff_angstrom: float
    device: torch.device
    dtype: torch.dtype
    edge_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )


class EquiformerV3HubAdapter(nn.Module):
    """Official EquiformerV3 atom representation exposed before readout.

    The upstream repository is intentionally kept as a pinned external source
    tree instead of copying its implementation here. This adapter supplies
    only the optional-dependency shims needed for encoder-only use, builds the
    molecular graph directly, and returns the final SO(3) feature tensor in
    the common hub-feature layout used by the quantile decoder.
    """

    bohr_to_angstrom = 0.529177210903

    @contextmanager
    def _saved_tensor_audit_stage(self, label: str):
        """Label tensors saved by one optional Equiformer audit region."""

        state = getattr(self, "_saved_tensor_audit_state", None)
        if state is None:
            yield
            return
        previous = state["label"]
        state["label"] = str(label)
        try:
            yield
        finally:
            state["label"] = previous

    @contextmanager
    def _saved_tensor_audit(self):
        """Inventory autograd's retained Equiformer tensors without copies.

        This diagnostic is deliberately opt-in because saved-tensor hooks add
        Python dispatch to every autograd save.  It records both logical save
        volume and unique CUDA-storage volume; the latter avoids counting
        multiple views of one allocation as independent activation memory.
        """

        if os.environ.get("NAO_EQUIFORMER_SAVED_TENSOR_AUDIT", "0") != "1":
            yield
            return
        if os.environ.get("NAO_CONTROLLER_SAVED_TENSOR_DTYPE", "fp32").lower() != "fp32":
            raise RuntimeError(
                "Equiformer saved-tensor audit requires "
                "NAO_CONTROLLER_SAVED_TENSOR_DTYPE=fp32 so it does not mask "
                "the controller compression hook"
            )

        state: dict[str, Any] = {
            "label": "unclassified",
            "groups": {},
            "storages": {},
        }
        self._saved_tensor_audit_state = state

        def pack(tensor: torch.Tensor):
            label = str(state["label"])
            groups = state["groups"]
            group = groups.setdefault(
                label,
                {
                    "save_count": 0,
                    "logical_bytes": 0,
                    "unique_storage_bytes": 0,
                    "dtypes": {},
                    "shapes": {},
                },
            )
            logical_bytes = int(tensor.numel() * tensor.element_size())
            group["save_count"] += 1
            group["logical_bytes"] += logical_bytes
            dtype_name = str(tensor.dtype).removeprefix("torch.")
            group["dtypes"][dtype_name] = (
                int(group["dtypes"].get(dtype_name, 0)) + logical_bytes
            )
            shape_name = "x".join(str(int(value)) for value in tensor.shape)
            shape_key = f"{dtype_name}:{shape_name or 'scalar'}"
            shape_entry = group["shapes"].setdefault(
                shape_key,
                {
                    "count": 0,
                    "logical_bytes": 0,
                    "unique_storage_bytes": 0,
                },
            )
            shape_entry["count"] += 1
            shape_entry["logical_bytes"] += logical_bytes
            try:
                storage = tensor.untyped_storage()
                storage_key = (
                    str(tensor.device),
                    int(storage.data_ptr()),
                    int(storage.nbytes()),
                )
                if storage_key not in state["storages"]:
                    storage_bytes = int(storage.nbytes())
                    state["storages"][storage_key] = label
                    group["unique_storage_bytes"] += storage_bytes
                    shape_entry["unique_storage_bytes"] += storage_bytes
            except (RuntimeError, NotImplementedError):
                # Meta/fake tensors have no material storage.  Logical volume
                # remains useful when auditing a compiled dry run.
                pass
            return tensor

        def unpack(tensor: torch.Tensor):
            return tensor

        handles = []
        blocks = getattr(self.model, "blocks", ())
        label_stack: list[str] = []
        for index, block in enumerate(blocks):
            label = f"block_{index}"

            def before(_module, _inputs, *, block_label=label):
                label_stack.append(str(state["label"]))
                state["label"] = block_label

            def after(_module, _inputs, output):
                state["label"] = label_stack.pop()
                return output

            handles.append(block.register_forward_pre_hook(before))
            handles.append(block.register_forward_hook(after))
        try:
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                yield
        finally:
            for handle in handles:
                handle.remove()
            self._saved_tensor_audit_state = None
            groups = state["groups"]
            for group in groups.values():
                group["top_shapes"] = [
                    {"shape": shape, **values}
                    for shape, values in sorted(
                        group.pop("shapes").items(),
                        key=lambda item: item[1]["unique_storage_bytes"],
                        reverse=True,
                    )[:12]
                ]
            self.last_saved_tensor_audit = {
                "logical_saved_bytes": int(
                    sum(group["logical_bytes"] for group in groups.values())
                ),
                "unique_storage_bytes": int(
                    sum(group["unique_storage_bytes"] for group in groups.values())
                ),
                "groups": groups,
            }

    @staticmethod
    def _deterministic_edge_order(
        edge_index: torch.Tensor,
    ) -> torch.Tensor | None:
        """Return the stable target order required by deterministic reductions."""

        if (
            os.environ.get(
                "NAO_EQUIFORMER_DETERMINISTIC_REDUCTIONS", "0"
            )
            != "1"
        ):
            return None
        return torch.argsort(edge_index[1], stable=True)

    def _edge_multiplicity_weights(
        self, edge_distance: torch.Tensor
    ) -> torch.Tensor:
        """Return a C2-continuous surrogate for periodic image counts.

        Native pair features average all periodic-image edge scalars belonging
        to one ordered atom pair.  Dividing by an integer edge count is
        discontinuous when a zero-envelope image crosses the Equiformer
        cutoff: the numerator is continuous, while the denominator jumps by
        one.  A narrow smootherstep membership is identically one in the
        interior and vanishes with two derivatives at the cutoff, preserving
        the checkpoint's mean convention away from the graph boundary.
        """

        if os.environ.get(
            "NAO_EQUIFORMER_CONTINUOUS_EDGE_MEAN", "0"
        ) != "1":
            return torch.ones_like(edge_distance)
        width = min(0.5, 0.25 * float(self.cutoff_angstrom))
        coordinate = (
            (float(self.cutoff_angstrom) - edge_distance) / width
        ).clamp(0.0, 1.0)
        return coordinate.pow(3) * (
            coordinate * (coordinate * 6.0 - 15.0) + 10.0
        )

    def __init__(
        self,
        model: nn.Module | None = None,
        *,
        source_root: str | Path | None = None,
        checkpoint: str | Path | None = None,
        cutoff_angstrom: float = 5.0,
        average_neighbors: float = 8.0,
        l_max: int = 6,
        m_max: int = 2,
        num_layers: int = 7,
        num_channels: int = 128,
        num_radial_basis: int = 64,
        attn_hidden_channels: int = 32,
        num_heads: int = 8,
        attn_alpha_channels: int = 64,
        attn_value_channels: int = 16,
        ffn_hidden_channels: int = 512,
        edge_channels: int = 128,
        edge_difference_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(edge_difference_smoothing) or edge_difference_smoothing < 0:
            raise ValueError("edge difference smoothing must be finite and nonnegative")
        # Opt-in until dynamics/accuracy qualification. Zero reproduces the
        # historical scalar; smoothing is not a backward-only force patch.
        self.edge_difference_smoothing = float(edge_difference_smoothing)
        if model is None:
            model_class = self._official_model_class(source_root)
            checkpoint_blocks = (
                os.environ.get("NAO_EQUIFORMER_CHECKPOINT_BLOCKS", "0") == "1"
            )
            checkpoint_plan_spec = os.environ.get(
                "NAO_EQUIFORMER_CHECKPOINT_PLAN"
            )
            if checkpoint_plan_spec is None:
                checkpoint_plan = [
                    1 if checkpoint_blocks else 0
                ] * int(num_layers)
            else:
                compact_plan = checkpoint_plan_spec.replace(",", "").replace(
                    " ", ""
                )
                if (
                    len(compact_plan) != int(num_layers)
                    or any(value not in "01" for value in compact_plan)
                ):
                    raise ValueError(
                        "NAO_EQUIFORMER_CHECKPOINT_PLAN must contain exactly "
                        f"{int(num_layers)} binary entries"
                    )
                checkpoint_plan = [int(value) for value in compact_plan]
            attention_grid = [20, 8] if l_max > 4 else [14, 8]
            feedforward_grid = [20, 20] if l_max > 4 else [14, 14]
            model = model_class(
                use_pbc=False,
                use_pbc_single=False,
                otf_graph=False,
                regress_forces=False,
                regress_stress=False,
                # Grid forces require derivatives through edge rotations.
                # Upstream's gradient mode retains those derivatives.
                direct_prediction=False,
                max_neighbors=128,
                max_radius=float(cutoff_angstrom),
                num_radial_basis=int(num_radial_basis),
                max_num_elements=128,
                num_layers=int(num_layers),
                num_channels=int(num_channels),
                attn_hidden_channels=int(attn_hidden_channels),
                num_heads=int(num_heads),
                attn_alpha_channels=int(attn_alpha_channels),
                attn_value_channels=int(attn_value_channels),
                ffn_hidden_channels=int(ffn_hidden_channels),
                norm_type="merge_layer_norm",
                lmax=int(l_max),
                mmax=min(int(m_max), int(l_max)),
                attn_grid_resolution_list=attention_grid,
                ffn_grid_resolution_list=feedforward_grid,
                edge_channels=int(edge_channels),
                use_atom_edge_embedding=True,
                use_envelope=True,
                attn_activation="sep-merge_gates2_swiglu",
                use_attn_renorm=True,
                use_add_merge=False,
                use_rad_l_parametrization=True,
                softcap=None,
                attn_eps=1.0e-8,
                ffn_activation="sep-merge_gates2_swiglu",
                use_grid_mlp=True,
                use_gate_force_head=True,
                # A quadrature rule must be a deterministic function of its
                # input geometry, so all stochastic layers are disabled.
                alpha_drop=0.0,
                attn_mask_rate=0.0,
                attn_weights_drop=0.0,
                value_drop=0.0,
                drop_path_rate=0.0,
                proj_drop=0.0,
                ffn_drop=0.0,
                use_head_reg=False,
                # This must be selected before constructing the transformer
                # blocks.  Equiformer chooses non-checkpointed activation
                # variants for checkpointed blocks; mutating the plan after
                # construction nests block and activation checkpoints and
                # increases the exact-force second-order memory peak.
                gradient_checkpointing_block_list=checkpoint_plan,
                avg_num_nodes=1.0,
                avg_degree=float(average_neighbors),
                enforce_max_neighbors_strictly=False,
            )
            backbone_dtype_name = os.environ.get("NAO_EQUIFORMER_DTYPE", "fp32").lower()
            backbone_dtypes = {
                "fp64": torch.float64,
                "fp32": torch.float32,
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
            }
            if backbone_dtype_name not in backbone_dtypes:
                raise ValueError("NAO_EQUIFORMER_DTYPE must be fp64, fp32, bf16, or fp16")
            model = model.to(dtype=backbone_dtypes[backbone_dtype_name])
            # Native LayerNorm has an incorrect reverse of its coordinate JVP
            # with respect to affine parameters on supported PyTorch releases.
            # Install the qualified custom first jet: native fused forward,
            # analytic JVP, and analytic mixed-compatible VJP.
            from model.pbe_operator.chunked_linear import (
                install_composable_layer_norms,
            )

            install_composable_layer_norms(model)
            # The exact l=6 force/Fock backward otherwise forms a several-GiB
            # batched linear-weight workspace on WC30.  The chunked rule is
            # algebraically exact and has negligible forward overhead, so it
            # is the production default for high-angular controllers.  An
            # explicit environment value remains available for ablations.
            default_chunked_vjp = "1" if int(l_max) >= 6 else "0"
            if os.environ.get("NAO_EQUIFORMER_CHUNKED_LINEAR_VJP", default_chunked_vjp) == "1":
                from model.pbe_operator.chunked_linear import (
                    install_chunked_derivative_linears,
                )

                installed = install_chunked_derivative_linears(model)
                if installed < 1:
                    raise RuntimeError("Equiformer contains no nn.Linear modules to replace")
        if checkpoint is not None:
            checkpoint_path = Path(checkpoint).expanduser().resolve()
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"EquiformerV3 checkpoint does not exist: {checkpoint_path}"
                )
            payload = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
            state = payload.get("state_dict", payload)
            if not isinstance(state, dict):
                raise TypeError("EquiformerV3 checkpoint must contain a state_dict mapping")
            state = {name.removeprefix("module."): value for name, value in state.items()}
            model.load_state_dict(state, strict=True)
            self.pretrained_checkpoint = str(checkpoint_path)
        else:
            self.pretrained_checkpoint = None
        self.model = model
        self.cutoff_angstrom = float(cutoff_angstrom)
        if hasattr(model, "hub_features"):
            widths = getattr(model, "feature_widths", None)
            if widths is None:
                raise TypeError("an injected hub-feature model must declare feature_widths")
            self.feature_widths = tuple(int(value) for value in widths)
            self._delegated_hub_features = True
        else:
            model_l_max = int(getattr(model, "lmax"))
            channels = int(getattr(model, "num_channels"))
            self.feature_widths = (channels,) * (model_l_max + 1)
            self._delegated_hub_features = False
        self.l_max = len(self.feature_widths) - 1
        # Capture the invariant attention scalar from the penultimate block.
        # This is the native learned directed edge representation: it already
        # mixes source/target node state, species and radial edge features.
        # A weak reference avoids a module/forward-hook ownership cycle.
        self._captured_edge_scalars: torch.Tensor | None = None
        # ``hub_features_and_preparation_batch`` asks the ordinary accepted
        # feature path to export the *same* graph/edge payload that it used.
        # This is deliberately a one-call capture rather than constructing a
        # nominally equivalent graph first: the learned l=1/l=2 grid frame is
        # sensitive to last-bit feature changes near a quotient boundary.
        self._capture_next_shared_preparation = False
        self._captured_shared_preparation: (
            EquiformerV3SharedPreparation | None
        ) = None
        self._captured_hub_features: list[torch.Tensor] | None = None
        self._edge_capture_handle = None
        if self._delegated_hub_features:
            self.edge_feature_width = 0
        else:
            blocks = getattr(model, "blocks", None)
            if blocks is None or len(blocks) < 2:
                raise RuntimeError(
                    "native edge export requires at least two Equiformer blocks"
                )
            attention = blocks[-2].ga
            self._register_edge_capture_hook(attention)
            directed_width = int(attention.num_heads * attention.attn_alpha_channels)
            # Pair consumers receive [mean(directed), abs(directed difference)].
            self.edge_feature_width = 2 * directed_width
        self.feature_irreps = o3.Irreps(
            [
                (width, (degree, 1 if degree % 2 == 0 else -1))
                for degree, width in enumerate(self.feature_widths)
            ]
        )
        # The upstream energy readout is not part of the quadrature encoder.
        energy_block = getattr(self.model, "energy_block", None)
        if energy_block is not None:
            for parameter in energy_block.parameters():
                parameter.requires_grad_(False)
        # A fixed-cell MD trajectory evaluates this adapter many times (grid
        # controller, learned J, and force rematerialization).  The inverse,
        # conservative image extent, and lattice translations are immutable
        # for such a trajectory.  Cache only the non-differentiable 2-D-cell
        # case; stress/cell-gradient calculations retain the original live
        # construction below.
        self._periodic_cell_plan_cache: dict[
            tuple,
            tuple[weakref.ReferenceType[torch.Tensor], tuple],
        ] = {}

    def _fixed_periodic_cell_plan(
        self,
        cell_bohr: torch.Tensor,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        float,
        torch.Tensor,
    ] | None:
        if cell_bohr.ndim != 2 or cell_bohr.requires_grad:
            return None
        key = (
            id(cell_bohr),
            int(cell_bohr._version),
            tuple(cell_bohr.shape),
            str(cell_bohr.device),
            str(cell_bohr.dtype),
            device.type,
            device.index,
            str(dtype),
            int(batch_size),
            float(self.cutoff_angstrom),
        )
        cached = self._periodic_cell_plan_cache.get(key)
        if cached is not None and cached[0]() is cell_bohr:
            return cached[1]
        base_cell = (
            cell_bohr.to(device=device, dtype=dtype) * self.bohr_to_angstrom
        )
        singular_minimum = float(
            torch.linalg.svdvals(base_cell).min().detach()
        )
        extent = int(math.ceil(self.cutoff_angstrom / singular_minimum)) + 1
        integer = torch.tensor(
            list(itertools.product(range(-extent, extent + 1), repeat=3)),
            dtype=dtype,
            device=device,
        )
        fractional_lower = (integer.abs() - 1.0).clamp_min(0.0)
        keep = (
            singular_minimum
            * torch.linalg.vector_norm(fractional_lower, dim=-1)
            < self.cutoff_angstrom
        )
        integer = integer[keep]
        base_translations = integer @ base_cell
        cell = base_cell.unsqueeze(0).expand(batch_size, -1, -1)
        inverse = torch.linalg.inv(base_cell).unsqueeze(0).expand_as(cell)
        translations = base_translations.unsqueeze(0).expand(
            batch_size, -1, -1
        )
        result = (cell, inverse, singular_minimum, translations)
        # A controller normally sees one fixed cell.  Bounding the cache also
        # prevents a long variable-cell audit from retaining old GPU plans.
        if len(self._periodic_cell_plan_cache) >= 4:
            self._periodic_cell_plan_cache.clear()
        self._periodic_cell_plan_cache[key] = (weakref.ref(cell_bohr), result)
        return result

    def _register_edge_capture_hook(self, attention=None) -> None:
        """Bind edge capture to this adapter instance.

        ``copy.deepcopy`` preserves a module's forward-hook callable, including
        the weak reference closed over by that callable.  A copied adapter must
        therefore register a fresh hook whose weak reference points at the copy;
        otherwise its edge output is written into the source adapter.  Retaining
        the copied hook is harmless (the source capture is reset on its next
        forward), while the new hook makes the copy independently functional.
        """

        if self._delegated_hub_features:
            return
        if attention is None:
            blocks = getattr(self.model, "blocks", None)
            if blocks is None or len(blocks) < 2:
                raise RuntimeError(
                    "native edge export requires at least two Equiformer blocks"
                )
            attention = blocks[-2].ga
        adapter_ref = weakref.ref(self)

        def capture_edge_scalars(_module, _inputs, output):
            adapter = adapter_ref()
            if adapter is not None:
                adapter._captured_edge_scalars = output

        self._edge_capture_handle = attention.alpha_act.register_forward_hook(
            capture_edge_scalars
        )
        object.__setattr__(self, "_edge_capture_attention", attention)

    @staticmethod
    def _install_encoder_dependency_shims() -> None:
        """Install narrow shims for optional upstream training dependencies."""

        try:
            import torch_scatter  # noqa: F401
        except ImportError:
            from torch_geometric.utils import scatter

            scatter_module = types.ModuleType("torch_scatter")
            scatter_module.scatter = scatter
            sys.modules["torch_scatter"] = scatter_module

        try:
            import fairchem.core.models.base  # noqa: F401

            return
        except ImportError:
            pass

        class _Registry:
            @staticmethod
            def register_model(_name: str):
                return lambda value: value

        class _GraphModelMixin:
            pass

        registry_module = types.ModuleType("fairchem.core.common.registry")
        registry_module.registry = _Registry()
        utils_module = types.ModuleType("fairchem.core.common.utils")
        utils_module.conditional_grad = lambda _context: lambda value: value
        base_module = types.ModuleType("fairchem.core.models.base")
        base_module.GraphModelMixin = _GraphModelMixin
        for name in (
            "fairchem",
            "fairchem.core",
            "fairchem.core.common",
            "fairchem.core.models",
        ):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["fairchem.core.common.registry"] = registry_module
        sys.modules["fairchem.core.common.utils"] = utils_module
        sys.modules["fairchem.core.models.base"] = base_module

    @classmethod
    def _official_model_class(cls, source_root: str | Path | None):
        root_value = source_root or os.environ.get("EQUIFORMER_V3_ROOT")
        if root_value is not None:
            root = Path(root_value).expanduser().resolve()
            if not (root / "experimental/models/equiformer_v3").is_dir():
                raise FileNotFoundError(f"invalid EquiformerV3 source root: {root}")
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
        cls._install_encoder_dependency_shims()
        try:
            module = importlib.import_module("experimental.models.equiformer_v3.equiformer_v3")
        except ImportError as error:
            raise ImportError(
                "EquiformerV3HubAdapter requires the official "
                "atomicarchitects/equiformer_v3 source tree; set "
                "EQUIFORMER_V3_ROOT to its checkout"
            ) from error
        # repository-side patches of the official source (model/pbe_operator/equiformer_patches.py)
        from model.pbe_operator.equiformer_patches import install as _install_patches
        _install_patches(module)
        return module.EquiformerV3_OC

    def prepare_shared_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell_bohr: torch.Tensor | None = None,
    ) -> EquiformerV3SharedPreparation:
        """Build the common periodic graph used by multiple Equiformers."""

        if positions_bohr.ndim != 3 or positions_bohr.shape[-1] != 3:
            raise ValueError("batched positions must have shape [batch,atoms,3]")
        batch_size, atoms, _ = positions_bohr.shape
        if atomic_numbers.ndim == 1:
            if atomic_numbers.shape != (atoms,):
                raise ValueError("atomic numbers do not match batched positions")
            numbers = atomic_numbers.unsqueeze(0).expand(batch_size, -1)
        elif atomic_numbers.shape == (batch_size, atoms):
            numbers = atomic_numbers
        else:
            raise ValueError(
                "atomic numbers must have shape [atoms] or [batch,atoms]"
            )

        device = next(self.model.parameters()).device
        neural_dtype = module_floating_dtype(self.model)
        positions = (
            positions_bohr.to(device=device, dtype=neural_dtype)
            * self.bohr_to_angstrom
        )
        numbers = numbers.to(device=device, dtype=torch.long)
        if cell_bohr is None:
            displacement = positions[:, :, None, :] - positions[:, None, :, :]
            distinct_atoms = ~torch.eye(
                atoms, dtype=torch.bool, device=device
            ).unsqueeze(0)
            # The diagonal is excluded from the graph.  Giving it an
            # arbitrary finite squared distance avoids the singular sqrt JVP.
            squared_distance = displacement.square().sum(dim=-1)
            distance = torch.sqrt(
                squared_distance + (~distinct_atoms).to(squared_distance.dtype)
            )
            active = (
                (distance < self.cutoff_angstrom)
                & (distance > 1.0e-7)
                & distinct_atoms
            )
            static_edges = (
                os.environ.get("NAO_EQUIFORMER_STATIC_EDGE_TOPOLOGY", "0")
                == "1"
            )
            topology_key = (batch_size, atoms, device.type, device.index)
            topology_cache = getattr(self, "_static_edge_topologies", None)
            if (
                static_edges
                and topology_cache is not None
                and topology_key in topology_cache
            ):
                frame, source, target = topology_cache[topology_key]
            else:
                frame, source, target = active.nonzero(as_tuple=True)
                if static_edges:
                    if topology_cache is None:
                        topology_cache = {}
                        self._static_edge_topologies = topology_cache
                    topology_cache[topology_key] = (
                        frame.detach(),
                        source.detach(),
                        target.detach(),
                    )
            offsets = frame * atoms
            edge_index = torch.stack((offsets + source, offsets + target))
            flat_positions = positions.reshape(batch_size * atoms, 3)
            edge_vector = (
                flat_positions[edge_index[0]] - flat_positions[edge_index[1]]
            )
        else:
            fixed_plan = self._fixed_periodic_cell_plan(
                cell_bohr,
                batch_size=batch_size,
                device=device,
                dtype=neural_dtype,
            )
            if fixed_plan is None:
                cell = (
                    cell_bohr.to(device=device, dtype=neural_dtype)
                    * self.bohr_to_angstrom
                )
                if cell.ndim == 2:
                    cell = cell.unsqueeze(0).expand(batch_size, -1, -1)
                if cell.shape != (batch_size, 3, 3):
                    raise ValueError(
                        "periodic cell must have shape [3,3] or [batch,3,3]"
                    )
                inverse_cell = torch.linalg.inv(cell)
                singular_minimum = float(
                    torch.linalg.svdvals(cell).min().detach()
                )
                extent = (
                    int(math.ceil(self.cutoff_angstrom / singular_minimum)) + 1
                )
                integer = torch.tensor(
                    list(
                        itertools.product(
                            range(-extent, extent + 1), repeat=3
                        )
                    ),
                    dtype=neural_dtype,
                    device=device,
                )
                fractional_lower = (integer.abs() - 1.0).clamp_min(0.0)
                keep = (
                    singular_minimum
                    * torch.linalg.vector_norm(fractional_lower, dim=-1)
                    < self.cutoff_angstrom
                )
                integer = integer[keep]
                translations = torch.einsum("ti,bij->btj", integer, cell)
            else:
                cell, inverse_cell, singular_minimum, translations = fixed_plan
            positions = _wrap_positions_in_periodic_cell(
                positions,
                cell,
                inverse_cell=inverse_cell,
            )
            displacement = (
                positions[:, None, :, None, :]
                - positions[:, None, None, :, :]
                - translations[:, :, None, None, :]
            )
            distance = torch.linalg.vector_norm(displacement, dim=-1)
            active = (distance < self.cutoff_angstrom) & (distance > 1.0e-7)
            frame, image, source, target = active.nonzero(as_tuple=True)
            offsets = frame * atoms
            edge_index = torch.stack((offsets + source, offsets + target))
            edge_vector = displacement[frame, image, source, target]

        deterministic_order = self._deterministic_edge_order(edge_index)
        if deterministic_order is not None:
            edge_index = edge_index.index_select(1, deterministic_order)
            edge_vector = edge_vector.index_select(0, deterministic_order)
            frame = frame.index_select(0, deterministic_order)
            source = source.index_select(0, deterministic_order)
            target = target.index_select(0, deterministic_order)

        flat_positions = positions.reshape(batch_size * atoms, 3)
        flat_numbers = numbers.reshape(batch_size * atoms)
        edge_distance = torch.linalg.vector_norm(edge_vector, dim=-1)
        batch = torch.arange(
            batch_size, dtype=torch.long, device=device
        ).repeat_interleave(atoms)
        return EquiformerV3SharedPreparation(
            batch_size=batch_size,
            atoms=atoms,
            flat_positions=flat_positions,
            flat_numbers=flat_numbers,
            edge_index=edge_index,
            edge_vector=edge_vector,
            edge_distance=edge_distance,
            batch=batch,
            frame=frame,
            source=source,
            target=target,
            cutoff_angstrom=self.cutoff_angstrom,
            device=device,
            dtype=neural_dtype,
        )

    def _edgeless_features(
        self,
        flat_numbers: torch.Tensor,
        batch: torch.Tensor,
        batch_size: int,
        atoms: int,
        neural_dtype: torch.dtype,
        return_edge_scalars: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """The trunk for a graph without edges (isolated atoms: no neighbour inside the cutoff).

        The official EquiformerV3 code does not accept an empty edge list (its edge frames, radial functions and SO(2)
        layers reshape with an inferred dimension).  With no edges every edge sum is zero, so the result is defined and
        is evaluated here from the same modules: the edge-degree embedding vanishes, each attention layer returns its
        output projection of a zero message, and the node-wise layers (norms, feed-forward networks) are unchanged.
        An atom whose last neighbour leaves the cutoff sphere reaches these features continuously, because every
        message is multiplied by the envelope, which vanishes at the cutoff."""

        model = self.model
        count = flat_numbers.shape[0]
        coefficients = (model.lmax + 1) ** 2
        embedding = model.sphere_embedding(flat_numbers).to(dtype=neural_dtype)
        values = torch.cat(
            (embedding[:, None, :], embedding.new_zeros((count, coefficients - 1, model.num_channels))), dim=1)
        for block in model.blocks:
            attention = block.ga
            message = values.new_zeros((count, coefficients, attention.num_heads * attention.attn_value_channels))
            outputs = attention.proj(message)
            if block.drop_path is not None:
                outputs = block.drop_path(outputs, batch)
            if block.proj_drop is not None:
                outputs = block.proj_drop(outputs)
            outputs = outputs + values
            residual = outputs
            outputs = block.ffn(block.norm_2(outputs))
            if block.drop_path is not None:
                outputs = block.drop_path(outputs, batch)
            if block.proj_drop is not None:
                outputs = block.proj_drop(outputs)
            if block.ffn_shortcut is not None:
                residual = block.ffn_shortcut(residual)
            values = outputs + residual
        values = model.norm(values)
        if values.shape[1] != (self.l_max + 1) ** 2:
            raise RuntimeError("official EquiformerV3 coefficient layout changed")
        values = values.reshape(batch_size, atoms, values.shape[1], -1)
        if not return_edge_scalars:
            return values
        # no edge, no attention scalar: an all-zero pair table in the layout of the edge-scalar export
        attention = getattr(self, "_edge_capture_attention", None)
        if attention is None:
            raise RuntimeError("the edge-scalar export of a graph without edges needs the capturing attention layer")
        channels = attention.num_heads * attention.attn_alpha_channels
        if getattr(self, "sparse_edge_scalars", False):
            from model.pbe_operator.smooth_pair_features import SparseSymmetricEdgeFeatures
            keys = torch.zeros(0, dtype=torch.long, device=values.device)
            return values, SparseSymmetricEdgeFeatures(
                keys, values.new_zeros((0, channels)), batch_size, atoms, self.edge_difference_smoothing)
        dense_edge = values.new_zeros((batch_size, atoms, atoms, channels))
        return values, symmetric_pair_features(dense_edge, self.edge_difference_smoothing)

    def _flat_features_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        cell_bohr: torch.Tensor | None = None,
        *,
        return_edge_scalars: bool = False,
        shared_preparation: EquiformerV3SharedPreparation | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if shared_preparation is not None:
            return self._flat_features_from_shared_preparation(
                shared_preparation,
                atomic_numbers=atomic_numbers,
                return_edge_scalars=return_edge_scalars,
            )
        if positions_bohr.ndim != 3 or positions_bohr.shape[-1] != 3:
            raise ValueError("batched positions must have shape [batch,atoms,3]")
        batch_size, atoms, _ = positions_bohr.shape
        if atomic_numbers.ndim == 1:
            if atomic_numbers.shape != (atoms,):
                raise ValueError("atomic numbers do not match batched positions")
            numbers = atomic_numbers.unsqueeze(0).expand(batch_size, -1)
        elif atomic_numbers.shape == (batch_size, atoms):
            numbers = atomic_numbers
        else:
            raise ValueError("atomic numbers must have shape [atoms] or [batch,atoms]")

        device = next(self.model.parameters()).device
        neural_dtype = module_floating_dtype(self.model)
        positions = positions_bohr.to(device=device, dtype=neural_dtype) * self.bohr_to_angstrom
        numbers = numbers.to(device=device, dtype=torch.long)
        if cell_bohr is None:
            displacement = positions[:, :, None, :] - positions[:, None, :, :]
            distinct_atoms = ~torch.eye(atoms, dtype=torch.bool, device=device).unsqueeze(0)
            # Avoid differentiating ``sqrt`` at the exactly-zero diagonal.  Those
            # entries are excluded from the graph, so assigning them an arbitrary
            # finite squared distance leaves every physical edge unchanged while
            # making forward-mode geometry derivatives well defined.
            squared_distance = displacement.square().sum(dim=-1)
            distance = torch.sqrt(
                squared_distance + (~distinct_atoms).to(squared_distance.dtype)
            )
            active = (
                (distance < self.cutoff_angstrom)
                & (distance > 1.0e-7)
                & distinct_atoms
            )
            static_edges = os.environ.get(
                "NAO_EQUIFORMER_STATIC_EDGE_TOPOLOGY", "0"
            ) == "1"
            topology_key = (batch_size, atoms, device.type, device.index)
            topology_cache = getattr(self, "_static_edge_topologies", None)
            if static_edges and topology_cache is not None and topology_key in topology_cache:
                frame, source, target = topology_cache[topology_key]
            else:
                frame, source, target = active.nonzero(as_tuple=True)
                if static_edges:
                    # Fixed-shape training buckets and MD trajectories own a
                    # neighbor supergraph.  Cache its device indices after the
                    # uncaptured preparation pass so CUDA graph replay updates
                    # only edge vectors, not data-dependent graph topology.
                    if topology_cache is None:
                        topology_cache = {}
                        self._static_edge_topologies = topology_cache
                    topology_cache[topology_key] = (
                        frame.detach(),
                        source.detach(),
                        target.detach(),
                    )
            offsets = frame * atoms
            edge_index = torch.stack((offsets + source, offsets + target))
            flat_positions = positions.reshape(batch_size * atoms, 3)
            edge_vector = flat_positions[edge_index[0]] - flat_positions[edge_index[1]]
        else:
            fixed_plan = self._fixed_periodic_cell_plan(
                cell_bohr,
                batch_size=batch_size,
                device=device,
                dtype=neural_dtype,
            )
            if fixed_plan is None:
                cell = (
                    cell_bohr.to(device=device, dtype=neural_dtype)
                    * self.bohr_to_angstrom
                )
                if cell.ndim == 2:
                    cell = cell.unsqueeze(0).expand(batch_size, -1, -1)
                if cell.shape != (batch_size, 3, 3):
                    raise ValueError(
                        "periodic cell must have shape [3,3] or [batch,3,3]"
                    )
                inverse_cell = torch.linalg.inv(cell)
                singular_minimum = float(
                    torch.linalg.svdvals(cell).min().detach()
                )
                extent = (
                    int(math.ceil(self.cutoff_angstrom / singular_minimum)) + 1
                )
                integer = torch.tensor(
                    list(
                        itertools.product(
                            range(-extent, extent + 1), repeat=3
                        )
                    ),
                    dtype=neural_dtype,
                    device=device,
                )
                fractional_lower = (integer.abs() - 1.0).clamp_min(0.0)
                keep = (
                    singular_minimum
                    * torch.linalg.vector_norm(fractional_lower, dim=-1)
                    < self.cutoff_angstrom
                )
                integer = integer[keep]
                translations = torch.einsum("ti,bij->btj", integer, cell)
            else:
                cell, inverse_cell, singular_minimum, translations = fixed_plan
            # MD coordinates need not remain in the primary cell.  Wrap them
            # before constructing the finite image supergraph so translating
            # any atom by a lattice vector cannot change its local features.
            positions = _wrap_positions_in_periodic_cell(
                positions,
                cell,
                inverse_cell=inverse_cell,
            )
            displacement = (
                positions[:, None, :, None, :]
                - positions[:, None, None, :, :]
                - translations[:, :, None, None, :]
            )
            distance = torch.linalg.vector_norm(displacement, dim=-1)
            active = (distance < self.cutoff_angstrom) & (distance > 1.0e-7)
            frame, image, source, target = active.nonzero(as_tuple=True)
            offsets = frame * atoms
            edge_index = torch.stack((offsets + source, offsets + target))
            edge_vector = displacement[frame, image, source, target]
        deterministic_order = self._deterministic_edge_order(edge_index)
        if deterministic_order is not None:
            edge_index = edge_index.index_select(1, deterministic_order)
            edge_vector = edge_vector.index_select(0, deterministic_order)
            frame = frame.index_select(0, deterministic_order)
            source = source.index_select(0, deterministic_order)
            target = target.index_select(0, deterministic_order)
        flat_positions = positions.reshape(batch_size * atoms, 3)
        flat_numbers = numbers.reshape(batch_size * atoms)
        edge_distance = torch.linalg.vector_norm(edge_vector, dim=-1)
        batch = torch.arange(batch_size, dtype=torch.long, device=device).repeat_interleave(atoms)

        capture_shared_preparation = self._capture_next_shared_preparation

        self.model.device = device
        self.model.dtype = neural_dtype
        if edge_index.shape[1] == 0:
            if capture_shared_preparation:
                self._captured_shared_preparation = EquiformerV3SharedPreparation(
                    batch_size=batch_size, atoms=atoms, flat_positions=flat_positions, flat_numbers=flat_numbers,
                    edge_index=edge_index, edge_vector=edge_vector, edge_distance=edge_distance, batch=batch,
                    frame=frame, source=source, target=target, cutoff_angstrom=self.cutoff_angstrom, device=device,
                    dtype=neural_dtype)
            return self._edgeless_features(flat_numbers, batch, batch_size, atoms, neural_dtype, return_edge_scalars)
        autocast_name = os.environ.get("NAO_EQUIFORMER_AUTOCAST_DTYPE", "fp32").lower()
        if autocast_name not in {"fp32", "bf16", "fp16"}:
            raise ValueError("NAO_EQUIFORMER_AUTOCAST_DTYPE must be fp32, bf16, or fp16")
        autocast_context = (
            nullcontext()
            if autocast_name == "fp32"
            else torch.autocast(
                device_type="cuda",
                dtype=(torch.bfloat16 if autocast_name == "bf16" else torch.float16),
            )
        )
        with self._saved_tensor_audit():
            with autocast_context:
                self._captured_edge_scalars = None
                with self._saved_tensor_audit_stage("edge_geometry"):
                    edge_features, envelope = self.model._forward_edge(
                        edge_distance,
                        edge_vector,
                    )
                    edge_features = edge_features.to(dtype=neural_dtype)
                    envelope = envelope.to(dtype=neural_dtype)
                with self._saved_tensor_audit_stage("embedding"):
                    values = self.model._forward_embedding(
                        flat_numbers,
                        edge_features,
                        edge_index,
                        envelope,
                    )
                with self._saved_tensor_audit_stage("block_norm"):
                    _, values = self.model._forward_blocks(
                        values,
                        flat_numbers[edge_index[0]],
                        flat_numbers[edge_index[1]],
                        edge_features,
                        edge_index,
                        envelope,
                        batch,
                    )
        if capture_shared_preparation:
            # Export only after the complete accepted feature evaluation has
            # launched.  Even allocating cache payloads before Equiformer's
            # scatter reductions can change their nondeterministic last-bit
            # order on CUDA and flip a discrete grid-frame representative.
            captured_preparation = EquiformerV3SharedPreparation(
                batch_size=batch_size,
                atoms=atoms,
                flat_positions=flat_positions,
                flat_numbers=flat_numbers,
                edge_index=edge_index,
                edge_vector=edge_vector,
                edge_distance=edge_distance,
                batch=batch,
                frame=frame,
                source=source,
                target=target,
                cutoff_angstrom=self.cutoff_angstrom,
                device=device,
                dtype=neural_dtype,
            )
            rotation = self.model.so3_rotation
            envelope_module = self.model.envelope_func
            distance_expansion = self.model.distance_expansion
            captured_preparation.edge_cache[
                (
                    "wigner",
                    int(rotation.lmax),
                    int(rotation.mmax),
                    bool(rotation.use_rotation_mask),
                    bool(getattr(rotation, "cartesian_wigner", False)),
                    autocast_name,
                )
            ] = (rotation.wigner, rotation.wigner_inv)
            captured_preparation.edge_cache[
                (
                    "radial",
                    int(distance_expansion.num_output),
                    float(distance_expansion.coeff),
                    float(
                        getattr(
                            envelope_module,
                            "cutoff",
                            self.cutoff_angstrom,
                        )
                    ),
                    int(getattr(envelope_module, "exponent", 0)),
                    autocast_name,
                )
            ] = (edge_features, envelope)
            self._captured_shared_preparation = captured_preparation
        expected = (self.l_max + 1) ** 2
        if values.shape[1] != expected:
            raise RuntimeError(
                f"official EquiformerV3 coefficient layout changed: {values.shape[1]} != {expected}"
            )
        values = values.reshape(batch_size, atoms, expected, -1)
        if not return_edge_scalars:
            return values

        # Store the learned penultimate attention-edge scalar in a dense
        # atom-pair layout.  The symmetric mean and directed absolute
        # difference retain all exchange-invariant information requested by
        # the pair head while guaranteeing E_AB == E_BA.
        native_edge = self._captured_edge_scalars
        if native_edge is None:
            raise RuntimeError("penultimate Equiformer edge scalar was not captured")
        if envelope is not None:
            native_edge = native_edge * envelope.reshape(
                envelope.shape[0], *([1] * (native_edge.ndim - 1))
            )
        native_edge = native_edge.reshape(native_edge.shape[0], -1)
        dense_index = (
            frame * (atoms * atoms) + source * atoms + target
        )
        if getattr(self, "sparse_edge_scalars", False):
            # O(edges) layout with the dense layout's values (large molecules: the dense [N, N, C] table is
            # O(N^2) memory and almost entirely zero).
            from model.pbe_operator.smooth_pair_features import SparseSymmetricEdgeFeatures
            keys, inverse = torch.unique(dense_index, sorted=True, return_inverse=True)
            sums = native_edge.new_zeros(len(keys), native_edge.shape[-1]).index_add(0, inverse, native_edge)
            weights = native_edge.new_zeros(len(keys)).index_add(
                0, inverse, self._edge_multiplicity_weights(edge_distance).to(native_edge))
            return values, SparseSymmetricEdgeFeatures(
                keys, sums / weights.clamp_min(1.0)[:, None], batch_size, atoms, self.edge_difference_smoothing)
        dense_edge = native_edge.new_zeros(
            batch_size * atoms * atoms,
            native_edge.shape[-1],
        )
        dense_edge = dense_edge.index_add(0, dense_index, native_edge)
        counts = native_edge.new_zeros(batch_size * atoms * atoms)
        counts.index_add_(
            0,
            dense_index,
            self._edge_multiplicity_weights(edge_distance).to(counts),
        )
        dense_edge = dense_edge / counts.clamp_min(1.0)[:, None]
        dense_edge = dense_edge.reshape(batch_size, atoms, atoms, -1)
        symmetric_edge = symmetric_pair_features(dense_edge, self.edge_difference_smoothing)
        return values, symmetric_edge

    def _flat_features_from_shared_preparation(
        self,
        preparation: EquiformerV3SharedPreparation,
        *,
        atomic_numbers: torch.Tensor,
        return_edge_scalars: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Evaluate this trunk from one exact shared geometric preparation.

        Atom labels deliberately remain an input of the consuming trunk.
        In pseudopotential calculations a grid template may expose effective
        ionic charges (for example O=6), while a separately trained learned-J
        encoder is keyed by true atomic numbers (O=8).  Edges, radial values
        and Wigner tensors are still exactly reusable, but propagating the
        producer's labels would silently change every consumer embedding.
        """

        device = next(self.model.parameters()).device
        neural_dtype = module_floating_dtype(self.model)
        if preparation.device != device or preparation.dtype != neural_dtype:
            raise ValueError(
                "shared Equiformer preparation has incompatible device/dtype"
            )
        if not math.isclose(
            preparation.cutoff_angstrom,
            self.cutoff_angstrom,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "shared Equiformer preparation requires identical cutoffs"
            )

        self.model.device = device
        self.model.dtype = neural_dtype
        autocast_name = os.environ.get(
            "NAO_EQUIFORMER_AUTOCAST_DTYPE", "fp32"
        ).lower()
        if autocast_name not in {"fp32", "bf16", "fp16"}:
            raise ValueError(
                "NAO_EQUIFORMER_AUTOCAST_DTYPE must be fp32, bf16, or fp16"
            )
        autocast_context = (
            nullcontext()
            if autocast_name == "fp32"
            else torch.autocast(
                device_type="cuda",
                dtype=(
                    torch.bfloat16 if autocast_name == "bf16" else torch.float16
                ),
            )
        )
        edge_distance = preparation.edge_distance
        edge_vector = preparation.edge_vector
        edge_index = preparation.edge_index
        numbers = torch.as_tensor(
            atomic_numbers,
            dtype=torch.long,
            device=device,
        )
        if numbers.ndim == 1:
            if numbers.shape != (preparation.atoms,):
                raise ValueError(
                    "shared Equiformer atomic numbers do not match atom count"
                )
            numbers = numbers.unsqueeze(0).expand(preparation.batch_size, -1)
        elif numbers.shape != (preparation.batch_size, preparation.atoms):
            raise ValueError(
                "shared Equiformer atomic numbers must have shape [atoms] "
                "or [batch,atoms]"
            )
        flat_numbers = numbers.reshape(
            preparation.batch_size * preparation.atoms
        )
        if edge_index.shape[1] == 0:
            return self._edgeless_features(
                flat_numbers, preparation.batch, preparation.batch_size, preparation.atoms, neural_dtype,
                return_edge_scalars)
        with self._saved_tensor_audit():
            with autocast_context:
                self._captured_edge_scalars = None
                if os.environ.get(
                    "NAO_EQUIFORMER_SHARED_GRAPH_ONLY", "0"
                ) == "1":
                    # Exact graph-reuse authority: consume the shared edge list
                    # while preserving the model's accepted `_forward_edge`
                    # evaluation order.  This is also useful for controllers
                    # whose discrete quotient representative is sensitive to
                    # last-bit feature changes.
                    with self._saved_tensor_audit_stage("edge_geometry"):
                        edge_features, envelope = self.model._forward_edge(
                            edge_distance, edge_vector
                        )
                        edge_features = edge_features.to(dtype=neural_dtype)
                        if envelope is not None:
                            envelope = envelope.to(dtype=neural_dtype)
                else:
                    rotation_key = (
                        "edge-rotation",
                        bool(not getattr(self.model, "direct_prediction", False)),
                        bool(getattr(self.model.so3_rotation, "cartesian_wigner", False)),
                        autocast_name,
                    )
                    rotation_entry = preparation.edge_cache.get(rotation_key)
                    if rotation_entry is None:
                        edge_rotation = self.model._init_edge_rot_mat(edge_vector)
                        preparation.edge_cache[rotation_key] = (edge_rotation,)
                    else:
                        (edge_rotation,) = rotation_entry

                    rotation = self.model.so3_rotation
                    wigner_key = (
                        "wigner",
                        int(rotation.lmax),
                        int(rotation.mmax),
                        bool(rotation.use_rotation_mask),
                        bool(getattr(rotation, "cartesian_wigner", False)),
                        autocast_name,
                    )
                    wigner_entry = preparation.edge_cache.get(wigner_key)
                    if wigner_entry is None:
                        rotation.set_wigner(edge_rotation)
                        preparation.edge_cache[wigner_key] = (
                            rotation.wigner,
                            rotation.wigner_inv,
                        )
                    else:
                        rotation.wigner, rotation.wigner_inv = wigner_entry

                    distance_expansion = self.model.distance_expansion
                    envelope_module = self.model.envelope_func
                    radial_key = (
                        "radial",
                        int(distance_expansion.num_output),
                        float(distance_expansion.coeff),
                        float(
                            getattr(
                                envelope_module, "cutoff", self.cutoff_angstrom
                            )
                        ),
                        int(getattr(envelope_module, "exponent", 0)),
                        autocast_name,
                    )
                    radial_entry = preparation.edge_cache.get(radial_key)
                    if radial_entry is None:
                        envelope = (
                            None
                            if envelope_module is None
                            else envelope_module(edge_distance)
                        )
                        edge_features = distance_expansion(edge_distance)
                        preparation.edge_cache[radial_key] = (
                            edge_features,
                            envelope,
                        )
                    else:
                        edge_features, envelope = radial_entry
                    edge_features = edge_features.to(dtype=neural_dtype)
                    if envelope is not None:
                        envelope = envelope.to(dtype=neural_dtype)

                with self._saved_tensor_audit_stage("embedding"):
                    values = self.model._forward_embedding(
                        flat_numbers,
                        edge_features,
                        edge_index,
                        envelope,
                    )
                with self._saved_tensor_audit_stage("block_norm"):
                    _, values = self.model._forward_blocks(
                        values,
                        flat_numbers[edge_index[0]],
                        flat_numbers[edge_index[1]],
                        edge_features,
                        edge_index,
                        envelope,
                        preparation.batch,
                    )

        expected = (self.l_max + 1) ** 2
        if values.shape[1] != expected:
            raise RuntimeError(
                "official EquiformerV3 coefficient layout changed: "
                f"{values.shape[1]} != {expected}"
            )
        values = values.reshape(
            preparation.batch_size,
            preparation.atoms,
            expected,
            -1,
        )
        if not return_edge_scalars:
            return values

        native_edge = self._captured_edge_scalars
        if native_edge is None:
            raise RuntimeError("penultimate Equiformer edge scalar was not captured")
        if envelope is not None:
            native_edge = native_edge * envelope.reshape(
                envelope.shape[0], *([1] * (native_edge.ndim - 1))
            )
        native_edge = native_edge.reshape(native_edge.shape[0], -1)
        atoms = preparation.atoms
        dense_edge = native_edge.new_zeros(
            preparation.batch_size * atoms * atoms,
            native_edge.shape[-1],
        )
        dense_index = (
            preparation.frame * (atoms * atoms)
            + preparation.source * atoms
            + preparation.target
        )
        dense_edge = dense_edge.index_add(0, dense_index, native_edge)
        counts = native_edge.new_zeros(preparation.batch_size * atoms * atoms)
        counts.index_add_(
            0,
            dense_index,
            self._edge_multiplicity_weights(edge_distance).to(counts),
        )
        dense_edge = dense_edge / counts.clamp_min(1.0)[:, None]
        dense_edge = dense_edge.reshape(
            preparation.batch_size, atoms, atoms, -1
        )
        return values, symmetric_pair_features(dense_edge, self.edge_difference_smoothing)

    @staticmethod
    def _unpack_hub_features(
        values: torch.Tensor,
        l_max: int,
    ) -> list[torch.Tensor]:
        return [
            values[
                ...,
                degree * degree : (degree + 1) ** 2,
                :,
            ]
            .transpose(-1, -2)
            .contiguous()
            for degree in range(l_max + 1)
        ]

    def hub_features(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell_bohr: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        if self._delegated_hub_features:
            values = self.model.hub_features(positions_bohr, atomic_numbers)
            if len(values) != len(self.feature_widths):
                raise RuntimeError("EquiformerV3 hub degree count changed")
            return list(values)
        values = self._flat_features_batch(
            positions_bohr.unsqueeze(0), atomic_numbers, cell_bohr=cell_bohr
        ).squeeze(0)
        return self._unpack_hub_features(values, self.l_max)

    def hub_features_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell_bohr: torch.Tensor | None = None,
        shared_preparation: EquiformerV3SharedPreparation | None = None,
    ) -> list[torch.Tensor]:
        if self._delegated_hub_features:
            if shared_preparation is not None:
                raise TypeError(
                    "delegated Equiformer cannot consume native shared preparation"
                )
            method = getattr(self.model, "hub_features_batch", None)
            if method is None:
                by_frame = [
                    self.model.hub_features(frame, atomic_numbers) for frame in positions_bohr
                ]
                return [
                    torch.stack([values[degree] for values in by_frame], dim=0)
                    for degree in range(self.l_max + 1)
                ]
            return list(method(positions_bohr, atomic_numbers))
        values = self._flat_features_batch(
            positions_bohr,
            atomic_numbers,
            cell_bohr=cell_bohr,
            shared_preparation=shared_preparation,
        )
        features = self._unpack_hub_features(values, self.l_max)
        if self._capture_next_shared_preparation:
            if self._captured_hub_features is not None:
                raise RuntimeError(
                    "one Equiformer preparation capture observed multiple "
                    "feature evaluations"
                )
            # Every accepted grid readout consumes hub irreps out of place.
            # Preserve the actual trunk tensors rather than cloning the full
            # irrep payload: the grid, frozen J head and basis head can share
            # both storage and the same differentiable producer.  An in-place
            # readout would already violate autograd's saved-tensor contract
            # and is therefore not a supported consumer here.
            self._captured_hub_features = features
        return features

    def begin_shared_preparation_capture(self) -> None:
        """Capture the next ordinary feature call made by an owning head.

        This lets a grid controller remain the numerical authority while a
        sibling frozen trunk reuses the exact graph preparation.  In
        particular, it avoids bypassing the grid controller with a separately
        allocated feature tensor, which can select another valid SO(3)/O
        representative at a discrete eigenline tie.
        """

        if self._delegated_hub_features:
            raise TypeError(
                "delegated Equiformer cannot export native shared preparation"
            )
        if self._capture_next_shared_preparation:
            raise RuntimeError("nested Equiformer preparation capture is invalid")
        self._captured_shared_preparation = None
        self._captured_hub_features = None
        self._capture_next_shared_preparation = True

    def finish_shared_preparation_capture(
        self,
    ) -> tuple[list[torch.Tensor], EquiformerV3SharedPreparation]:
        """Finish :meth:`begin_shared_preparation_capture`."""

        if not self._capture_next_shared_preparation:
            raise RuntimeError("no Equiformer preparation capture is active")
        self._capture_next_shared_preparation = False
        preparation = self._captured_shared_preparation
        features = self._captured_hub_features
        self._captured_shared_preparation = None
        self._captured_hub_features = None
        if preparation is None or features is None:
            raise RuntimeError("accepted Equiformer path did not export preparation")
        return features, preparation

    def cancel_shared_preparation_capture(self) -> None:
        """Clear a capture after an exception in the owning controller."""

        self._capture_next_shared_preparation = False
        self._captured_shared_preparation = None
        self._captured_hub_features = None

    def hub_features_and_preparation_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell_bohr: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], EquiformerV3SharedPreparation]:
        """Run the accepted feature path and export its exact edge payload.

        Unlike :meth:`prepare_shared_batch`, this entry point never asks the
        grid to consume a separately reconstructed graph.  The first trunk is
        therefore the bitwise authority; subsequent compatible trunks reuse
        its neighbor list, radial basis, edge rotation and, when l/m contracts
        match, its Wigner tensors.
        """

        self.begin_shared_preparation_capture()
        try:
            self.hub_features_batch(
                positions_bohr,
                atomic_numbers,
                cell_bohr=cell_bohr,
            )
        except Exception:
            self.cancel_shared_preparation_capture()
            raise
        return self.finish_shared_preparation_capture()

    def hub_features_and_edges_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
        *,
        cell_bohr: torch.Tensor | None = None,
        shared_preparation: EquiformerV3SharedPreparation | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Evaluate one native batch and retain its symmetric edge scalars.

        This is the production shared-encoder entry point for coupled grid/J
        training.  It performs one Equiformer forward, whereas independently
        calling the two task branches would retain two identical high-order
        geometry graphs.
        """

        if self._delegated_hub_features:
            if shared_preparation is not None:
                raise TypeError(
                    "delegated Equiformer cannot consume native shared preparation"
                )
            method = getattr(self.model, "hub_features_and_edges_batch", None)
            if method is None:
                raise RuntimeError(
                    "the delegated Equiformer does not expose native edge scalars"
                )
            features, edges = method(positions_bohr, atomic_numbers)
            return list(features), edges
        values, edges = self._flat_features_batch(
            positions_bohr,
            atomic_numbers,
            cell_bohr=cell_bohr,
            return_edge_scalars=True,
            shared_preparation=shared_preparation,
        )
        return self._unpack_hub_features(values, self.l_max), edges


class _DirectOnlyHubAdapter(nn.Module):
    """Zero-cost placeholder for declared direct-spoke representation oracles."""

    def __init__(self, feature_widths: tuple[int, ...]) -> None:
        super().__init__()
        self.feature_widths = tuple(feature_widths)
        self.l_max = len(self.feature_widths) - 1
        self.feature_irreps = o3.Irreps(
            [
                (width, (degree, 1 if degree % 2 == 0 else -1))
                for degree, width in enumerate(self.feature_widths)
            ]
        )

    def hub_features(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[torch.Tensor]:
        del positions_bohr, atomic_numbers
        raise RuntimeError("direct spoke oracles do not evaluate a backbone")


class HubSpokeTensorProductHead(nn.Module):
    """Channel-conditioned full TP-up contraction evaluated on spokes."""

    def __init__(
        self,
        template: ClassicalGridTemplate | Any,
        *,
        feature_widths: tuple[int, ...],
        l_max: int,
        slot_embedding_channels: int,
        hidden_channels: int,
        elements: tuple[int, ...],
        normalize_equivariant_features: bool,
        enable_isotropic: bool,
        field_scale: float,
        protected_core_shells: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.feature_widths = tuple(feature_widths)
        self.l_max = int(l_max)
        self.elements = tuple(elements)
        self.slot_embedding_channels = int(slot_embedding_channels)
        self.normalize_equivariant_features = bool(normalize_equivariant_features)
        # irrep normalization of the spoke features (_irrep_normalization_scale); historical clamp at 1e-6
        self.normalization_mode = "clamp"
        self.normalization_floor = 1.0e-6
        self.enable_isotropic = bool(enable_isotropic)
        self.field_scale = float(field_scale)
        if len(protected_core_shells) != len(elements):
            raise ValueError("protected shell counts must match elements")

        element_indices = _element_indices(template.atomic_numbers, self.elements)
        element_count = len(self.elements)
        slot_counts = torch.zeros(element_count, dtype=torch.long)
        for element in range(element_count):
            atoms = torch.nonzero(element_indices == element).flatten()
            if not len(atoms):
                continue
            counts = [int((template.block_atoms == int(atom)).sum()) for atom in atoms]
            if len(set(counts)) != 1:
                raise ValueError("same-element atoms have different radial slot counts")
            slot_counts[element] = counts[0]
        maximum_slots = int(slot_counts.max().item())
        self.register_buffer("slot_counts", slot_counts)
        self.slot_embedding = nn.Parameter(
            torch.empty(
                element_count,
                maximum_slots,
                slot_embedding_channels,
                dtype=torch.float32,
            )
        )
        nn.init.normal_(self.slot_embedding, std=0.1)

        resolutions = torch.unique(template.block_sizes.long()).sort().values
        self.register_buffer("resolution_values", resolutions)
        resolution_ids = (
            (template.block_sizes.long()[:, None] == resolutions[None])
            .to(torch.long)
            .argmax(dim=-1)
        )
        self.register_buffer("block_resolution_ids", resolution_ids)
        self.resolution_mask = ResolutionAwareAngularMask(resolutions, self.l_max)

        block_elements = element_indices[template.block_atoms]
        self.register_buffer("block_elements", block_elements)
        self.register_buffer("block_slots", template.block_shells.long())
        protected = torch.as_tensor(
            protected_core_shells,
            dtype=torch.long,
            device=self.block_slots.device,
        )
        self.register_buffer(
            "anisotropic_block_mask",
            self.block_slots >= protected[self.block_elements],
        )
        self.register_buffer("block_xi", template.block_shell_fraction.float())

        scalar_width = self.feature_widths[0]
        self.scalar_norm = nn.LayerNorm(scalar_width).float()
        context_width = scalar_width + slot_embedding_channels + 1
        self.isotropic_head = nn.Sequential(
            nn.Linear(context_width, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 1),
        ).float()
        self.weight_generators = nn.ModuleDict(
            {
                str(degree): nn.Sequential(
                    nn.Linear(context_width, hidden_channels),
                    nn.SiLU(),
                    nn.Linear(
                        hidden_channels,
                        self.feature_widths[degree],
                    ),
                ).float()
                for degree in range(1, self.l_max + 1)
            }
        )
        nn.init.zeros_(self.isotropic_head[-1].weight)
        nn.init.zeros_(self.isotropic_head[-1].bias)
        for generator in self.weight_generators.values():
            nn.init.zeros_(generator[-1].weight)
            nn.init.zeros_(generator[-1].bias)
        self.register_buffer("active_l_max", torch.tensor(self.l_max, dtype=torch.long))
        # Inference-only attribution mask.  It is deliberately non-persistent
        # so adding the sector-zero audit does not change checkpoint schemas or
        # invalidate already trained hub-and-spoke models.
        self.register_buffer(
            "degree_mask",
            torch.ones(self.l_max + 1, dtype=torch.bool),
            persistent=False,
        )
        # CUDA graph capture cannot execute the device-to-host scalar reads
        # used by the attribution controls below.  Production inference can
        # explicitly snapshot those controls as immutable Python values after
        # loading a checkpoint.  Training retains the ordinary tensor-backed
        # controls so setters and state-dict restores remain authoritative.
        self._static_active_l_max: int | None = None
        self._static_degree_mask: tuple[bool, ...] | None = None

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Fold a legacy constant resolution embedding into MLP biases.

        The former Lebedev-50 head concatenated one learned resolution vector
        after the scalar and radial-slot context.  Since every block used the
        same angular rule, that vector was constant and its contribution is
        exactly a first-layer bias shift.  Multi-resolution legacy heads are
        rejected because their embeddings cannot be represented by one bias.
        """

        embedding_key = f"{prefix}resolution_embedding.weight"
        if embedding_key in state_dict:
            embedding = state_dict[embedding_key]
            resolution_key = f"{prefix}resolution_values"
            resolutions = state_dict.get(resolution_key)
            if embedding.ndim != 2 or len(embedding) != 1:
                error_msgs.append(
                    f"{embedding_key} can only be migrated when it contains "
                    "one fixed angular resolution"
                )
            elif resolutions is not None and resolutions.numel() != 1:
                error_msgs.append(
                    f"{resolution_key} can only be migrated when it contains "
                    "one fixed angular resolution"
                )
            else:
                value = embedding[0]
                offset = self.feature_widths[0] + self.slot_embedding_channels
                layer_names = ["isotropic_head.0"] + [
                    f"weight_generators.{degree}.0" for degree in range(1, self.l_max + 1)
                ]
                for layer_name in layer_names:
                    weight_key = f"{prefix}{layer_name}.weight"
                    bias_key = f"{prefix}{layer_name}.bias"
                    weight = state_dict[weight_key]
                    bias = state_dict[bias_key]
                    channels = int(value.numel())
                    expected = self.feature_widths[0] + self.slot_embedding_channels + channels + 1
                    if weight.shape[1] != expected:
                        error_msgs.append(
                            f"cannot fold {embedding_key} into {weight_key}: "
                            f"expected input width {expected}, got "
                            f"{weight.shape[1]}"
                        )
                        continue
                    state_dict[weight_key] = torch.cat(
                        (
                            weight[:, :offset],
                            weight[:, offset + channels :],
                        ),
                        dim=1,
                    )
                    state_dict[bias_key] = bias + weight[:, offset : offset + channels] @ value.to(
                        weight
                    )
                state_dict.pop(embedding_key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def set_active_degree(self, degree: int) -> None:
        if degree < 0 or degree > self.l_max:
            raise ValueError(f"active hub degree {degree} is outside 0..{self.l_max}")
        self.active_l_max.fill_(int(degree))
        if self._static_active_l_max is not None:
            self._static_active_l_max = int(degree)

    def set_degree_mask(self, enabled_degrees: tuple[int, ...] | list[int] | None) -> None:
        """Enable only selected angular sectors for attribution.

        ``None`` restores every configured sector.  This changes only the
        spoke decoder at inference; the exact radial pushforward Jacobian and
        both quadrature measures remain active.
        """

        if enabled_degrees is None:
            self.degree_mask.fill_(True)
            if self._static_degree_mask is not None:
                self._static_degree_mask = tuple(True for _ in range(self.l_max + 1))
            return
        selected = {int(value) for value in enabled_degrees}
        if any(value < 0 or value > self.l_max for value in selected):
            raise ValueError(f"hub degrees must lie in 0..{self.l_max}: {selected}")
        self.degree_mask.zero_()
        if selected:
            indices = torch.as_tensor(
                sorted(selected),
                dtype=torch.long,
                device=self.degree_mask.device,
            )
            self.degree_mask[indices] = True
        if self._static_degree_mask is not None:
            self._static_degree_mask = tuple(degree in selected for degree in range(self.l_max + 1))

    def set_capture_static_controls(self, enabled: bool = True) -> None:
        """Snapshot inference attribution controls for CUDA graph capture."""

        if enabled:
            self._static_active_l_max = int(self.active_l_max.detach().cpu())
            mask = self.degree_mask.detach().cpu().tolist()
            self._static_degree_mask = tuple(bool(value) for value in mask)
        else:
            self._static_active_l_max = None
            self._static_degree_mask = None

    def _control_values(self) -> tuple[int, tuple[bool, ...] | None]:
        if self._static_active_l_max is not None:
            return self._static_active_l_max, self._static_degree_mask
        return int(self.active_l_max.item()), None

    def _context(self, features: list[torch.Tensor]) -> torch.Tensor:
        scalar = self.scalar_norm(features[0].squeeze(-1).to(self.scalar_norm.weight.dtype))
        slot = self.slot_embedding[self.block_elements, self.block_slots]
        return torch.cat(
            (
                scalar[self._block_atoms],
                slot,
                self.block_xi[:, None],
            ),
            dim=-1,
        )

    def _context_batch(self, features: list[torch.Tensor]) -> torch.Tensor:
        scalar = self.scalar_norm(features[0].squeeze(-1).to(self.scalar_norm.weight.dtype))
        batch = scalar.shape[0]
        slot = (
            self.slot_embedding[self.block_elements, self.block_slots]
            .unsqueeze(0)
            .expand(batch, -1, -1)
        )
        xi = self.block_xi[None, :, None].expand(batch, -1, -1)
        return torch.cat(
            (
                scalar[:, self._block_atoms],
                slot,
                xi,
            ),
            dim=-1,
        )

    def bind_template(self, template: ClassicalGridTemplate | Any) -> None:
        """Bind atom ownership without duplicating the complete template."""

        value = template.block_atoms.long()
        if hasattr(self, "_block_atoms"):
            if not torch.equal(self._block_atoms, value):
                raise ValueError("hub head template atom ownership changed")
            return
        self.register_buffer("_block_atoms", value)

    def forward(
        self,
        features: list[torch.Tensor],
        point_directions: torch.Tensor,
        point_atoms: torch.Tensor,
        evaluation_points: torch.Tensor,
        evaluation_blocks: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not hasattr(self, "_block_atoms"):
            raise RuntimeError("hub head has not been bound to a template")
        if len(features) != self.l_max + 1:
            raise ValueError("hub feature degrees do not match decoder")
        context = self._context(features)
        # Directions are physical FP64 inputs, but spherical harmonics and
        # the TP-up decoder belong to the true-FP32 neural graph.
        point_directions = point_directions.to(dtype=context.dtype)
        active, static_degree_mask = self._control_values()
        mask = self.resolution_mask(self.block_resolution_ids)

        isotropic = self.isotropic_head(context).squeeze(-1)
        isotropic_enabled = (
            bool(self.degree_mask[0]) if static_degree_mask is None else static_degree_mask[0]
        )
        if not self.enable_isotropic or active < 0 or not isotropic_enabled:
            isotropic = torch.zeros_like(isotropic)
        outputs = [isotropic[evaluation_blocks]]
        feature_rms = [features[0].square().mean().sqrt().to(point_directions)]
        weight_rms = [isotropic.square().mean().sqrt()]
        inactive = [isotropic.reshape(-1)[0] * 0 + float(not self.enable_isotropic)]

        if self.l_max:
            harmonics = _forward_ad_spherical_harmonics(self.l_max, point_directions).to(
                point_directions
            )
        offset = 0
        for degree in range(1, self.l_max + 1):
            width = 2 * degree + 1
            harmonic = harmonics[..., offset : offset + width]
            offset += width
            equivariant = features[degree]
            feature_rms.append(equivariant.square().mean().sqrt().to(point_directions))
            if self.normalize_equivariant_features:
                scale = _irrep_normalization_scale(equivariant, (1, 2), self.normalization_floor,
                                                   self.normalization_mode)
                equivariant = equivariant / scale
            point_projection = torch.einsum(
                "pcm,pm->pc",
                equivariant[point_atoms].to(point_directions),
                harmonic,
            ) / math.sqrt(float(width))
            generated = self.weight_generators[str(degree)](context)
            generated = generated.to(point_directions)
            degree_enabled = (
                self.degree_mask[degree]
                if static_degree_mask is None
                else static_degree_mask[degree]
            )
            enabled = (mask[:, degree] & (degree <= active) & degree_enabled).to(generated.dtype)
            enabled = enabled * self.anisotropic_block_mask.to(dtype=generated.dtype)
            generated = generated * enabled[:, None]
            row = (point_projection[evaluation_points] * generated[evaluation_blocks]).sum(
                dim=-1
            ) / math.sqrt(float(self.feature_widths[degree]))
            outputs.append(row)
            weight_rms.append(generated.square().mean().sqrt())
            inactive.append((generated.abs().amax(dim=-1) <= 1.0e-14).to(generated.dtype).mean())
        by_l = self.field_scale * torch.stack(outputs)
        return by_l.sum(dim=0), {
            "spoke_outputs_by_l": by_l,
            "hub_feature_rms_by_l": torch.stack(feature_rms),
            "tp_weight_rms_by_l": torch.stack(weight_rms),
            "inactive_tp_fraction_by_l": torch.stack(inactive),
            "active_l_max": self.active_l_max.to(point_directions),
            "resolution_allowed_l": self.resolution_mask.allowed_l.to(point_directions),
        }

    def forward_batch(
        self,
        features: list[torch.Tensor],
        point_directions: torch.Tensor,
        point_atoms: torch.Tensor,
        evaluation_points: torch.Tensor,
        evaluation_blocks: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Vectorized counterpart of :meth:`forward` for fixed topology."""

        if not hasattr(self, "_block_atoms"):
            raise RuntimeError("hub head has not been bound to a template")
        if len(features) != self.l_max + 1:
            raise ValueError("hub feature degrees do not match decoder")
        if features[0].ndim != 4:
            raise ValueError("batched hub features must have shape [batch,atoms,channels,m]")
        context = self._context_batch(features)
        point_directions = point_directions.to(dtype=context.dtype)
        active, static_degree_mask = self._control_values()
        mask = self.resolution_mask(self.block_resolution_ids)

        isotropic = self.isotropic_head(context).squeeze(-1)
        isotropic_enabled = (
            bool(self.degree_mask[0]) if static_degree_mask is None else static_degree_mask[0]
        )
        if not self.enable_isotropic or active < 0 or not isotropic_enabled:
            isotropic = torch.zeros_like(isotropic)
        outputs = [isotropic[:, evaluation_blocks]]
        feature_rms = [features[0].square().mean().sqrt().to(point_directions)]
        weight_rms = [isotropic.square().mean().sqrt()]
        inactive = [isotropic.reshape(-1)[0] * 0 + float(not self.enable_isotropic)]

        if self.l_max:
            harmonics = _forward_ad_spherical_harmonics(self.l_max, point_directions).to(
                point_directions
            )
        spoke_source_features = []
        for degree in range(1, self.l_max + 1):
            equivariant = features[degree]
            if self.normalize_equivariant_features:
                scale = _irrep_normalization_scale(equivariant, (2, 3), self.normalization_floor,
                                                   self.normalization_mode)
                equivariant = equivariant / scale
            spoke_source_features.append(equivariant)
        packed_point_features = None
        if self.l_max and os.environ.get("NAO_PACKED_IRREP_SPOKE_GATHER", "0") == "1":
            packed_widths = [
                int(value.shape[-2] * value.shape[-1]) for value in spoke_source_features
            ]
            packed_atoms = torch.cat([value.flatten(-2) for value in spoke_source_features], dim=-1)
            packed_points = packed_atoms.index_select(1, point_atoms)
            packed_point_features = tuple(
                value.reshape(
                    *value.shape[:-1],
                    self.feature_widths[degree],
                    2 * degree + 1,
                )
                for degree, value in enumerate(packed_points.split(packed_widths, dim=-1), start=1)
            )
        offset = 0
        for degree in range(1, self.l_max + 1):
            width = 2 * degree + 1
            harmonic = harmonics[..., offset : offset + width]
            offset += width
            equivariant = spoke_source_features[degree - 1]
            feature_rms.append(features[degree].square().mean().sqrt().to(point_directions))
            point_equivariant = (
                _atom_to_point_irrep_gather(equivariant, point_atoms)
                if packed_point_features is None
                else packed_point_features[degree - 1]
            )
            if harmonic.ndim == 2:
                point_projection = torch.einsum(
                    "bpcm,pm->bpc",
                    point_equivariant.to(point_directions),
                    harmonic,
                )
            elif harmonic.ndim == 3:
                point_projection = torch.einsum(
                    "bpcm,bpm->bpc",
                    point_equivariant.to(point_directions),
                    harmonic,
                )
            else:
                raise ValueError(
                    "batched point directions must have shape [points,3] or [batch,points,3]"
                )
            point_projection = point_projection / math.sqrt(float(width))
            generated = self.weight_generators[str(degree)](context)
            generated = generated.to(point_directions)
            degree_enabled = (
                self.degree_mask[degree]
                if static_degree_mask is None
                else static_degree_mask[degree]
            )
            enabled = (mask[:, degree] & (degree <= active) & degree_enabled).to(generated.dtype)
            enabled = enabled * self.anisotropic_block_mask.to(dtype=generated.dtype)
            generated = generated * enabled[None, :, None]
            row = (point_projection[:, evaluation_points] * generated[:, evaluation_blocks]).sum(
                dim=-1
            ) / math.sqrt(float(self.feature_widths[degree]))
            outputs.append(row)
            weight_rms.append(generated.square().mean().sqrt())
            inactive.append((generated.abs().amax(dim=-1) <= 1.0e-14).to(generated.dtype).mean())
        by_l = self.field_scale * torch.stack(outputs)
        return by_l.sum(dim=0), {
            "spoke_outputs_by_l": by_l,
            "hub_feature_rms_by_l": torch.stack(feature_rms),
            "tp_weight_rms_by_l": torch.stack(weight_rms),
            "inactive_tp_fraction_by_l": torch.stack(inactive),
            "active_l_max": self.active_l_max.to(point_directions),
            "resolution_allowed_l": self.resolution_mask.allowed_l.to(point_directions),
        }


class DirectCDFSpokeHead(nn.Module):
    """Predict the actual RQS parameters once per atom--Lebedev spoke.

    Unlike :class:`HubSpokeTensorProductHead`, this decoder has no radial-slot
    embedding or normalized shell coordinate.  Its output dimension is the
    physical chart dimension ``1 + B + (B + 1)`` and is independent of the
    number of radial quadrature nodes used to sample that chart.
    """

    def __init__(
        self,
        template: ClassicalGridTemplate | Any,
        *,
        feature_widths: tuple[int, ...],
        l_max: int,
        element_embedding_channels: int,
        hidden_channels: int,
        elements: tuple[int, ...],
        bins: int,
        normalize_equivariant_features: bool,
        field_scale: float,
    ) -> None:
        super().__init__()
        self.feature_widths = tuple(feature_widths)
        self.l_max = int(l_max)
        self.elements = tuple(elements)
        self.bins = int(bins)
        self.parameter_count = 2 * self.bins + 2
        self.normalize_equivariant_features = bool(normalize_equivariant_features)
        # Preserve the historical value by default; expose a diagnostic floor
        # for vanishing irreps at locally symmetric QM9 geometries.
        self.normalization_floor = 1.0e-6
        self.normalization_mode = "clamp"
        self.field_scale = float(field_scale)
        atom_elements = _element_indices(template.atomic_numbers, self.elements)
        self.register_buffer("atom_elements", atom_elements)
        self.element_embedding = nn.Parameter(
            torch.empty(len(elements), element_embedding_channels, dtype=torch.float32)
        )
        nn.init.normal_(self.element_embedding, std=0.1)
        self.scalar_norm = nn.LayerNorm(feature_widths[0]).float()
        context_width = feature_widths[0] + element_embedding_channels
        self.isotropic_head = nn.Sequential(
            nn.Linear(context_width, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, self.parameter_count),
        ).float()
        self.weight_generators = nn.ModuleDict(
            {
                str(degree): nn.Sequential(
                    nn.Linear(context_width, hidden_channels),
                    nn.SiLU(),
                    nn.Linear(
                        hidden_channels,
                        self.parameter_count * feature_widths[degree],
                    ),
                ).float()
                for degree in range(1, self.l_max + 1)
            }
        )
        nn.init.zeros_(self.isotropic_head[-1].weight)
        nn.init.zeros_(self.isotropic_head[-1].bias)
        for generator in self.weight_generators.values():
            nn.init.zeros_(generator[-1].weight)
            nn.init.zeros_(generator[-1].bias)
        self.register_buffer("active_l_max", torch.tensor(self.l_max, dtype=torch.long))
        self.register_buffer(
            "degree_mask",
            torch.ones(self.l_max + 1, dtype=torch.bool),
            persistent=False,
        )

    def set_active_degree(self, degree: int) -> None:
        if degree < 0 or degree > self.l_max:
            raise ValueError(f"active CDF degree {degree} is outside 0..{self.l_max}")
        self.active_l_max.fill_(int(degree))

    def set_degree_mask(self, enabled_degrees: tuple[int, ...] | list[int] | None) -> None:
        if enabled_degrees is None:
            self.degree_mask.fill_(True)
            return
        selected = {int(value) for value in enabled_degrees}
        if any(value < 0 or value > self.l_max for value in selected):
            raise ValueError(f"CDF degrees must lie in 0..{self.l_max}")
        self.degree_mask.zero_()
        if selected:
            self.degree_mask[
                torch.as_tensor(
                    sorted(selected),
                    dtype=torch.long,
                    device=self.degree_mask.device,
                )
            ] = True

    def set_capture_static_controls(self, enabled: bool = True) -> None:
        # The direct decoder has no Python-side capture controls; this method
        # keeps the public controller attribution contract uniform.
        del enabled

    def _context(self, scalar_features: torch.Tensor) -> torch.Tensor:
        scalar = self.scalar_norm(scalar_features.squeeze(-1).to(self.scalar_norm.weight.dtype))
        element = self.element_embedding[self.atom_elements]
        if scalar.ndim == 2:
            return torch.cat((scalar, element), dim=-1)
        return torch.cat(
            (scalar, element.unsqueeze(0).expand(scalar.shape[0], -1, -1)),
            dim=-1,
        )

    def _active_degree(self):
        """Host copy of active_l_max (a device buffer; MLES_HEAD_HOST_CONTROLS=0 reads it back every call), refreshed
        whenever the buffer changes: the same value without one host synchronization per head call."""
        value = self.active_l_max
        if os.environ.get("MLES_HEAD_HOST_CONTROLS", "1") == "0":
            return int(value.item())
        key = (value.data_ptr(), value._version)
        cached = self.__dict__.get("_active_l_max_host")
        if cached is None or cached[0] != key:
            cached = (key, int(value.detach().cpu()))
            self.__dict__["_active_l_max_host"] = cached
        return cached[1]

    def _degree_enabled(self, degree):
        """Host copy of the degree mask (a device buffer: reading it per degree and chunk synchronized the device);
        refreshed whenever the buffer changes."""
        mask = self.degree_mask
        key = (mask.data_ptr(), mask._version)
        cached = self.__dict__.get("_degree_mask_host")
        if cached is None or cached[0] != key:
            cached = (key, [bool(v) for v in mask.detach().cpu().tolist()])
            self.__dict__["_degree_mask_host"] = cached
        return cached[1][degree]

    def _forward_batch(
        self,
        features: list[torch.Tensor],
        spoke_directions: torch.Tensor,
        spoke_atoms: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if len(features) != self.l_max + 1 or features[0].ndim != 4:
            raise ValueError("direct CDF features must be batched by degree")
        context = self._context(features[0])
        directions = spoke_directions.to(dtype=context.dtype)
        if directions.ndim not in {2, 3} or directions.shape[-1] != 3:
            raise ValueError("spoke directions have an invalid shape")
        active = self._active_degree()
        isotropic = self.isotropic_head(context)[:, spoke_atoms]
        if active < 0 or not self._degree_enabled(0):
            isotropic = torch.zeros_like(isotropic)
        rows = [isotropic]
        feature_rms = [features[0].square().mean().sqrt().to(directions)]
        weight_rms = [isotropic.square().mean().sqrt()]
        inactive = [(isotropic.abs().amax(dim=-1) <= 1.0e-14).to(isotropic.dtype).mean()]
        harmonics = _forward_ad_spherical_harmonics(self.l_max, directions) if self.l_max else None
        # Advanced indexing each irrep independently creates one large
        # index-put transpose per degree (and repeats it in the first jet).
        # Pack the fixed l=1..lmax layout once and gather every spoke in one
        # operation.  Splits are views, so the mathematical graph is exactly
        # the same while its frame/atom segmented transpose is shared.
        spoke_source_features = []
        for degree in range(1, self.l_max + 1):
            equivariant = features[degree]
            if self.normalize_equivariant_features:
                scale = _irrep_normalization_scale(equivariant, (2, 3), self.normalization_floor,
                                                   self.normalization_mode)
                equivariant = equivariant / scale
            spoke_source_features.append(equivariant)
        packed_spoke_features = None
        if self.l_max and os.environ.get("NAO_PACKED_IRREP_SPOKE_GATHER", "0") == "1":
            packed_widths = [
                int(value.shape[-2] * value.shape[-1]) for value in spoke_source_features
            ]
            packed_atoms = torch.cat([value.flatten(-2) for value in spoke_source_features], dim=-1)
            packed_spokes = packed_atoms.index_select(1, spoke_atoms)
            packed_spoke_features = tuple(
                value.reshape(
                    *value.shape[:-1],
                    self.feature_widths[degree],
                    2 * degree + 1,
                )
                for degree, value in enumerate(packed_spokes.split(packed_widths, dim=-1), start=1)
            )
        offset = 0
        for degree in range(1, self.l_max + 1):
            width = 2 * degree + 1
            assert harmonics is not None
            harmonic = harmonics[..., offset : offset + width].to(directions)
            offset += width
            equivariant = spoke_source_features[degree - 1]
            feature_rms.append(features[degree].square().mean().sqrt().to(directions))
            spoke_equivariant = (
                _atom_to_point_irrep_gather(equivariant, spoke_atoms)
                if packed_spoke_features is None
                else packed_spoke_features[degree - 1]
            )
            if harmonic.ndim == 2:
                projected = torch.einsum(
                    "bscm,sm->bsc",
                    spoke_equivariant.to(directions),
                    harmonic,
                )
            else:
                projected = torch.einsum(
                    "bscm,bsm->bsc",
                    spoke_equivariant.to(directions),
                    harmonic,
                )
            projected = projected / math.sqrt(float(width))
            generated = self.weight_generators[str(degree)](context)
            generated = generated.reshape(
                *generated.shape[:-1],
                self.parameter_count,
                self.feature_widths[degree],
            )
            generated = generated[:, spoke_atoms].to(directions)
            enabled = degree <= active and self._degree_enabled(degree)
            if not enabled:
                generated = torch.zeros_like(generated)
            row = torch.einsum("bsc,bspc->bsp", projected, generated) / math.sqrt(
                float(self.feature_widths[degree])
            )
            rows.append(row)
            weight_rms.append(generated.square().mean().sqrt())
            inactive.append(
                (generated.abs().amax(dim=(-2, -1)) <= 1.0e-14).to(generated.dtype).mean()
            )
        by_l = self.field_scale * torch.stack(rows)
        return by_l.sum(dim=0), {
            "spoke_outputs_by_l": by_l,
            "hub_feature_rms_by_l": torch.stack(feature_rms),
            "tp_weight_rms_by_l": torch.stack(weight_rms),
            "inactive_tp_fraction_by_l": torch.stack(inactive),
            "active_l_max": self.active_l_max.to(directions),
            "resolution_allowed_l": torch.full(
                (self.l_max + 1,),
                self.l_max,
                dtype=directions.dtype,
                device=directions.device,
            ),
        }

    def forward_batch(
        self,
        features: list[torch.Tensor],
        spoke_directions: torch.Tensor,
        spoke_atoms: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self._forward_batch(features, spoke_directions, spoke_atoms)

    def forward(
        self,
        features: list[torch.Tensor],
        spoke_directions: torch.Tensor,
        spoke_atoms: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batched = [value.unsqueeze(0) for value in features]
        output, diagnostics = self._forward_batch(batched, spoke_directions, spoke_atoms)
        return output.squeeze(0), diagnostics


class PositiveSpokeRadialMap(nn.Module):
    """Exact positive radial increments and pushforward Jacobian."""

    def __init__(
        self,
        template: ClassicalGridTemplate | Any,
        *,
        mode: HubSpokeRadialMode,
        residual_log_scale: float,
        elements: tuple[int, ...],
        base_trainable: bool,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.residual_log_scale = float(residual_log_scale)
        self.elements = tuple(elements)
        radius = torch.linalg.vector_norm(template.offsets, dim=-1)
        block_radius = _segment_sum(
            radius,
            template.point_blocks,
            len(template.block_atoms),
        ) / template.block_sizes.clamp_min(1.0)
        increments = torch.empty_like(block_radius)
        delta_xi = torch.empty_like(block_radius)
        for atom in range(len(template.atomic_numbers)):
            blocks = torch.nonzero(template.block_atoms == atom).flatten()
            values = block_radius[blocks]
            increments[blocks] = torch.cat((values[:1], values[1:] - values[:-1]))
            delta_xi[blocks] = 1.0 / float(len(blocks))
        self.register_buffer("reference_point_radius", radius)
        self.register_buffer("reference_block_radius", block_radius)
        self.register_buffer("reference_block_increment", increments)
        self.register_buffer("reference_delta_xi", delta_xi)

        element_indices = _element_indices(template.atomic_numbers, self.elements)
        block_elements = element_indices[template.block_atoms]
        block_slots = template.block_shells.long()
        self.register_buffer("block_elements", block_elements)
        self.register_buffer("block_slots", block_slots)
        maximum_slots = int(block_slots.max().item()) + 1
        value = torch.ones(
            len(self.elements),
            maximum_slots,
            dtype=increments.dtype,
            device=increments.device,
        )
        for block in range(len(template.block_atoms)):
            value[block_elements[block], block_slots[block]] = increments[block] / delta_xi[block]
        if mode == "absolute":
            self.base_preincrement = nn.Parameter(_softplus_inverse(value))
            self.base_preincrement.requires_grad_(bool(base_trainable))
        else:
            self.register_parameter("base_preincrement", None)

        evaluation_points: list[int] = []
        evaluation_blocks: list[int] = []
        own_rows = torch.empty(len(template.offsets), dtype=torch.long)
        for atom in range(len(template.atomic_numbers)):
            blocks = torch.nonzero(template.block_atoms == atom).flatten()
            points = torch.nonzero(template.parent_atoms == atom).flatten()
            local_shell = template.block_shells[template.point_blocks[points]]
            for point, shell in zip(
                points.detach().cpu().tolist(),
                local_shell.detach().cpu().tolist(),
                strict=True,
            ):
                for prior in range(int(shell) + 1):
                    row = len(evaluation_points)
                    evaluation_points.append(int(point))
                    evaluation_blocks.append(int(blocks[prior]))
                    if prior == int(shell):
                        own_rows[point] = row
        self.register_buffer(
            "evaluation_points",
            torch.as_tensor(evaluation_points, dtype=torch.long),
        )
        self.register_buffer(
            "evaluation_blocks",
            torch.as_tensor(evaluation_blocks, dtype=torch.long),
        )
        self.register_buffer("own_rows", own_rows)

    def forward(
        self,
        spoke_field: torch.Tensor,
        template: ClassicalGridTemplate | Any,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        if spoke_field.shape != (len(self.evaluation_points),):
            raise ValueError("spoke field does not match radial evaluation plan")
        blocks = self.evaluation_blocks
        if self.mode == "residual":
            increments = self.reference_block_increment[blocks] * torch.exp(
                self.residual_log_scale * spoke_field
            )
            derivative_ratio = torch.exp(self.residual_log_scale * spoke_field[self.own_rows])
            base = spoke_field.new_zeros(len(self.reference_block_increment))
        else:
            assert self.base_preincrement is not None
            base = self.base_preincrement[self.block_elements, self.block_slots].to(spoke_field)
            derivative = F.softplus(base[blocks] + spoke_field)
            increments = self.reference_delta_xi[blocks] * derivative
            point_increment = increments[self.own_rows]
            derivative_ratio = point_increment / self.reference_block_increment[
                template.point_blocks
            ].clamp_min(1.0e-30)

        radius = spoke_field.new_zeros(len(template.offsets))
        radius.index_add_(0, self.evaluation_points, increments)
        point_increment = increments[self.own_rows]
        radius_ratio = radius / self.reference_point_radius.clamp_min(1.0e-30)
        if self.mode == "residual":
            derivative_ratio = point_increment / self.reference_block_increment[
                template.point_blocks
            ].clamp_min(1.0e-30)
        jacobian = radius_ratio.square() * derivative_ratio
        raw_weights = template.raw_weights * jacobian
        block = template.point_blocks
        block_mass = _segment_sum(
            template.raw_weights,
            block,
            len(template.block_atoms),
        )
        block_radius = _segment_sum(
            template.raw_weights * radius,
            block,
            len(template.block_atoms),
        ) / block_mass.clamp_min(1.0e-30)
        mean_increment = _segment_sum(
            template.raw_weights * point_increment,
            block,
            len(template.block_atoms),
        ) / block_mass.clamp_min(1.0e-30)
        increment_factor = mean_increment / self.reference_block_increment.clamp_min(1.0e-30)
        anisotropic_multiplier = point_increment / mean_increment[block].clamp_min(1.0e-30)
        shell_jacobian = _segment_sum(
            template.raw_weights * jacobian,
            block,
            len(template.block_atoms),
        ) / block_mass.clamp_min(1.0e-30)
        return (
            radius,
            raw_weights,
            {
                "radial_jacobian": jacobian,
                "radius_ratio": radius_ratio,
                "point_increment": point_increment,
                "radial_increment_factor": increment_factor,
                "anisotropic_multiplier": anisotropic_multiplier,
                "block_radius": block_radius,
                "shell_averaged_jacobian_drift": shell_jacobian - 1.0,
                "base_preincrement": base,
            },
        )

    def forward_batch(
        self,
        spoke_field: torch.Tensor,
        template: ClassicalGridTemplate | Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Apply the positive radial map to ``[batch,evaluations]`` fields."""

        if spoke_field.ndim != 2 or spoke_field.shape[1] != len(self.evaluation_points):
            raise ValueError("batched spoke field does not match radial plan")
        blocks = self.evaluation_blocks
        if self.mode == "residual":
            increments = self.reference_block_increment[blocks][None] * (
                torch.exp(self.residual_log_scale * spoke_field)
            )
            base = spoke_field.new_zeros(
                spoke_field.shape[0],
                len(self.reference_block_increment),
            )
        else:
            assert self.base_preincrement is not None
            base_one = self.base_preincrement[self.block_elements, self.block_slots].to(spoke_field)
            base = base_one.unsqueeze(0).expand(spoke_field.shape[0], -1)
            derivative = F.softplus(base[:, blocks] + spoke_field)
            increments = self.reference_delta_xi[blocks][None] * derivative

        radius = spoke_field.new_zeros(spoke_field.shape[0], len(template.offsets))
        radius.index_add_(1, self.evaluation_points, increments)
        point_increment = increments[:, self.own_rows]
        radius_ratio = radius / self.reference_point_radius[None].clamp_min(1.0e-30)
        derivative_ratio = point_increment / self.reference_block_increment[template.point_blocks][
            None
        ].clamp_min(1.0e-30)
        jacobian = radius_ratio.square() * derivative_ratio
        raw_weights = template.raw_weights[None] * jacobian
        block = template.point_blocks
        blocks_count = len(template.block_atoms)
        reference_weight = template.raw_weights[None].expand(spoke_field.shape[0], -1)
        block_mass = _segment_sum_batch(reference_weight, block, blocks_count)
        block_radius = _segment_sum_batch(
            reference_weight * radius, block, blocks_count
        ) / block_mass.clamp_min(1.0e-30)
        mean_increment = _segment_sum_batch(
            reference_weight * point_increment, block, blocks_count
        ) / block_mass.clamp_min(1.0e-30)
        increment_factor = mean_increment / self.reference_block_increment[None].clamp_min(1.0e-30)
        anisotropic_multiplier = point_increment / mean_increment[:, block].clamp_min(1.0e-30)
        shell_jacobian = _segment_sum_batch(
            reference_weight * jacobian, block, blocks_count
        ) / block_mass.clamp_min(1.0e-30)
        return (
            radius,
            raw_weights,
            {
                "radial_jacobian": jacobian,
                "radius_ratio": radius_ratio,
                "point_increment": point_increment,
                "radial_increment_factor": increment_factor,
                "anisotropic_multiplier": anisotropic_multiplier,
                "block_radius": block_radius,
                "shell_averaged_jacobian_drift": shell_jacobian - 1.0,
                "base_preincrement": base,
            },
        )


class StickBreakingSpokeRadialMap(nn.Module):
    """Full-rank stick chart behind the established hub/spoke decoder.

    The TP-up head emits one scalar for every physical ``(A,p,k)`` node.  For
    each spoke, shell zero controls the first radius.  The mean of the
    remaining shell fields controls total extent, while their centered values
    control the ``K-1`` gap fractions.  This is a nonsingular ``K``-coordinate
    chart: the fraction softmax removes exactly the one mean coordinate used
    by the extent.  Unlike the triangular map, no prefix evaluation rows are
    required.
    """

    mode = "residual"

    def __init__(
        self,
        template: ClassicalGridTemplate | Any,
        *,
        residual_log_scale: float,
    ) -> None:
        super().__init__()
        if not hasattr(template, "pack_structured"):
            raise TypeError("the stick chart requires a consistent-Lebedev grid template")
        if residual_log_scale <= 0.0:
            raise ValueError("stick residual log scale must be positive")
        self.residual_log_scale = float(residual_log_scale)
        self.chart = StickBreakingRadialChart(template)
        points = len(template.offsets)
        physical_rows = torch.arange(points, dtype=torch.long, device=template.offsets.device)
        self.register_buffer("evaluation_points", physical_rows.clone())
        self.register_buffer("evaluation_blocks", template.point_blocks.detach().clone())
        self.register_buffer("own_rows", physical_rows.clone())
        reference_radius = torch.linalg.vector_norm(template.offsets, dim=-1)
        self.register_buffer("reference_point_radius", reference_radius)

        reference_point_increment = template.pack_structured(self.chart.reference_increments)
        self.register_buffer("reference_point_increment", reference_point_increment)
        block_mass = _segment_sum(
            template.raw_weights,
            template.point_blocks,
            len(template.block_atoms),
        )
        reference_block_increment = _segment_sum(
            template.raw_weights * reference_point_increment,
            template.point_blocks,
            len(template.block_atoms),
        ) / block_mass.clamp_min(1.0e-30)
        self.register_buffer("reference_block_increment", reference_block_increment)
        # Retain the legacy attribute contract without introducing a
        # trainable element-level baseline or a second radial gauge.
        self.register_parameter("base_preincrement", None)

    def _chart_inputs(
        self,
        spoke_field: torch.Tensor,
        template: ClassicalGridTemplate | Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        structured = template.unpack_physical(spoke_field)
        gaps = structured[..., 1:]
        gap_mask = self.chart.gap_valid_mask
        while gap_mask.ndim < gaps.ndim:
            gap_mask = gap_mask.unsqueeze(0)
        count = gap_mask.sum(dim=-1).clamp_min(1)
        gap_mean = (gaps * gap_mask.to(gaps.dtype)).sum(dim=-1) / count
        first = self.residual_log_scale * structured[..., 0]
        extent = self.residual_log_scale * gap_mean
        fraction = self.residual_log_scale * (gaps - gap_mean[..., None])
        fraction = torch.where(gap_mask, fraction, torch.zeros_like(fraction))
        return first, extent, fraction

    def _forward_batch(
        self,
        spoke_field: torch.Tensor,
        template: ClassicalGridTemplate | Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if spoke_field.ndim != 2 or spoke_field.shape[1] != len(self.evaluation_points):
            raise ValueError("batched stick field does not match physical points")
        first, extent, fraction = self._chart_inputs(spoke_field, template)
        structured_radius, structured_weight, chart_diagnostics = self.chart(
            first,
            extent,
            fraction,
        )
        radius = template.pack_structured(structured_radius)
        raw_weights = template.pack_structured(structured_weight)
        point_increment = radius.clone()
        structured_increment = structured_radius.clone()
        structured_increment[..., 1:] = structured_radius[..., 1:] - structured_radius[..., :-1]
        point_increment = template.pack_structured(structured_increment)
        jacobian = template.pack_structured(chart_diagnostics["radial_jacobian"])
        radius_ratio = radius / self.reference_point_radius[None].clamp_min(1.0e-30)
        block = template.point_blocks
        block_count = len(template.block_atoms)
        reference_weight = template.raw_weights[None].expand(spoke_field.shape[0], -1)
        block_mass = _segment_sum_batch(reference_weight, block, block_count)
        block_radius = _segment_sum_batch(
            reference_weight * radius, block, block_count
        ) / block_mass.clamp_min(1.0e-30)
        mean_increment = _segment_sum_batch(
            reference_weight * point_increment, block, block_count
        ) / block_mass.clamp_min(1.0e-30)
        increment_factor = mean_increment / self.reference_block_increment[None].clamp_min(1.0e-30)
        anisotropic_multiplier = point_increment / mean_increment[:, block].clamp_min(1.0e-30)
        shell_jacobian = _segment_sum_batch(
            reference_weight * jacobian, block, block_count
        ) / block_mass.clamp_min(1.0e-30)
        return (
            radius,
            raw_weights,
            chart_diagnostics
            | {
                "radial_jacobian": jacobian,
                "radius_ratio": radius_ratio,
                "point_increment": point_increment,
                "radial_increment_factor": increment_factor,
                "anisotropic_multiplier": anisotropic_multiplier,
                "block_radius": block_radius,
                "shell_averaged_jacobian_drift": shell_jacobian - 1.0,
                "base_preincrement": spoke_field.new_zeros(spoke_field.shape[0], block_count),
                "stick_first_log_residual": first,
                "stick_extent_log_residual": extent,
                "stick_fraction_logits": fraction,
            },
        )

    def forward(
        self,
        spoke_field: torch.Tensor,
        template: ClassicalGridTemplate | Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if spoke_field.ndim != 1:
            raise ValueError("stick field must be one-dimensional")
        radius, weights, diagnostics = self._forward_batch(spoke_field.unsqueeze(0), template)
        return (
            radius.squeeze(0),
            weights.squeeze(0),
            {
                key: value.squeeze(0) if value.ndim and value.shape[0] == 1 else value
                for key, value in diagnostics.items()
            },
        )

    def forward_batch(
        self,
        spoke_field: torch.Tensor,
        template: ClassicalGridTemplate | Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        return self._forward_batch(spoke_field, template)


class QuantileSpokeRadialMap(nn.Module):
    """Native RQS-quantile chart behind three TP-up spoke fields.

    The fields independently control the physical M4 scale, CDF bin heights,
    and CDF knot derivatives.  Radial-shell fields are interpolated onto the
    fixed RQS bin coordinates, so both H and heavy atoms use the same chart
    rank without introducing learned geometry-independent projections.
    """

    mode = "residual"

    def __init__(
        self,
        template: ClassicalGridTemplate | Any,
        *,
        residual_log_scale: float,
        bins: int,
        direct_parameterization: bool = False,
        height_logit_bound: float = 2.0,
        derivative_log_bound: float = math.log(4.0),
        scale_log_bound: float = math.log(4.0),
    ) -> None:
        super().__init__()
        if not hasattr(template, "pack_structured"):
            raise TypeError("the quantile chart requires a consistent-Lebedev grid template")
        if residual_log_scale <= 0.0:
            raise ValueError("quantile residual scale must be positive")
        self.residual_log_scale = float(residual_log_scale)
        self.direct_parameterization = bool(direct_parameterization)
        self.scale_log_bound = float(scale_log_bound)
        self.chart = RadialImportanceQuantileChart(
            template,
            bins=bins,
            height_logit_bound=(
                float(height_logit_bound) if self.direct_parameterization else None
            ),
            derivative_log_bound=(
                float(derivative_log_bound) if self.direct_parameterization else None
            ),
        )
        self.bins = int(bins)

        points = len(template.offsets)
        physical_rows = torch.arange(points, dtype=torch.long, device=template.offsets.device)
        self.register_buffer("evaluation_points", physical_rows.clone())
        self.register_buffer("evaluation_blocks", template.point_blocks.detach().clone())
        self.register_buffer("own_rows", physical_rows.clone())
        reference_radius = torch.linalg.vector_norm(template.offsets, dim=-1)
        self.register_buffer("reference_point_radius", reference_radius)

        reference_structured = template.unpack_physical(reference_radius)
        reference_increment = reference_structured.clone()
        reference_increment[..., 1:] = (
            reference_structured[..., 1:] - reference_structured[..., :-1]
        )
        reference_point_increment = template.pack_structured(reference_increment)
        self.register_buffer("reference_point_increment", reference_point_increment)
        block_mass = _segment_sum(
            template.raw_weights,
            template.point_blocks,
            len(template.block_atoms),
        )
        reference_block_increment = _segment_sum(
            template.raw_weights * reference_point_increment,
            template.point_blocks,
            len(template.block_atoms),
        ) / block_mass.clamp_min(1.0e-30)
        self.register_buffer("reference_block_increment", reference_block_increment)
        self.register_parameter("base_preincrement", None)

        atoms = len(template.atomic_numbers)
        # One physical point from the innermost shell identifies every
        # atom--Lebedev spoke.  A direct scale head evaluates only these rows;
        # unlike the legacy construction, its output is never pooled over
        # radial quadrature nodes.
        scale_points = template.point_index[..., 0]
        scale_valid = scale_points >= 0
        if not bool(scale_valid.any()):
            raise ValueError("quantile template contains no physical spokes")
        self.register_buffer(
            "scale_structured_valid_mask",
            scale_valid.detach().clone(),
            persistent=False,
        )
        self.register_buffer(
            "scale_evaluation_points",
            scale_points[scale_valid].detach().clone(),
            persistent=False,
        )
        self.register_buffer(
            "scale_evaluation_atoms",
            torch.arange(
                atoms,
                dtype=torch.long,
                device=template.offsets.device,
            )[:, None]
            .expand(-1, template.maximum_directions)[scale_valid],
            persistent=False,
        )
        shells = template.maximum_shells
        height_projection = template.offsets.new_zeros(atoms, bins, shells)
        derivative_projection = template.offsets.new_zeros(atoms, bins + 1, shells)
        for atom in range(atoms):
            element = int(template.atom_element_indices[atom])
            count = int(template.element_shell_counts[element])
            source = torch.linspace(
                0.0,
                1.0,
                count,
                dtype=template.offsets.dtype,
                device=template.offsets.device,
            )
            for projection, targets in (
                (
                    height_projection[atom],
                    (
                        torch.arange(
                            bins,
                            dtype=template.offsets.dtype,
                            device=template.offsets.device,
                        )
                        + 0.5
                    )
                    / bins,
                ),
                (
                    derivative_projection[atom],
                    torch.linspace(
                        0.0,
                        1.0,
                        bins + 1,
                        dtype=template.offsets.dtype,
                        device=template.offsets.device,
                    ),
                ),
            ):
                upper = torch.searchsorted(source, targets).clamp(1, count - 1)
                lower = upper - 1
                fraction = (targets - source[lower]) / (source[upper] - source[lower]).clamp_min(
                    1.0e-30
                )
                row = torch.arange(len(targets), dtype=torch.long, device=targets.device)
                projection[row, lower] = 1.0 - fraction
                projection[row, upper] = fraction
        self.register_buffer("height_projection", height_projection, persistent=False)
        self.register_buffer("derivative_projection", derivative_projection, persistent=False)

    def _chart_inputs(
        self,
        spoke_fields: torch.Tensor | None,
        template: ClassicalGridTemplate | Any,
        *,
        direct_scale: torch.Tensor | None = None,
        direct_parameters: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if direct_parameters is not None:
            if not self.direct_parameterization:
                raise ValueError("direct CDF parameters require the direct chart")
            expected = (
                len(template.atomic_numbers),
                template.maximum_directions,
                2 * self.bins + 2,
            )
            if direct_parameters.ndim != 4 or direct_parameters.shape[1:] != expected:
                raise ValueError(
                    "direct CDF parameters must have shape [batch,atom,direction,2*bins+2]"
                )
            factor = self.residual_log_scale
            raw_scale = factor * direct_parameters[..., 0]
            scale = self.scale_log_bound * torch.tanh(raw_scale)
            height_end = 1 + self.bins
            heights = factor * direct_parameters[..., 1:height_end]
            derivatives = factor * direct_parameters[..., height_end:]
            return scale, heights, derivatives
        if spoke_fields is None:
            raise ValueError("legacy quantile inputs require radial-slot fields")
        if spoke_fields.ndim != 3 or spoke_fields.shape[1:] != (
            3,
            len(self.evaluation_points),
        ):
            raise ValueError("batched quantile fields must have shape [batch,3,points]")
        structured = template.unpack_physical(spoke_fields)
        valid = self.chart.valid_mask.to(structured)
        if direct_scale is None:
            count = valid.sum(dim=-1).clamp_min(1.0)
            scale = (structured[:, 0] * valid).sum(dim=-1) / count
        else:
            expected = structured.shape[:1] + structured.shape[2:4]
            if direct_scale.shape != expected:
                raise ValueError("direct quantile scale must have shape [batch,atom,direction]")
            scale = direct_scale
        heights = torch.einsum(
            "bapk,aqk->bapq",
            structured[:, 1],
            self.height_projection.to(structured),
        )
        derivatives = torch.einsum(
            "bapk,aqk->bapq",
            structured[:, 2],
            self.derivative_projection.to(structured),
        )
        factor = self.residual_log_scale
        return factor * scale, factor * heights, factor * derivatives

    def _forward_batch(
        self,
        spoke_fields: torch.Tensor | None,
        template: ClassicalGridTemplate | Any,
        *,
        direct_scale: torch.Tensor | None = None,
        direct_parameters: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        scale, heights, derivatives = self._chart_inputs(
            spoke_fields,
            template,
            direct_scale=direct_scale,
            direct_parameters=direct_parameters,
        )
        structured_radius, structured_weight, chart_diagnostics = self.chart(
            scale, heights, derivatives
        )
        radius = template.pack_structured(structured_radius)
        raw_weights = template.pack_structured(structured_weight)
        structured_increment = structured_radius.clone()
        structured_increment[..., 1:] = structured_radius[..., 1:] - structured_radius[..., :-1]
        point_increment = template.pack_structured(structured_increment)
        jacobian = template.pack_structured(chart_diagnostics["radial_jacobian"])
        radius_ratio = radius / self.reference_point_radius[None].clamp_min(1.0e-30)
        block = template.point_blocks
        block_count = len(template.block_atoms)
        batch_size = scale.shape[0]
        reference_weight = template.raw_weights[None].expand(batch_size, -1)
        block_mass = _segment_sum_batch(reference_weight, block, block_count)
        block_radius = _segment_sum_batch(
            reference_weight * radius, block, block_count
        ) / block_mass.clamp_min(1.0e-30)
        mean_increment = _segment_sum_batch(
            reference_weight * point_increment, block, block_count
        ) / block_mass.clamp_min(1.0e-30)
        increment_factor = mean_increment / self.reference_block_increment[None].clamp_min(1.0e-30)
        anisotropic_multiplier = point_increment / mean_increment[:, block].clamp_min(1.0e-30)
        shell_jacobian = _segment_sum_batch(
            reference_weight * jacobian, block, block_count
        ) / block_mass.clamp_min(1.0e-30)
        return (
            radius,
            raw_weights,
            chart_diagnostics
            | {
                "radial_jacobian": jacobian,
                "radius_ratio": radius_ratio,
                "point_increment": point_increment,
                "radial_increment_factor": increment_factor,
                "anisotropic_multiplier": anisotropic_multiplier,
                "block_radius": block_radius,
                "shell_averaged_jacobian_drift": shell_jacobian - 1.0,
                "base_preincrement": scale.new_zeros(batch_size, block_count),
                "quantile_scale_log_residual": scale,
                "quantile_height_logits": heights,
                "quantile_derivative_logits": derivatives,
            },
        )

    def forward(
        self,
        spoke_fields: torch.Tensor,
        template: ClassicalGridTemplate | Any,
        *,
        direct_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if spoke_fields.ndim != 2:
            raise ValueError("quantile fields must have shape [3,points]")
        radius, weights, diagnostics = self._forward_batch(
            spoke_fields.unsqueeze(0),
            template,
            direct_scale=(None if direct_scale is None else direct_scale.unsqueeze(0)),
        )
        return (
            radius.squeeze(0),
            weights.squeeze(0),
            {
                key: value.squeeze(0) if value.ndim and value.shape[0] == 1 else value
                for key, value in diagnostics.items()
            },
        )

    def forward_batch(
        self,
        spoke_fields: torch.Tensor,
        template: ClassicalGridTemplate | Any,
        *,
        direct_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        return self._forward_batch(
            spoke_fields,
            template,
            direct_scale=direct_scale,
        )

    def forward_direct(
        self,
        parameters: torch.Tensor,
        template: ClassicalGridTemplate | Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate one direct physical CDF-parameter vector per spoke."""

        if parameters.ndim != 3:
            raise ValueError("direct CDF parameters must be unbatched")
        radius, weights, diagnostics = self._forward_batch(
            None,
            template,
            direct_parameters=parameters.unsqueeze(0),
        )
        return (
            radius.squeeze(0),
            weights.squeeze(0),
            {
                key: value.squeeze(0) if value.ndim and value.shape[0] == 1 else value
                for key, value in diagnostics.items()
            },
        )

    def forward_direct_batch(
        self,
        parameters: torch.Tensor,
        template: ClassicalGridTemplate | Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        return self._forward_batch(
            None,
            template,
            direct_parameters=parameters,
        )


@dataclass(frozen=True)
class HubSpokeGridDiagnostics:
    """Small detached summary used by logging and attribution audits."""

    radius_displacement_rms: torch.Tensor
    log_jacobian_rms: torch.Tensor
    minimum_jacobian: torch.Tensor
    maximum_jacobian: torch.Tensor
    spoke_rms_by_l: torch.Tensor
    tp_weight_rms_by_l: torch.Tensor
    inactive_tp_fraction_by_l: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {key: value for key, value in self.__dict__.items()}


@dataclass(frozen=True)
class HubSpokeTransferReport:
    """Summary of a learned spoke field transplanted to a new parent grid."""

    exactly_copied_parameters: tuple[str, ...]
    interpolated_parameters: tuple[str, ...]
    source_slot_counts: tuple[int, ...]
    target_slot_counts: tuple[int, ...]
    source_resolutions: tuple[int, ...]
    target_resolutions: tuple[int, ...]
    resolution_transfer: HubSpokeResolutionTransfer

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _piecewise_linear_rows(
    source_coordinates: torch.Tensor,
    source_values: torch.Tensor,
    target_coordinates: torch.Tensor,
) -> torch.Tensor:
    """Interpolate vector-valued rows, using endpoint values outside the bank."""

    if source_coordinates.ndim != 1 or target_coordinates.ndim != 1:
        raise ValueError("interpolation coordinates must be one-dimensional")
    if source_values.ndim != 2 or len(source_values) != len(source_coordinates):
        raise ValueError("interpolation values must have shape [coordinates,channels]")
    if not len(source_coordinates):
        raise ValueError("cannot interpolate an empty coordinate bank")
    order = torch.argsort(source_coordinates)
    x = source_coordinates[order].to(dtype=torch.float64)
    y = source_values[order]
    target = target_coordinates.to(device=x.device, dtype=x.dtype)
    if len(x) == 1:
        return y[:1].expand(len(target), -1).clone()
    upper = torch.searchsorted(x, target, right=False).clamp(1, len(x) - 1)
    lower = upper - 1
    denominator = (x[upper] - x[lower]).clamp_min(torch.finfo(x.dtype).eps)
    fraction = ((target - x[lower]) / denominator).clamp(0.0, 1.0)
    return y[lower] + fraction.to(dtype=y.dtype, device=y.device)[:, None] * (y[upper] - y[lower])


def _slot_coordinates(
    state: dict[str, torch.Tensor],
    *,
    prefix: str,
    element: int,
    count: int,
) -> torch.Tensor:
    """Recover the normalized radial coordinate attached to each slot."""

    block_elements = state[f"{prefix}block_elements"].detach().cpu()
    block_slots = state[f"{prefix}block_slots"].detach().cpu()
    block_xi = state[f"{prefix}block_xi"].detach().cpu()
    result = torch.empty(count, dtype=torch.float64)
    for slot in range(count):
        rows = torch.nonzero((block_elements == element) & (block_slots == slot)).flatten()
        if not len(rows):
            raise ValueError(f"hub-and-spoke state has no block for element {element}, slot {slot}")
        result[slot] = block_xi[rows[0]].to(torch.float64)
    return result


def transfer_hub_spoke_state_dict(
    source_state: dict[str, torch.Tensor],
    target: "HubSpokeGridController",
    *,
    resolution_transfer: HubSpokeResolutionTransfer = "linear",
) -> HubSpokeTransferReport:
    """Transplant a learned continuous spoke field onto ``target``'s grid.

    Backbone, tensor-product, frame, and scalar-head parameters are copied
    exactly. Radial-slot embeddings are interpolated in the normalized shell
    coordinate. All template topology, reference radii, quadrature weights,
    and radial evaluation plans remain those of ``target``.
    """

    source_state = dict(source_state)
    target_state = target.state_dict()
    target_parameters = dict(target.named_parameters())
    copied: list[str] = []
    interpolated: list[str] = []
    head_prefixes = tuple(
        prefix
        for prefix in (
            "head.",
            "quantile_height_head.",
            "quantile_derivative_head.",
        )
        if f"{prefix}slot_embedding" in target_parameters
    )
    # Apply the same exact fixed-resolution migration used by a direct load
    # before comparing parameter shapes across molecular templates.  Without
    # this, the topology mismatch sends legacy checkpoints through this
    # transfer function before each head's `_load_from_state_dict` hook can
    # fold its constant resolution vector into the first-layer biases.
    for prefix in head_prefixes:
        embedding_key = f"{prefix}resolution_embedding.weight"
        if embedding_key not in source_state or embedding_key in target_parameters:
            continue
        embedding = source_state[embedding_key]
        resolutions = source_state.get(f"{prefix}resolution_values")
        if embedding.ndim != 2 or len(embedding) != 1:
            raise ValueError(f"cannot transfer nonconstant legacy embedding {embedding_key}")
        if resolutions is not None and resolutions.numel() != 1:
            raise ValueError(f"cannot transfer multiresolution legacy head {prefix!r}")
        value = embedding[0]
        head = target.get_submodule(prefix[:-1])
        offset = head.feature_widths[0] + head.slot_embedding_channels
        layer_names = ["isotropic_head.0"] + [
            f"weight_generators.{degree}.0" for degree in range(1, head.l_max + 1)
        ]
        for layer_name in layer_names:
            weight_key = f"{prefix}{layer_name}.weight"
            bias_key = f"{prefix}{layer_name}.bias"
            weight = source_state[weight_key]
            bias = source_state[bias_key]
            channels = int(value.numel())
            source_state[weight_key] = torch.cat(
                (
                    weight[:, :offset],
                    weight[:, offset + channels :],
                ),
                dim=1,
            )
            source_state[bias_key] = bias + weight[:, offset : offset + channels] @ value.to(weight)
        source_state.pop(embedding_key)
    special = {
        *(f"{prefix}slot_embedding" for prefix in head_prefixes),
        "radial_map.base_preincrement",
    }
    for name in target_parameters:
        if name in special:
            continue
        if name not in source_state:
            raise KeyError(f"source hub-and-spoke checkpoint is missing {name!r}")
        if source_state[name].shape != target_state[name].shape:
            raise ValueError(
                f"cannot transfer parameter {name!r}: "
                f"{tuple(source_state[name].shape)} -> {tuple(target_state[name].shape)}"
            )
        target_state[name] = source_state[name].to(target_state[name])
        copied.append(name)

    # Direct-CDF controllers parameterize one continuous radial chart per
    # physical spoke. Unlike the legacy slot-conditioned heads below, none of
    # their learned tensors is indexed by radial-shell count or Lebedev rule.
    # Resolution transfer is therefore an exact parameter copy while the
    # target template's ``radial_map.evaluation_*`` buffers remain untouched.
    if not head_prefixes:
        if target.direct_quantile_head is None:
            raise ValueError(
                "hub-and-spoke transfer found neither a slot head nor a "
                "direct-CDF head"
            )
        source_elements = source_state.get("direct_quantile_head.atom_elements")
        target_elements = target_state.get("direct_quantile_head.atom_elements")
        if source_elements is None or target_elements is None:
            raise KeyError("direct-CDF checkpoint lacks atom-element ownership")
        if not torch.equal(
            source_elements.detach().cpu(), target_elements.detach().cpu()
        ):
            raise ValueError(
                "direct-CDF resolution transfer requires identical atoms and ordering"
            )
        target.load_state_dict(target_state, strict=True)
        return HubSpokeTransferReport(
            exactly_copied_parameters=tuple(sorted(copied)),
            interpolated_parameters=(),
            # Empty tuples are intentional: direct-CDF has no learned radial-
            # slot or angular-resolution banks that require interpolation.
            source_slot_counts=(),
            target_slot_counts=(),
            source_resolutions=(),
            target_resolutions=(),
            resolution_transfer=resolution_transfer,
        )

    source_counts = source_state["head.slot_counts"].detach().cpu().long()
    target_counts = target_state["head.slot_counts"].detach().cpu().long()
    if len(source_counts) != len(target_counts):
        raise ValueError("source and target element dictionaries do not match")
    for prefix in head_prefixes:
        prefix_source_counts = source_state[f"{prefix}slot_counts"].detach().cpu().long()
        prefix_target_counts = target_state[f"{prefix}slot_counts"].detach().cpu().long()
        if not torch.equal(prefix_source_counts, source_counts):
            raise ValueError(f"source slot counts disagree for {prefix!r}")
        if not torch.equal(prefix_target_counts, target_counts):
            raise ValueError(f"target slot counts disagree for {prefix!r}")
        source_slots = source_state[f"{prefix}slot_embedding"].detach().cpu()
        target_slots = target_state[f"{prefix}slot_embedding"].detach().cpu().clone()
        for element, (source_count, target_count) in enumerate(
            zip(source_counts.tolist(), target_counts.tolist(), strict=True)
        ):
            if not source_count or not target_count:
                continue
            source_xi = _slot_coordinates(
                source_state,
                prefix=prefix,
                element=element,
                count=source_count,
            )
            target_xi = _slot_coordinates(
                target_state,
                prefix=prefix,
                element=element,
                count=target_count,
            )
            target_slots[element, :target_count] = _piecewise_linear_rows(
                source_xi,
                source_slots[element, :source_count],
                target_xi,
            )
            if target_count < target_slots.shape[1]:
                target_slots[element, target_count:] = target_slots[element, target_count - 1]
        name = f"{prefix}slot_embedding"
        target_state[name] = target_slots.to(target_state[name])
        interpolated.append(name)

    if resolution_transfer not in {"linear", "floor", "nearest"}:
        raise ValueError(f"unsupported angular-resolution transfer {resolution_transfer!r}")
    source_resolutions = source_state["head.resolution_values"].detach().cpu().long()
    target_resolutions = target_state["head.resolution_values"].detach().cpu().long()

    if "radial_map.base_preincrement" in target_parameters:
        if "radial_map.base_preincrement" not in source_state:
            raise KeyError("absolute radial-map checkpoint lacks base preincrements")
        source_base = source_state["radial_map.base_preincrement"].detach().cpu()
        target_base = target_state["radial_map.base_preincrement"].detach().cpu().clone()
        for element, (source_count, target_count) in enumerate(
            zip(source_counts.tolist(), target_counts.tolist(), strict=True)
        ):
            source_xi = _slot_coordinates(
                source_state,
                prefix="radial_map.",
                element=element,
                count=source_count,
            )
            target_xi = _slot_coordinates(
                target_state,
                prefix="radial_map.",
                element=element,
                count=target_count,
            )
            target_base[element, :target_count] = _piecewise_linear_rows(
                source_xi,
                source_base[element, :source_count, None],
                target_xi,
            ).squeeze(-1)
        target_state["radial_map.base_preincrement"] = target_base.to(
            target_state["radial_map.base_preincrement"]
        )
        interpolated.append("radial_map.base_preincrement")

    target.load_state_dict(target_state, strict=True)
    return HubSpokeTransferReport(
        exactly_copied_parameters=tuple(sorted(copied)),
        interpolated_parameters=tuple(interpolated),
        source_slot_counts=tuple(int(value) for value in source_counts),
        target_slot_counts=tuple(int(value) for value in target_counts),
        source_resolutions=tuple(int(value) for value in source_resolutions),
        target_resolutions=tuple(int(value) for value in target_resolutions),
        resolution_transfer=resolution_transfer,
    )


class HubSpokeGridController(nn.Module):
    """Geometry-only atom-hub-to-grid-spoke quadrature controller."""

    def __init__(
        self,
        template: ClassicalGridTemplate | Any,
        config: HubSpokeGridConfig | None = None,
        *,
        backbone: nn.Module | None = None,
        frame_id_reference_positions: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.config = config or HubSpokeGridConfig()
        if backbone is None:
            if self.config.direct_spokes:
                backbone = _DirectOnlyHubAdapter(self.config.feature_widths)
            elif self.config.backbone == "nequip-xl":
                backbone = NequIPXLHubAdapter(
                    cutoff_angstrom=self.config.cutoff_angstrom,
                    average_neighbors=self.config.average_neighbors,
                    seed=self.config.seed,
                    elements=self.config.elements,
                )
            elif self.config.backbone == "equiformer-v3":
                backbone = EquiformerV3HubAdapter()
            else:
                raise ValueError("injected hub backbone was not supplied")
        self.backbone = backbone
        widths = tuple(getattr(backbone, "feature_widths"))
        backbone_l_max = int(getattr(backbone, "l_max"))
        if widths[: self.config.l_max + 1] != self.config.feature_widths:
            raise ValueError("hub backbone widths do not match decoder configuration")
        if backbone_l_max < self.config.l_max:
            raise ValueError("hub backbone lacks requested angular degree")
        if self.config.enable_frame_id_embedding:
            if frame_id_reference_positions is None:
                raise ValueError("frame-ID conditioning requires reference positions")
            references = torch.as_tensor(
                frame_id_reference_positions,
                dtype=template.offsets.dtype,
                device=template.offsets.device,
            )
            if (
                references.ndim != 3
                or references.shape[1:] != (len(template.atomic_numbers), 3)
                or not len(references)
            ):
                raise ValueError("frame-ID references must have shape [frames,atoms,3]")
            self.register_buffer(
                "_frame_id_reference_positions",
                references,
                persistent=True,
            )
            self.frame_id_embeddings = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.zeros(
                            len(references),
                            width,
                            dtype=torch.float32,
                            device=template.offsets.device,
                        )
                    )
                    for width in widths[: self.config.l_max + 1]
                ]
            )
        else:
            self.register_buffer(
                "_frame_id_reference_positions",
                torch.empty(
                    0,
                    len(template.atomic_numbers),
                    3,
                    dtype=template.offsets.dtype,
                    device=template.offsets.device,
                ),
                persistent=False,
            )
            self.frame_id_embeddings = nn.ParameterList()

        if self.config.canonical_feature_mixing:
            component_mixers = []
            for degree in range(1, self.config.l_max + 1):
                width = 2 * degree + 1
                identity = torch.eye(width, dtype=torch.float32).expand(
                    self.config.feature_widths[degree], -1, -1
                ).clone()
                component_mixers.append(nn.Parameter(identity))
            self.canonical_component_mixers = nn.ParameterList(component_mixers)
        else:
            self.canonical_component_mixers = nn.ParameterList()

        self.global_body_frame_head = (
            LearnedGlobalMomentFrame(
                elements=self.config.elements,
                output_scale=self.config.frame_output_scale,
                epsilon=self.config.frame_epsilon,
            )
            if self.config.learned_global_moment_frame
            else None
        )

        enable_isotropic = (
            self.config.radial_mode == "absolute" or self.config.enable_isotropic_residual
        )
        if self.config.quantile_direct_parameters:
            self.head = None
            self.direct_quantile_head = DirectCDFSpokeHead(
                template,
                feature_widths=self.config.feature_widths,
                l_max=self.config.l_max,
                element_embedding_channels=self.config.slot_embedding_channels,
                hidden_channels=self.config.weight_hidden_channels,
                elements=self.config.elements,
                bins=self.config.quantile_bins,
                normalize_equivariant_features=(self.config.normalize_equivariant_features),
                field_scale=self.config.spoke_field_scale,
            )
            self.direct_quantile_head.normalization_floor = (
                self.config.direct_irrep_norm_floor)
        else:
            self.head = HubSpokeTensorProductHead(
                template,
                feature_widths=self.config.feature_widths,
                l_max=self.config.l_max,
                slot_embedding_channels=self.config.slot_embedding_channels,
                hidden_channels=self.config.weight_hidden_channels,
                elements=self.config.elements,
                normalize_equivariant_features=(self.config.normalize_equivariant_features),
                enable_isotropic=enable_isotropic,
                field_scale=self.config.spoke_field_scale,
                protected_core_shells=self.config.protected_core_shells,
            )
            self.head.bind_template(template)
            self.direct_quantile_head = None
        if self.config.radial_chart == "stick":
            self.radial_map = StickBreakingSpokeRadialMap(
                template,
                residual_log_scale=self.config.residual_log_scale,
            )
        elif self.config.radial_chart == "quantile":
            self.radial_map = QuantileSpokeRadialMap(
                template,
                residual_log_scale=self.config.residual_log_scale,
                bins=self.config.quantile_bins,
                direct_parameterization=self.config.quantile_direct_parameters,
                height_logit_bound=self.config.quantile_height_logit_bound,
                derivative_log_bound=(self.config.quantile_derivative_log_bound),
                scale_log_bound=self.config.quantile_scale_log_bound,
            )
        else:
            self.radial_map = PositiveSpokeRadialMap(
                template,
                mode=self.config.radial_mode,
                residual_log_scale=self.config.residual_log_scale,
                elements=self.config.elements,
                base_trainable=self.config.base_radii_trainable,
            )
        # A consistent Lebedev grid repeats each angular direction over all
        # radial shells.  Rotate the compact atom--direction set once and
        # expand it with a static gather, instead of differentiating an
        # identical 3x3 product independently at every physical point.
        # These buffers describe topology only and therefore do not belong in
        # checkpoints.
        if all(
            hasattr(template, name)
            for name in (
                "point_index",
                "structured_valid_mask",
                "structured_physical_indices",
                "lebedev_directions",
                "atom_element_indices",
            )
        ):
            atoms = len(template.atomic_numbers)
            directions = int(template.maximum_directions)
            structured_spoke = (
                torch.arange(
                    atoms * directions,
                    dtype=torch.long,
                    device=template.offsets.device,
                )
                .reshape(atoms, directions, 1)
                .expand_as(template.point_index)
            )
            point_to_spoke = torch.empty(
                len(template.offsets),
                dtype=torch.long,
                device=template.offsets.device,
            )
            point_to_spoke[template.structured_physical_indices] = structured_spoke[
                template.structured_valid_mask
            ]
            canonical_spokes = template.lebedev_directions[
                template.atom_element_indices
            ]
        else:
            point_to_spoke = torch.empty(
                0,
                dtype=torch.long,
                device=template.offsets.device,
            )
            canonical_spokes = template.offsets.new_empty((0, 0, 3))
        self.register_buffer(
            "_point_to_spoke",
            point_to_spoke,
            persistent=False,
        )
        self.register_buffer(
            "_canonical_spoke_directions",
            canonical_spokes,
            persistent=False,
        )
        self._compact_spoke_rotation = (
            os.environ.get("NAO_COMPACT_SPOKE_ROTATION", "1") == "1"
        )
        if self.config.radial_chart == "quantile":
            if self.config.direct_spokes:
                raise ValueError(
                    "direct-spoke mode is not implemented for the three-field quantile chart"
                )
            # Three independent angular fields prevent the scale, density,
            # and density-slope parameters from sharing a rank-one readout.
            # In the direct-scale chart, ``head`` supplies CDF heights while
            # a one-token-per-atom scale head is evaluated exactly once per
            # Lebedev direction.  There is no radial-node pooling in that
            # path.  The legacy branch remains loadable for old checkpoints.
            if self.config.quantile_direct_parameters:
                self.quantile_scale_head = None
                self.quantile_height_head = None
                self.quantile_derivative_head = None
            elif self.config.quantile_direct_scale:
                atoms = len(template.atomic_numbers)
                directions = template.element_direction_counts[template.atom_element_indices].to(
                    template.block_sizes
                )
                scale_template = types.SimpleNamespace(
                    atomic_numbers=template.atomic_numbers,
                    block_atoms=torch.arange(
                        atoms,
                        dtype=torch.long,
                        device=template.offsets.device,
                    ),
                    block_shells=torch.zeros(
                        atoms,
                        dtype=torch.long,
                        device=template.offsets.device,
                    ),
                    block_sizes=directions,
                    block_shell_fraction=torch.zeros(
                        atoms,
                        dtype=template.offsets.dtype,
                        device=template.offsets.device,
                    ),
                )
                self.quantile_scale_head = HubSpokeTensorProductHead(
                    scale_template,
                    feature_widths=self.config.feature_widths,
                    l_max=self.config.l_max,
                    slot_embedding_channels=(self.config.slot_embedding_channels),
                    hidden_channels=self.config.weight_hidden_channels,
                    elements=self.config.elements,
                    normalize_equivariant_features=(self.config.normalize_equivariant_features),
                    enable_isotropic=enable_isotropic,
                    field_scale=self.config.spoke_field_scale,
                    protected_core_shells=tuple(0 for _ in self.config.elements),
                )
                self.quantile_scale_head.bind_template(scale_template)
                self.quantile_height_head = None
                self.quantile_derivative_head = copy.deepcopy(self.head)
            else:
                self.quantile_scale_head = None
                self.quantile_height_head = copy.deepcopy(self.head)
                self.quantile_derivative_head = copy.deepcopy(self.head)
        else:
            self.quantile_scale_head = None
            self.quantile_height_head = None
            self.quantile_derivative_head = None
        if self.config.state_conditioning == "charge-spin":
            template_elements = tuple(int(value) for value in template.elements)
            if template_elements != tuple(self.config.elements):
                raise ValueError(
                    "state-conditioned quantile adapter requires configured "
                    "elements to match the template"
                )
            self.state_adapter = nn.Parameter(
                torch.zeros(
                    3,
                    len(template_elements),
                    int(template.maximum_shells),
                    2,
                    dtype=torch.float32,
                    device=template.offsets.device,
                )
            )
        else:
            self.register_parameter("state_adapter", None)
        self._electronic_state: torch.Tensor | None = None
        tie_labels = torch.empty(0, dtype=torch.long, device=template.offsets.device)
        self.direct_spoke_tie_count = 0
        if self.config.tie_direct_spoke_evaluations:
            directions = template.offsets / torch.linalg.vector_norm(
                template.offsets, dim=-1, keepdim=True
            ).clamp_min(1.0e-14)
            evaluation_directions = directions[self.radial_map.evaluation_points]
            groups: dict[tuple[int, float, float, float], int] = {}
            labels = []
            for block, direction in zip(
                self.radial_map.evaluation_blocks.detach().cpu().tolist(),
                evaluation_directions.detach().cpu().tolist(),
                strict=True,
            ):
                key = (
                    int(block),
                    round(float(direction[0]), 12),
                    round(float(direction[1]), 12),
                    round(float(direction[2]), 12),
                )
                labels.append(groups.setdefault(key, len(groups)))
            tie_labels = torch.as_tensor(
                labels,
                dtype=torch.long,
                device=template.offsets.device,
            )
            self.direct_spoke_tie_count = len(groups)
        self.register_buffer(
            "_direct_spoke_tie_labels",
            tie_labels,
            persistent=False,
        )
        if self.config.enable_frame_rotation and not self.config.direct_spokes:
            if self.config.frame_mode == "global-sg1":
                self.frame_head = AtomwiseGlobalSG1Frame(
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "global-sg1-two-vector":
                self.frame_head = AtomwiseGlobalSG1TwoVectorFrame(
                    widths[1],
                    output_scale=self.config.frame_output_scale,
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "global-sg1-legacy-two-vector":
                self.frame_head = AtomwiseGlobalSG1LegacyTwoVectorFrame(
                    widths[1],
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "learned-l2-salt":
                self.frame_head = AtomwiseLearnedL2SaltFrame(
                    widths[2],
                    output_scale=self.config.frame_output_scale,
                    degeneracy_tau=self.config.frame_learned_degeneracy_tau,
                    laboratory_salt_scale=(self.config.frame_laboratory_salt_scale),
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "salted-two-vector":
                self.frame_head = AtomwiseSaltedTwoVectorFrame(
                    widths[1],
                    output_scale=self.config.frame_output_scale,
                    degeneracy_tau=self.config.frame_gs_degeneracy_tau,
                    laboratory_salt_scale=self.config.frame_gs_salt_scale,
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "legacy-two-vector":
                self.frame_head = AtomwiseLegacyTwoVectorFrame(
                    widths[1],
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "canonical-two-vector":
                self.frame_head = AtomwiseCanonicalTwoVectorFrame(
                    widths[1],
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "canonical-seeded-two-vector":
                self.frame_head = AtomwiseCanonicalSeededTwoVectorFrame(
                    widths[0],
                    output_scale=self.config.frame_output_scale,
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "canonical-quaternion":
                self.frame_head = AtomwiseCanonicalQuaternionFrame(
                    widths[0],
                    output_scale=self.config.frame_output_scale,
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "canonical-l2":
                self.frame_head = AtomwiseCanonicalL2Frame(
                    widths[0],
                    output_scale=self.config.frame_output_scale,
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "sg1-l2":
                self.frame_head = AtomwiseSG1L2Frame(
                    widths[2],
                    sg1_scale=self.config.frame_seed_scale,
                    output_scale=self.config.frame_output_scale,
                    degeneracy_tau=self.config.frame_sg1_degeneracy_tau,
                    laboratory_salt_scale=(self.config.frame_laboratory_salt_scale),
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "reference-free-l1-l2":
                self.frame_head = AtomwiseReferenceFreeFrame(
                    widths[0],
                    widths[1],
                    widths[2],
                    cutoff_bohr=(self.config.cutoff_angstrom / 0.529177210903),
                    strength_threshold=self.config.frame_symmetry_threshold,
                    absolute_strength_floor=self.config.frame_moment_absolute_floor,
                    seed_scale=self.config.frame_seed_scale,
                    output_scale=self.config.frame_output_scale,
                    moment_channels=self.config.frame_moment_channels,
                    moment_hierarchy=self.config.frame_moment_hierarchy,
                    degeneracy_threshold=(self.config.frame_degeneracy_threshold),
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "atom-feature-l1-l2":
                self.frame_head = AtomwiseFeatureL1L2Frame(
                    widths[0],
                    widths[1],
                    widths[2],
                    degeneracy_threshold=(self.config.frame_degeneracy_threshold),
                    epsilon=self.config.frame_epsilon,
                    eigenline_gauge=self.config.frame_eigenline_gauge,
                    absolute_strength_floor=self.config.frame_moment_absolute_floor,
                )
            elif self.config.frame_mode == "reference-free-lie":
                self.frame_head = AtomwiseReferenceFreeLieFrame(
                    widths[0],
                    widths[1],
                    widths[2],
                    cutoff_bohr=(self.config.cutoff_angstrom / 0.529177210903),
                    strength_threshold=self.config.frame_symmetry_threshold,
                    seed_scale=self.config.frame_seed_scale,
                    output_scale=self.config.frame_output_scale,
                    maximum_angle_degrees=(self.config.frame_maximum_angle_degrees),
                    moment_channels=self.config.frame_moment_channels,
                    moment_hierarchy=self.config.frame_moment_hierarchy,
                    degeneracy_threshold=(self.config.frame_degeneracy_threshold),
                    epsilon=self.config.frame_epsilon,
                )
            elif self.config.frame_mode == "l1-lie":
                self.frame_head = AtomwiseL1ResidualRotation(
                    widths[0],
                    widths[1],
                    maximum_angle_degrees=(self.config.frame_maximum_angle_degrees),
                    output_scale=self.config.frame_output_scale,
                )
            elif self.config.frame_mode == "symmetry-gated-lie":
                self.frame_head = AtomwiseSymmetryGatedResidualRotation(
                    widths[0],
                    widths[1],
                    cutoff_bohr=(self.config.cutoff_angstrom / 0.529177210903),
                    maximum_angle_degrees=(self.config.frame_maximum_angle_degrees),
                    symmetry_threshold=self.config.frame_symmetry_threshold,
                    output_scale=self.config.frame_output_scale,
                )
            elif self.config.frame_mode == "equivariant-two-vector":
                self.frame_head = AtomwiseEquivariantTwoVectorFrame(
                    widths[0],
                    widths[1],
                    epsilon=self.config.frame_epsilon,
                )
            else:
                self.frame_head = AtomwiseTwoVectorFrame(
                    widths[1],
                    epsilon=self.config.frame_epsilon,
                )
        else:
            self.frame_head = None
        if self.config.direct_spokes:
            self.direct_spoke_field = nn.Parameter(
                torch.zeros(
                    len(self.radial_map.evaluation_points),
                    dtype=torch.float32,
                    device=template.offsets.device,
                )
            )
            if self.config.enable_frame_rotation:
                identity_vectors = torch.zeros(
                    len(template.atomic_numbers),
                    2,
                    3,
                    dtype=torch.float32,
                    device=template.offsets.device,
                )
                identity_vectors[:, 0, 0] = 1.0
                identity_vectors[:, 1, 1] = 1.0
                self.direct_frame_vectors = nn.Parameter(identity_vectors)
            else:
                self.register_parameter("direct_frame_vectors", None)
            for name, parameter in self.named_parameters():
                parameter.requires_grad_(name in {"direct_spoke_field", "direct_frame_vectors"})
        else:
            self.register_parameter("direct_spoke_field", None)
            self.register_parameter("direct_frame_vectors", None)
        self.measure_head = (
            HubResidualXCMeasureHead(template, self.config)
            if (
                self.config.xc_reweight_mode != "none"
                and (
                    not self.config.direct_xc_reweights or self.config.condition_direct_xc_reweights
                )
            )
            else None
        )
        if self.config.direct_xc_reweights:
            self.direct_xc_reweight_logits = nn.Parameter(
                torch.zeros(
                    len(template.offsets),
                    dtype=torch.float32,
                    device=template.offsets.device,
                )
            )
        else:
            self.register_parameter("direct_xc_reweight_logits", None)
        self.residual_energy_head = (
            HubGridPooledResidualEnergy(
                template,
                self.config,
                backbone=self.backbone,
            )
            if self.config.residual_energy_mode != "none"
            else None
        )
        # The exact split-force path differentiates a controller JVP with
        # respect to every trainable affine parameter.  Native fused
        # LayerNorm has an incorrect mixed rule on supported PyTorch builds;
        # install the qualified composable primitive on decoder norms too.
        from model.pbe_operator.chunked_linear import (
            install_composable_layer_norms,
        )

        install_composable_layer_norms(self)
        if self.config.irrep_norm_mode != "clamp":
            for module in self.modules():
                if isinstance(module, (DirectCDFSpokeHead, HubSpokeTensorProductHead)):
                    module.normalization_mode = self.config.irrep_norm_mode
                    module.normalization_floor = float(self.config.irrep_norm_floor)

    def _direct_xc_measure(
        self,
        batch_size: int | None = None,
        residual_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return positive per-point weights from a table plus optional response."""

        logits = self.direct_xc_reweight_logits
        if logits is None:
            raise RuntimeError("direct XC measure is inactive")
        if residual_logits is not None:
            if residual_logits.ndim == 2:
                logits = logits.unsqueeze(0) + residual_logits
            else:
                logits = logits + residual_logits
        elif batch_size is not None:
            logits = logits.unsqueeze(0).expand(batch_size, -1)
        if self.config.xc_reweight_mode == "unbounded":
            ratio = torch.exp(logits)
        elif self.config.xc_reweight_mode == "bounded":
            probability = (1.0 - self.config.minimum_xc_reweight) / (
                self.config.maximum_xc_reweight - self.config.minimum_xc_reweight
            )
            shift = math.log(probability / (1.0 - probability))
            ratio = self.config.minimum_xc_reweight + (
                self.config.maximum_xc_reweight - self.config.minimum_xc_reweight
            ) * torch.sigmoid(logits + shift)
        else:  # pragma: no cover - construction contract
            raise RuntimeError("direct XC measure has no positivity map")
        return ratio, logits

    def _rotated_directions(
        self,
        features: list[torch.Tensor] | None,
        positions: torch.Tensor,
        template: ClassicalGridTemplate | Any,
        fallback_direction: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        canonical = (
            template.point_directions
            if hasattr(template, "point_directions")
            else template.offsets
            / torch.linalg.vector_norm(
                template.offsets,
                dim=-1,
                keepdim=True,
            ).clamp_min(1.0e-14)
        )
        if not self.config.enable_frame_rotation:
            empty = canonical.new_ones(len(template.atomic_numbers))
            return fallback_direction, {
                "frame_first_norm": empty,
                "frame_second_norm": empty,
                "frame_quality": empty,
                "frame_orthogonality_error": empty.new_zeros(empty.shape),
                "frame_determinant": empty,
                "frame_rotation_angle": empty.new_zeros(empty.shape),
            }
        if self.direct_frame_vectors is not None:
            vectors = self.direct_frame_vectors.to(torch.float64)
            frame, diagnostics = two_vector_rotation_frame(
                vectors[:, 0],
                vectors[:, 1],
                epsilon=self.config.frame_epsilon,
            )
        else:
            if features is None or self.frame_head is None:
                raise RuntimeError("learned frame requires hub features")
            if isinstance(self.frame_head, AtomwiseL1ResidualRotation):
                frame, diagnostics = self.frame_head(features[0], features[1])
            elif isinstance(self.frame_head, AtomwiseEquivariantTwoVectorFrame):
                frame, diagnostics = self.frame_head(features[0], features[1])
            elif isinstance(
                self.frame_head,
                (
                    AtomwiseCanonicalSeededTwoVectorFrame,
                    AtomwiseCanonicalQuaternionFrame,
                    AtomwiseCanonicalL2Frame,
                ),
            ):
                frame, diagnostics = self.frame_head(features[0])
            elif isinstance(
                self.frame_head,
                (
                    AtomwiseGlobalSG1Frame,
                    AtomwiseGlobalSG1TwoVectorFrame,
                    AtomwiseSG1L2Frame,
                ),
            ):
                feature = (
                    features[1]
                    if isinstance(self.frame_head, AtomwiseGlobalSG1TwoVectorFrame)
                    else features[2]
                )
                frame, diagnostics = self.frame_head(feature, positions, template.atomic_numbers)
            elif isinstance(
                self.frame_head,
                (AtomwiseReferenceFreeFrame, AtomwiseReferenceFreeLieFrame),
            ):
                frame, diagnostics = self.frame_head(
                    features[0],
                    features[1],
                    features[2],
                    positions,
                    template.atomic_numbers,
                )
            elif isinstance(self.frame_head, AtomwiseFeatureL1L2Frame):
                frame, diagnostics = self.frame_head(
                    features[0], features[1], features[2]
                )
            elif isinstance(self.frame_head, AtomwiseSymmetryGatedResidualRotation):
                frame, diagnostics = self.frame_head(features[0], features[1], positions)
            else:
                frame, diagnostics = self.frame_head(features[1])
        if isinstance(self.frame_head, AtomwiseReferenceFreeFrame) and getattr(
            template, "symmetry_operator_expanded", False
        ):
            parent = template.parent_atoms
            kind = template.symmetry_orientation_kind
            sample = template.symmetry_orientation_sample
            local = canonical.to(frame)
            oriented = torch.einsum("pij,pj->pi", frame[parent], local)
            axis_local = torch.einsum(
                "pij,pj->pi",
                template.symmetry_axis_rotations[
                    sample.clamp_max(template.symmetry_axis_rotations.shape[0] - 1)
                ].to(frame),
                local,
            )
            axis = torch.einsum("pij,pj->pi", frame[parent], axis_local)
            isotropic = torch.einsum(
                "pij,pj->pi",
                template.symmetry_isotropic_rotations[
                    sample.clamp_max(template.symmetry_isotropic_rotations.shape[0] - 1)
                ].to(frame),
                local,
            )
            direction = torch.where(
                (kind == 0)[:, None],
                oriented,
                torch.where((kind == 1)[:, None], axis, isotropic),
            )
            gate1 = diagnostics["frame_axis_gate"][parent]
            gate2 = diagnostics["frame_transverse_gate"][parent]
            if self.config.frame_axis_to_isotropic:
                operator_multiplier = torch.where(
                    kind == 0, gate2,
                    torch.where(kind == 1, torch.zeros_like(gate2),
                                (1.0 - gate2) / float(template.symmetry_isotropic_samples)),
                )
            else:
                operator_multiplier = torch.where(
                    kind == 0,
                    gate1 * gate2,
                    torch.where(
                        kind == 1,
                        gate1 * (1.0 - gate2) / float(template.symmetry_axis_samples),
                        (1.0 - gate1) / float(template.symmetry_isotropic_samples),
                    ),
                )
            diagnostics = diagnostics | {
                "symmetry_operator_multiplier": operator_multiplier,
                "symmetry_oriented_fraction": (
                    diagnostics["frame_transverse_gate"]
                    if self.config.frame_axis_to_isotropic
                    else diagnostics["frame_axis_gate"] * diagnostics["frame_transverse_gate"]),
                "symmetry_axis_fraction": (
                    torch.zeros_like(diagnostics["frame_axis_gate"])
                    if self.config.frame_axis_to_isotropic
                    else diagnostics["frame_axis_gate"] * (1.0 - diagnostics["frame_transverse_gate"])),
                "symmetry_isotropic_fraction": (
                    1.0 - diagnostics["frame_transverse_gate"]
                    if self.config.frame_axis_to_isotropic
                    else 1.0 - diagnostics["frame_axis_gate"]),
            }
        else:
            if self._compact_spoke_rotation and self._point_to_spoke.numel():
                spoke_direction = torch.einsum(
                    "aij,adj->adi",
                    frame,
                    self._canonical_spoke_directions.to(frame),
                )
                direction = spoke_direction.flatten(0, 1).index_select(
                    0,
                    self._point_to_spoke,
                )
            else:
                direction = torch.einsum(
                    "pij,pj->pi",
                    frame[template.parent_atoms],
                    canonical.to(frame),
                )
        return direction.to(template.offsets), diagnostics

    def _rotated_directions_batch(
        self,
        features: list[torch.Tensor] | None,
        positions: torch.Tensor,
        template: ClassicalGridTemplate | Any,
        batch_size: int,
        fallback_direction: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        canonical = (
            template.point_directions
            if hasattr(template, "point_directions")
            else template.offsets
            / torch.linalg.vector_norm(
                template.offsets,
                dim=-1,
                keepdim=True,
            ).clamp_min(1.0e-14)
        )
        if not self.config.enable_frame_rotation:
            empty = canonical.new_ones(batch_size, len(template.atomic_numbers))
            return fallback_direction.unsqueeze(0).expand(batch_size, -1, -1), {
                "frame_first_norm": empty,
                "frame_second_norm": empty,
                "frame_quality": empty,
                "frame_orthogonality_error": empty.new_zeros(empty.shape),
                "frame_determinant": empty,
                "frame_rotation_angle": empty.new_zeros(empty.shape),
            }
        if self.direct_frame_vectors is not None:
            vectors = self.direct_frame_vectors.to(torch.float64)
            frame, local = two_vector_rotation_frame(
                vectors[:, 0],
                vectors[:, 1],
                epsilon=self.config.frame_epsilon,
            )
            frame = frame.unsqueeze(0).expand(batch_size, -1, -1, -1)
            diagnostics = {
                name: value.unsqueeze(0).expand(batch_size, -1) for name, value in local.items()
            }
        else:
            if features is None or self.frame_head is None:
                raise RuntimeError("learned frame requires hub features")
            if isinstance(self.frame_head, AtomwiseL1ResidualRotation):
                frame, diagnostics = self.frame_head(features[0], features[1])
            elif isinstance(self.frame_head, AtomwiseEquivariantTwoVectorFrame):
                frame, diagnostics = self.frame_head(features[0], features[1])
            elif isinstance(
                self.frame_head,
                (
                    AtomwiseCanonicalSeededTwoVectorFrame,
                    AtomwiseCanonicalQuaternionFrame,
                    AtomwiseCanonicalL2Frame,
                ),
            ):
                frame, diagnostics = self.frame_head(features[0])
            elif isinstance(
                self.frame_head,
                (
                    AtomwiseGlobalSG1Frame,
                    AtomwiseGlobalSG1TwoVectorFrame,
                    AtomwiseSG1L2Frame,
                ),
            ):
                feature = (
                    features[1]
                    if isinstance(self.frame_head, AtomwiseGlobalSG1TwoVectorFrame)
                    else features[2]
                )
                frame, diagnostics = self.frame_head(feature, positions, template.atomic_numbers)
            elif isinstance(
                self.frame_head,
                (AtomwiseReferenceFreeFrame, AtomwiseReferenceFreeLieFrame),
            ):
                frame, diagnostics = self.frame_head(
                    features[0],
                    features[1],
                    features[2],
                    positions,
                    template.atomic_numbers,
                )
            elif isinstance(self.frame_head, AtomwiseFeatureL1L2Frame):
                frame, diagnostics = self.frame_head(
                    features[0], features[1], features[2]
                )
            elif isinstance(self.frame_head, AtomwiseSymmetryGatedResidualRotation):
                frame, diagnostics = self.frame_head(features[0], features[1], positions)
            else:
                frame, diagnostics = self.frame_head(features[1])
        if isinstance(self.frame_head, AtomwiseReferenceFreeFrame) and getattr(
            template, "symmetry_operator_expanded", False
        ):
            parent = template.parent_atoms
            kind = template.symmetry_orientation_kind
            sample = template.symmetry_orientation_sample
            local = canonical.to(frame)
            oriented = torch.einsum("bpij,pj->bpi", frame[:, parent], local)
            axis_local = torch.einsum(
                "pij,pj->pi",
                template.symmetry_axis_rotations[
                    sample.clamp_max(template.symmetry_axis_rotations.shape[0] - 1)
                ].to(frame),
                local,
            )
            axis = torch.einsum("bpij,pj->bpi", frame[:, parent], axis_local)
            isotropic = torch.einsum(
                "pij,pj->pi",
                template.symmetry_isotropic_rotations[
                    sample.clamp_max(template.symmetry_isotropic_rotations.shape[0] - 1)
                ].to(frame),
                local,
            )[None].expand(frame.shape[0], -1, -1)
            direction = torch.where(
                (kind == 0)[None, :, None],
                oriented,
                torch.where((kind == 1)[None, :, None], axis, isotropic),
            )
            gate1 = diagnostics["frame_axis_gate"][:, parent]
            gate2 = diagnostics["frame_transverse_gate"][:, parent]
            if self.config.frame_axis_to_isotropic:
                operator_multiplier = torch.where(
                    (kind == 0)[None], gate2,
                    torch.where((kind == 1)[None], torch.zeros_like(gate2),
                                (1.0 - gate2) / float(template.symmetry_isotropic_samples)),
                )
            else:
                operator_multiplier = torch.where(
                    (kind == 0)[None],
                    gate1 * gate2,
                    torch.where(
                        (kind == 1)[None],
                        gate1 * (1.0 - gate2) / float(template.symmetry_axis_samples),
                        (1.0 - gate1) / float(template.symmetry_isotropic_samples),
                    ),
                )
            diagnostics = diagnostics | {
                "symmetry_operator_multiplier": operator_multiplier,
                "symmetry_oriented_fraction": (
                    diagnostics["frame_transverse_gate"]
                    if self.config.frame_axis_to_isotropic
                    else diagnostics["frame_axis_gate"] * diagnostics["frame_transverse_gate"]),
                "symmetry_axis_fraction": (
                    torch.zeros_like(diagnostics["frame_axis_gate"])
                    if self.config.frame_axis_to_isotropic
                    else diagnostics["frame_axis_gate"] * (1.0 - diagnostics["frame_transverse_gate"])),
                "symmetry_isotropic_fraction": (
                    1.0 - diagnostics["frame_transverse_gate"]
                    if self.config.frame_axis_to_isotropic
                    else 1.0 - diagnostics["frame_axis_gate"]),
            }
        else:
            if self._compact_spoke_rotation and self._point_to_spoke.numel():
                spoke_direction = torch.einsum(
                    "baij,adj->badi",
                    frame,
                    self._canonical_spoke_directions.to(frame),
                )
                direction = spoke_direction.flatten(1, 2).index_select(
                    1,
                    self._point_to_spoke,
                )
            else:
                direction = torch.einsum(
                    "bpij,pj->bpi",
                    frame[:, template.parent_atoms],
                    canonical.to(frame),
                )
        return direction.to(template.offsets), diagnostics

    def set_active_degree(self, degree: int) -> None:
        for head in (
            self.head,
            self.direct_quantile_head,
            self.quantile_scale_head,
            self.quantile_height_head,
            self.quantile_derivative_head,
        ):
            if head is not None:
                head.set_active_degree(degree)

    def set_rotation_activation(self, value: float) -> None:
        """Set the externally scheduled residual-Lie rotation amplitude."""

        if isinstance(
            self.frame_head,
            (
                AtomwiseL1ResidualRotation,
                AtomwiseSG1L2Frame,
                AtomwiseReferenceFreeFrame,
                AtomwiseSymmetryGatedResidualRotation,
            ),
        ):
            self.frame_head.set_activation(value)

    def set_gs_salt_multiplier(self, value: float) -> None:
        """Set the deterministic salted-G--S homotopy multiplier."""

        if isinstance(self.frame_head, AtomwiseSaltedTwoVectorFrame):
            self.frame_head.set_salt_multiplier(value)

    def set_grid_head_only_trainable(self) -> tuple[str, ...]:
        """Freeze the geometry encoder and release only grid readouts.

        Geometry derivatives through the frozen backbone remain active.  The
        released modules jointly define the continuous radial quantile fields
        and the learned atomwise global rotation; no Equiformer parameter is
        optimized in this mode.
        """

        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for module in (
            self.head,
            self.direct_quantile_head,
            self.quantile_scale_head,
            self.quantile_height_head,
            self.quantile_derivative_head,
            self.radial_map,
            self.frame_head,
        ):
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        return tuple(name for name, parameter in self.named_parameters() if parameter.requires_grad)

    def set_degree_mask(self, enabled_degrees: tuple[int, ...] | list[int] | None) -> None:
        """Forward the non-persistent sector mask to the spoke head."""

        for head in (
            self.head,
            self.direct_quantile_head,
            self.quantile_scale_head,
            self.quantile_height_head,
            self.quantile_derivative_head,
        ):
            if head is not None:
                head.set_degree_mask(enabled_degrees)

    def set_capture_static_controls(self, enabled: bool = True) -> None:
        """Freeze inference-only angular controls for CUDA graph capture."""

        for head in (
            self.head,
            self.direct_quantile_head,
            self.quantile_scale_head,
            self.quantile_height_head,
            self.quantile_derivative_head,
        ):
            if head is not None:
                head.set_capture_static_controls(enabled)

    def _project_direct_spoke_field(self) -> torch.Tensor:
        """Enforce isotropic direct-oracle increments on protected shells."""

        if self.direct_spoke_field is None:
            raise RuntimeError("direct spoke projection requires direct-spoke mode")
        if self.head is None:
            raise RuntimeError("direct spoke projection requires a slot head")
        field = self.direct_spoke_field
        if self._direct_spoke_tie_labels.numel():
            labels = self._direct_spoke_tie_labels
            sums = _segment_sum(
                field,
                labels,
                self.direct_spoke_tie_count,
            )
            counts = _segment_sum(
                torch.ones_like(field),
                labels,
                self.direct_spoke_tie_count,
            )
            field = (sums / counts.clamp_min(1.0))[labels]
        blocks = self.radial_map.evaluation_blocks
        block_count = len(self.head.block_slots)
        sums = _segment_sum(field, blocks, block_count)
        counts = _segment_sum(
            torch.ones_like(field),
            blocks,
            block_count,
        )
        isotropic = sums / counts.clamp_min(1.0)
        anisotropic = self.head.anisotropic_block_mask[blocks]
        return torch.where(
            anisotropic,
            field,
            isotropic[blocks],
        )

    def _frame_ids(self, positions: torch.Tensor) -> torch.Tensor:
        """Identify an exact memorization frame without entering the force path."""

        if not self.config.enable_frame_id_embedding:
            raise RuntimeError("frame-ID conditioning is disabled")
        references = self._frame_id_reference_positions
        values = positions.detach().to(references)
        if values.ndim == 2:
            distance = (references - values[None]).square().mean(dim=(-2, -1))
            return distance.argmin()
        if values.ndim == 3:
            distance = (values[:, None] - references[None]).square().mean(dim=(-2, -1))
            return distance.argmin(dim=-1)
        raise ValueError("frame-ID positions must have shape [atoms,3] or [batch,atoms,3]")

    def _condition_frame_features(
        self,
        features: list[torch.Tensor],
        positions: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """Apply per-frame invariant latents to the shared equivariant features."""

        if not self.config.enable_frame_id_embedding:
            return features, None
        frame_ids = self._frame_ids(positions)
        conditioned = []
        for degree, feature in enumerate(features):
            latent = self.frame_id_embeddings[degree][frame_ids].to(feature)
            if positions.ndim == 2:
                latent = latent[None, :, None]
            else:
                latent = latent[:, None, :, None]
            if degree == 0:
                conditioned.append(feature + latent)
            else:
                conditioned.append(feature * (1.0 + latent))
        return conditioned, frame_ids

    def _mix_canonical_components(
        self,
        features: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Expose labelled body-axis components to all controller readouts."""

        if not self.config.canonical_feature_mixing:
            return features
        mixed = [features[0]]
        for degree, feature in enumerate(features[1:], start=1):
            matrix = self.canonical_component_mixers[degree - 1].to(feature)
            mixed.append(torch.einsum("...cm,cmn->...cn", feature, matrix))
        return mixed

    def set_electronic_state(
        self,
        value: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Set constant ``[charge, 2S]`` metadata for subsequent grid calls."""

        previous = self._electronic_state
        if value is None:
            self._electronic_state = None
            return previous
        state = torch.as_tensor(value, dtype=torch.float32)
        if state.ndim not in {1, 2} or state.shape[-1] != 2:
            raise ValueError("electronic state must have shape [2] or [batch,2]")
        self._electronic_state = state
        return previous

    def _apply_state_conditioning(
        self,
        spoke_field: torch.Tensor,
        template: ClassicalGridTemplate | Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add a zero-initialized element/shell charge-spin correction."""

        if self.state_adapter is None:
            return spoke_field, spoke_field.new_zeros(())
        state = self._electronic_state
        if state is None:
            state = spoke_field.new_zeros(
                (spoke_field.shape[0], 2) if spoke_field.ndim == 3 else (2,),
            )
        else:
            state = state.to(device=spoke_field.device, dtype=spoke_field.dtype)
        point_elements = template.atom_element_indices[template.parent_atoms]
        point_shells = template.point_shells
        adapter = self.state_adapter.to(spoke_field)
        if spoke_field.ndim == 2:
            if state.ndim != 1:
                raise ValueError("unbatched grid requires one charge/spin row")
            element_shell = torch.einsum("fesk,k->fes", adapter, state)
            correction = element_shell[:, point_elements, point_shells]
        elif spoke_field.ndim == 3:
            if state.ndim == 1:
                state = state[None].expand(spoke_field.shape[0], -1)
            if state.shape[0] != spoke_field.shape[0]:
                raise ValueError("charge/spin batch does not match grid batch")
            element_shell = torch.einsum("fesk,bk->bfes", adapter, state)
            correction = element_shell[:, :, point_elements, point_shells]
        else:  # pragma: no cover - caller contract
            raise ValueError("quantile spoke fields must be batched or unbatched")
        correction = self.config.state_conditioning_scale * correction
        return spoke_field + correction, correction.square().mean().sqrt()

    def forward(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate | Any,
        *,
        parent_offsets: torch.Tensor | None = None,
        cell: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if positions.ndim == 3:
            return self.forward_batch(
                positions,
                template,
                parent_offsets=parent_offsets,
                cell=cell,
            )
        offsets = template.offsets if parent_offsets is None else parent_offsets
        fallback_direction = (
            offsets
            if self.config.enable_frame_rotation
            else offsets
            / torch.linalg.vector_norm(
                offsets,
                dim=-1,
                keepdim=True,
            ).clamp_min(1.0e-14)
        )
        features = None
        if self.direct_spoke_field is None:
            if cell is None:
                features = self.backbone.hub_features(
                    positions, template.atomic_numbers
                )[: self.config.l_max + 1]
            else:
                features = self.backbone.hub_features(
                    positions,
                    template.atomic_numbers,
                    cell_bohr=cell,
                )[: self.config.l_max + 1]
            features, frame_ids = self._condition_frame_features(
                features,
                positions,
            )
            features = self._mix_canonical_components(features)
        else:
            frame_ids = None
        direction, frame_diagnostics = self._rotated_directions(
            features,
            positions,
            template,
            fallback_direction,
        )
        if self.direct_spoke_field is None:
            assert features is not None
            direct_scale = None
            direct_parameters = None
            if self.config.quantile_direct_parameters:
                assert self.direct_quantile_head is not None
                spoke_points = self.radial_map.scale_evaluation_points
                parameter_flat, head_diagnostics = self.direct_quantile_head(
                    features,
                    direction[spoke_points],
                    self.radial_map.scale_evaluation_atoms,
                )
                if parameter_flat.ndim == 3 and parameter_flat.shape[0] == 1:
                    parameter_flat = parameter_flat.squeeze(0)
                direct_parameters = _unpack_valid_spoke_rows(
                    parameter_flat,
                    self.radial_map.scale_structured_valid_mask,
                    row_dim=-2,
                )
                scale_by_l = head_diagnostics["spoke_outputs_by_l"][..., 0]
                if scale_by_l.ndim == 3 and scale_by_l.shape[1] == 1:
                    scale_by_l = scale_by_l.squeeze(1)
                scale_by_l = _unpack_valid_spoke_rows(
                    scale_by_l,
                    self.radial_map.scale_structured_valid_mask,
                    row_dim=-1,
                )
                point_by_l = template.pack_structured(
                    scale_by_l[..., None].expand(-1, -1, -1, template.maximum_shells)
                )
                head_diagnostics = head_diagnostics | {
                    "direct_cdf_outputs_by_l": head_diagnostics["spoke_outputs_by_l"],
                    "spoke_outputs_by_l": point_by_l,
                }
                spoke_field = point_by_l.sum(dim=0)
            else:
                assert self.head is not None
                primary_field, head_diagnostics = self.head(
                    features,
                    direction,
                    template.parent_atoms,
                    self.radial_map.evaluation_points,
                    self.radial_map.evaluation_blocks,
                )
            if (
                self.config.radial_chart == "quantile"
                and not self.config.quantile_direct_parameters
            ):
                assert self.quantile_derivative_head is not None
                if self.quantile_scale_head is not None:
                    direct_scale_flat, scale_diagnostics = self.quantile_scale_head(
                        features,
                        direction,
                        template.parent_atoms,
                        self.radial_map.scale_evaluation_points,
                        self.radial_map.scale_evaluation_atoms,
                    )
                    if direct_scale_flat.ndim == 2 and direct_scale_flat.shape[0] == 1:
                        direct_scale_flat = direct_scale_flat.squeeze(0)
                    direct_scale = _unpack_valid_spoke_rows(
                        direct_scale_flat,
                        self.radial_map.scale_structured_valid_mask,
                        row_dim=-1,
                    )
                    height_field = primary_field
                    height_diagnostics = head_diagnostics
                else:
                    direct_scale_flat = None
                    scale_diagnostics = head_diagnostics
                    assert self.quantile_height_head is not None
                    height_field, height_diagnostics = self.quantile_height_head(
                        features,
                        direction,
                        template.parent_atoms,
                        self.radial_map.evaluation_points,
                        self.radial_map.evaluation_blocks,
                    )
                derivative_field, derivative_diagnostics = self.quantile_derivative_head(
                    features,
                    direction,
                    template.parent_atoms,
                    self.radial_map.evaluation_points,
                    self.radial_map.evaluation_blocks,
                )
                scale_point_field = (
                    primary_field
                    if direct_scale is None
                    else template.pack_structured(
                        direct_scale[..., None].expand(
                            -1,
                            -1,
                            template.maximum_shells,
                        )
                    )
                )
                spoke_field = torch.stack(
                    (scale_point_field, height_field, derivative_field),
                    dim=0,
                )
                head_diagnostics = head_diagnostics | {
                    "quantile_scale_spoke_outputs_by_l": scale_diagnostics["spoke_outputs_by_l"],
                    "quantile_height_spoke_outputs_by_l": height_diagnostics["spoke_outputs_by_l"],
                    "quantile_derivative_spoke_outputs_by_l": derivative_diagnostics[
                        "spoke_outputs_by_l"
                    ],
                }
            else:
                if not self.config.quantile_direct_parameters:
                    spoke_field = primary_field
        else:
            spoke_field = self._project_direct_spoke_field()
            direct_scale = None
            direct_parameters = None
            zeros = spoke_field.new_zeros(self.config.l_max + 1)
            head_diagnostics = {
                "spoke_outputs_by_l": torch.cat(
                    (
                        spoke_field[None],
                        spoke_field.new_zeros(self.config.l_max, len(spoke_field)),
                    ),
                    dim=0,
                ),
                "hub_feature_rms_by_l": zeros,
                "tp_weight_rms_by_l": zeros,
                "inactive_tp_fraction_by_l": zeros,
                "active_l_max": zeros.reshape(-1)[0] * 0 + float(self.config.l_max),
                "resolution_allowed_l": zeros,
            }
        if direct_parameters is None:
            spoke_field, state_correction_rms = self._apply_state_conditioning(
                spoke_field,
                template,
            )
        else:
            state_correction_rms = direct_parameters.new_zeros(())
        # Cross into physical algebra before the radial pushforward,
        # Jacobian, coordinates, and quadrature weights are constructed.
        physical_spoke_field = spoke_field.to(dtype=offsets.dtype)
        physical_direct_scale = None if direct_scale is None else direct_scale.to(offsets)
        physical_direct_parameters = (
            None if direct_parameters is None else direct_parameters.to(offsets)
        )
        if physical_direct_scale is not None and self.state_adapter is not None:
            # State conditioning retains its historical shell-resolved scale
            # adapter.  Only that optional additive adapter is pooled; the
            # geometry-predicted scale itself is a direct spoke value.
            structured_scale = template.unpack_physical(physical_spoke_field[0])
            valid = template.structured_valid_mask.to(structured_scale)
            physical_direct_scale = (structured_scale * valid).sum(dim=-1) / valid.sum(
                dim=-1
            ).clamp_min(1.0)
        if self.config.radial_chart == "quantile":
            if physical_direct_parameters is not None:
                radius, raw_weights, radial = self.radial_map.forward_direct(
                    physical_direct_parameters, template
                )
            else:
                radius, raw_weights, radial = self.radial_map(
                    physical_spoke_field,
                    template,
                    direct_scale=physical_direct_scale,
                )
        else:
            radius, raw_weights, radial = self.radial_map(
                physical_spoke_field,
                template,
            )
        coordinates = positions[template.parent_atoms] + radius[:, None] * direction
        measure_diagnostics: dict[str, torch.Tensor] = {}
        if self.direct_xc_reweight_logits is not None:
            residual_logits = None
            if self.measure_head is not None:
                assert features is not None
                _, residual_logits = self.measure_head(
                    features,
                    radius,
                    raw_weights,
                    direction,
                    template.parent_atoms,
                    len(template.atomic_numbers),
                )
            raw_multiplier, measure_logits = self._direct_xc_measure(
                residual_logits=residual_logits,
            )
            measure_diagnostics = {
                "raw_atomic_measure_multiplier": raw_multiplier,
                "atomic_measure_logits": measure_logits,
            }
        elif self.measure_head is not None:
            assert features is not None
            raw_multiplier, measure_logits = self.measure_head(
                features,
                radius,
                raw_weights,
                direction,
                template.parent_atoms,
                len(template.atomic_numbers),
            )
            measure_diagnostics = {
                "raw_atomic_measure_multiplier": raw_multiplier,
                "atomic_measure_logits": measure_logits,
            }
        residual_diagnostics: dict[str, torch.Tensor] = {}
        if self.residual_energy_head is not None:
            assert features is not None
            residual_energy, residual_diagnostics = self.residual_energy_head(
                features,
                radius,
                raw_weights,
                direction,
                positions,
                template.parent_atoms,
                template.atomic_numbers,
                cell=cell,
            )
            residual_diagnostics = residual_diagnostics | {
                "geometry_residual_energy": residual_energy,
            }
        own_by_l = head_diagnostics["spoke_outputs_by_l"][:, self.radial_map.own_rows]
        compact = HubSpokeGridDiagnostics(
            radius_displacement_rms=(radius - self.radial_map.reference_point_radius)
            .square()
            .mean()
            .sqrt(),
            log_jacobian_rms=torch.log(radial["radial_jacobian"].clamp_min(1.0e-30))
            .square()
            .mean()
            .sqrt(),
            minimum_jacobian=radial["radial_jacobian"].min(),
            maximum_jacobian=radial["radial_jacobian"].max(),
            spoke_rms_by_l=own_by_l.square().mean(dim=-1).sqrt(),
            tp_weight_rms_by_l=head_diagnostics["tp_weight_rms_by_l"],
            inactive_tp_fraction_by_l=head_diagnostics["inactive_tp_fraction_by_l"],
        )
        return (
            coordinates,
            raw_weights,
            radial
            | {
                "angular_jacobian": torch.ones_like(raw_weights),
                "atomic_measure_multiplier": torch.ones_like(raw_weights),
                "maximum_angular_displacement": positions.new_zeros(()),
                "maximum_rotation": frame_diagnostics["frame_rotation_angle"].max(),
                "minimum_frame_confidence": frame_diagnostics["frame_quality"].min(),
                "frame_first_norm": frame_diagnostics["frame_first_norm"],
                "frame_second_norm": frame_diagnostics["frame_second_norm"],
                "frame_quality": frame_diagnostics["frame_quality"],
                "frame_orthogonality_error": frame_diagnostics["frame_orthogonality_error"],
                "frame_determinant": frame_diagnostics["frame_determinant"],
                "frame_rotation_angle": frame_diagnostics["frame_rotation_angle"],
                "point_radial_field": (
                    physical_spoke_field[0, self.radial_map.own_rows]
                    if (
                        self.config.radial_chart == "quantile"
                        and not self.config.quantile_direct_parameters
                    )
                    else physical_spoke_field[self.radial_map.own_rows]
                ),
                "_rotated_point_directions": direction,
                "spoke_outputs_by_l": own_by_l,
                "_spoke_evaluation_outputs_by_l": head_diagnostics["spoke_outputs_by_l"],
                "hub_feature_rms_by_l": head_diagnostics["hub_feature_rms_by_l"],
                "tp_weight_rms_by_l": head_diagnostics["tp_weight_rms_by_l"],
                "inactive_tp_fraction_by_l": head_diagnostics["inactive_tp_fraction_by_l"],
                "active_l_max": head_diagnostics["active_l_max"],
                "resolution_allowed_l": head_diagnostics["resolution_allowed_l"],
                "frame_id": (
                    torch.full((), -1, dtype=torch.long, device=positions.device)
                    if frame_ids is None
                    else frame_ids
                ),
                "state_conditioning_correction_rms": state_correction_rms,
                "hub_spoke_summary": compact.as_dict(),
            }
            | {
                name: frame_diagnostics[name]
                for name in (
                    "frame_activation",
                    "frame_symmetry_discriminant",
                    "frame_raw_rotation_norm",
                    "frame_rotation_vector",
                    "frame_axis_strength",
                    "frame_transverse_strength",
                    "frame_axis_gate",
                    "frame_transverse_gate",
                    "frame_normalized_axis_strength",
                    "frame_normalized_transverse_strength",
                    "frame_principal_axis",
                    "frame_transverse_tensor",
                    "frame_seed_axis_strength",
                    "frame_seed_tensor_strength",
                    "frame_level2_tie_breaker",
                    "frame_level3_dummy",
                    "frame_degenerate",
                    "frame_sg1_discriminant",
                    "frame_laboratory_salt_gate",
                    "frame_unsalted_gram_determinant",
                    "frame_learned_first_norm",
                    "frame_learned_second_norm",
                    "frame_final_first_norm",
                    "frame_final_transverse_norm",
                    "frame_eigenline_strength",
                    "frame_positive_eigenline_strength",
                    "frame_negative_eigenline_strength",
                    "frame_positive_eigenline_fraction",
                    "frame_sg1_eigengap",
                    "frame_salted_sg1_eigengap",
                    "frame_final_eigengap",
                    "frame_learned_tensor_norm",
                    "frame_sg1_tensor_norm",
                    "frame_learned_to_sg1_ratio",
                    "frame_tensor_norm",
                    "symmetry_operator_multiplier",
                    "symmetry_oriented_fraction",
                    "symmetry_axis_fraction",
                    "symmetry_isotropic_fraction",
                )
                if name in frame_diagnostics
            }
            | measure_diagnostics
            | residual_diagnostics,
        )

    def forward_batch(
        self,
        positions: torch.Tensor,
        template: ClassicalGridTemplate | Any,
        *,
        parent_offsets: torch.Tensor | None = None,
        precomputed_features: list[torch.Tensor] | None = None,
        cell: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Vectorized geometry-to-grid map for homogeneous molecules.

        ``precomputed_features`` is an internal adapter hook.  It lets a
        function-preserving extension reuse the accepted controller's final
        NequIP features after capturing the earlier interaction layers,
        rather than evaluating the same trunk twice.
        """

        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("batched positions must have shape [batch,atoms,3]")
        offsets = template.offsets if parent_offsets is None else parent_offsets
        fallback_direction = (
            offsets
            if self.config.enable_frame_rotation
            else offsets
            / torch.linalg.vector_norm(
                offsets,
                dim=-1,
                keepdim=True,
            ).clamp_min(1.0e-14)
        )
        features = precomputed_features
        if self.direct_spoke_field is None:
            if features is None:
                if hasattr(self.backbone, "hub_features_batch"):
                    if cell is None:
                        features = self.backbone.hub_features_batch(
                            positions, template.atomic_numbers
                        )[: self.config.l_max + 1]
                    else:
                        features = self.backbone.hub_features_batch(
                            positions,
                            template.atomic_numbers,
                            cell_bohr=cell,
                        )[: self.config.l_max + 1]
                else:
                    if cell is not None:
                        raise TypeError(
                            "periodic controller requires a batched PBC-aware backbone"
                        )
                    rows = [
                        self.backbone.hub_features(value, template.atomic_numbers)[
                            : self.config.l_max + 1
                        ]
                        for value in positions
                    ]
                    features = [
                        torch.stack([row[degree] for row in rows])
                        for degree in range(self.config.l_max + 1)
                    ]
            elif len(features) < self.config.l_max + 1:
                raise ValueError("precomputed hub features lack the configured degrees")
            else:
                features = features[: self.config.l_max + 1]
            features, frame_ids = self._condition_frame_features(
                features,
                positions,
            )
            features = self._mix_canonical_components(features)
        else:
            frame_ids = None
        direction, frame_diagnostics = self._rotated_directions_batch(
            features,
            positions,
            template,
            positions.shape[0],
            fallback_direction,
        )
        if self.direct_spoke_field is None:
            assert features is not None
            direct_scale = None
            direct_parameters = None
            if self.config.quantile_direct_parameters:
                assert self.direct_quantile_head is not None
                spoke_points = self.radial_map.scale_evaluation_points
                parameter_flat, head_diagnostics = self.direct_quantile_head.forward_batch(
                    features,
                    direction[:, spoke_points],
                    self.radial_map.scale_evaluation_atoms,
                )
                direct_parameters = _unpack_valid_spoke_rows(
                    parameter_flat,
                    self.radial_map.scale_structured_valid_mask,
                    row_dim=-2,
                )
                scale_by_l = head_diagnostics["spoke_outputs_by_l"][..., 0]
                scale_by_l = _unpack_valid_spoke_rows(
                    scale_by_l,
                    self.radial_map.scale_structured_valid_mask,
                    row_dim=-1,
                )
                point_by_l = template.pack_structured(
                    scale_by_l[..., None].expand(-1, -1, -1, -1, template.maximum_shells)
                )
                head_diagnostics = head_diagnostics | {
                    "direct_cdf_outputs_by_l": head_diagnostics["spoke_outputs_by_l"],
                    "spoke_outputs_by_l": point_by_l,
                }
                spoke_field = point_by_l.sum(dim=0)
            else:
                assert self.head is not None
                primary_field, head_diagnostics = self.head.forward_batch(
                    features,
                    direction,
                    template.parent_atoms,
                    self.radial_map.evaluation_points,
                    self.radial_map.evaluation_blocks,
                )
            if (
                self.config.radial_chart == "quantile"
                and not self.config.quantile_direct_parameters
            ):
                assert self.quantile_derivative_head is not None
                if self.quantile_scale_head is not None:
                    direct_scale_flat, scale_diagnostics = self.quantile_scale_head.forward_batch(
                        features,
                        direction,
                        template.parent_atoms,
                        self.radial_map.scale_evaluation_points,
                        self.radial_map.scale_evaluation_atoms,
                    )
                    direct_scale = _unpack_valid_spoke_rows(
                        direct_scale_flat,
                        self.radial_map.scale_structured_valid_mask,
                        row_dim=-1,
                    )
                    height_field = primary_field
                    height_diagnostics = head_diagnostics
                else:
                    scale_diagnostics = head_diagnostics
                    assert self.quantile_height_head is not None
                    height_field, height_diagnostics = self.quantile_height_head.forward_batch(
                        features,
                        direction,
                        template.parent_atoms,
                        self.radial_map.evaluation_points,
                        self.radial_map.evaluation_blocks,
                    )
                derivative_field, derivative_diagnostics = (
                    self.quantile_derivative_head.forward_batch(
                        features,
                        direction,
                        template.parent_atoms,
                        self.radial_map.evaluation_points,
                        self.radial_map.evaluation_blocks,
                    )
                )
                scale_point_field = (
                    primary_field
                    if direct_scale is None
                    else template.pack_structured(
                        direct_scale[..., None].expand(
                            -1,
                            -1,
                            -1,
                            template.maximum_shells,
                        )
                    )
                )
                spoke_field = torch.stack(
                    (scale_point_field, height_field, derivative_field),
                    dim=1,
                )
                head_diagnostics = head_diagnostics | {
                    "quantile_scale_spoke_outputs_by_l": scale_diagnostics["spoke_outputs_by_l"],
                    "quantile_height_spoke_outputs_by_l": height_diagnostics["spoke_outputs_by_l"],
                    "quantile_derivative_spoke_outputs_by_l": derivative_diagnostics[
                        "spoke_outputs_by_l"
                    ],
                }
            else:
                if not self.config.quantile_direct_parameters:
                    spoke_field = primary_field
        else:
            spoke_field = (
                self._project_direct_spoke_field().unsqueeze(0).expand(positions.shape[0], -1)
            )
            direct_scale = None
            direct_parameters = None
            zeros = spoke_field.new_zeros(self.config.l_max + 1)
            head_diagnostics = {
                "spoke_outputs_by_l": torch.cat(
                    (
                        spoke_field[None],
                        spoke_field.new_zeros(
                            self.config.l_max,
                            positions.shape[0],
                            spoke_field.shape[1],
                        ),
                    ),
                    dim=0,
                ),
                "hub_feature_rms_by_l": zeros,
                "tp_weight_rms_by_l": zeros,
                "inactive_tp_fraction_by_l": zeros,
                "active_l_max": zeros.reshape(-1)[0] * 0 + float(self.config.l_max),
                "resolution_allowed_l": zeros,
            }
        if direct_parameters is None:
            spoke_field, state_correction_rms = self._apply_state_conditioning(
                spoke_field,
                template,
            )
        else:
            state_correction_rms = direct_parameters.new_zeros(())
        physical_spoke_field = spoke_field.to(dtype=offsets.dtype)
        physical_direct_scale = None if direct_scale is None else direct_scale.to(offsets)
        physical_direct_parameters = (
            None if direct_parameters is None else direct_parameters.to(offsets)
        )
        if physical_direct_scale is not None and self.state_adapter is not None:
            structured_scale = template.unpack_physical(physical_spoke_field[:, 0])
            valid = template.structured_valid_mask.to(structured_scale)
            physical_direct_scale = (structured_scale * valid).sum(dim=-1) / valid.sum(
                dim=-1
            ).clamp_min(1.0)
        if self.config.radial_chart == "quantile":
            if physical_direct_parameters is not None:
                radius, raw_weights, radial = self.radial_map.forward_direct_batch(
                    physical_direct_parameters, template
                )
            else:
                radius, raw_weights, radial = self.radial_map.forward_batch(
                    physical_spoke_field,
                    template,
                    direct_scale=physical_direct_scale,
                )
        else:
            radius, raw_weights, radial = self.radial_map.forward_batch(
                physical_spoke_field,
                template,
            )
        if self.config.cell_saturation:
            radius, factor = cell_saturated_radii(
                radius, direction, positions, template.parent_atoms,
                template.a_matrix, margin=self.config.cell_saturation_margin,
                power=self.config.cell_saturation_power,
                softmin=self.config.cell_saturation_softmin_bohr)
            raw_weights = raw_weights * factor
            # Keep the declared radial measure ratio consistent with the reweighting.
            radial = dict(radial, radial_jacobian=radial["radial_jacobian"] * factor)
        coordinates = positions[:, template.parent_atoms] + radius[..., None] * direction
        measure_diagnostics: dict[str, torch.Tensor] = {}
        if self.direct_xc_reweight_logits is not None:
            residual_logits = None
            if self.measure_head is not None:
                assert features is not None
                _, residual_logits = self.measure_head(
                    features,
                    radius,
                    raw_weights,
                    direction,
                    template.parent_atoms,
                    len(template.atomic_numbers),
                )
            raw_multiplier, measure_logits = self._direct_xc_measure(
                positions.shape[0],
                residual_logits=residual_logits,
            )
            measure_diagnostics = {
                "raw_atomic_measure_multiplier": raw_multiplier,
                "atomic_measure_logits": measure_logits,
            }
        elif self.measure_head is not None:
            assert features is not None
            raw_multiplier, measure_logits = self.measure_head(
                features,
                radius,
                raw_weights,
                direction,
                template.parent_atoms,
                len(template.atomic_numbers),
            )
            measure_diagnostics = {
                "raw_atomic_measure_multiplier": raw_multiplier,
                "atomic_measure_logits": measure_logits,
            }
        residual_diagnostics: dict[str, torch.Tensor] = {}
        if self.residual_energy_head is not None:
            assert features is not None
            residual_energy, residual_diagnostics = self.residual_energy_head(
                features,
                radius,
                raw_weights,
                direction,
                positions,
                template.parent_atoms,
                template.atomic_numbers,
                cell=cell,
            )
            residual_diagnostics = residual_diagnostics | {
                "geometry_residual_energy": residual_energy,
            }
        own_by_l = head_diagnostics["spoke_outputs_by_l"][:, :, self.radial_map.own_rows]
        compact = HubSpokeGridDiagnostics(
            radius_displacement_rms=(radius - self.radial_map.reference_point_radius[None])
            .square()
            .mean()
            .sqrt(),
            log_jacobian_rms=torch.log(radial["radial_jacobian"].clamp_min(1.0e-30))
            .square()
            .mean()
            .sqrt(),
            minimum_jacobian=radial["radial_jacobian"].min(),
            maximum_jacobian=radial["radial_jacobian"].max(),
            spoke_rms_by_l=own_by_l.square().mean(dim=(1, 2)).sqrt(),
            tp_weight_rms_by_l=head_diagnostics["tp_weight_rms_by_l"],
            inactive_tp_fraction_by_l=head_diagnostics["inactive_tp_fraction_by_l"],
        )
        return (
            coordinates,
            raw_weights,
            radial
            | {
                "angular_jacobian": torch.ones_like(raw_weights),
                "atomic_measure_multiplier": torch.ones_like(raw_weights),
                "maximum_angular_displacement": positions.new_zeros(()),
                "maximum_rotation": frame_diagnostics["frame_rotation_angle"].max(dim=-1).values,
                "minimum_frame_confidence": frame_diagnostics["frame_quality"].min(dim=-1).values,
                "frame_first_norm": frame_diagnostics["frame_first_norm"],
                "frame_second_norm": frame_diagnostics["frame_second_norm"],
                "frame_quality": frame_diagnostics["frame_quality"],
                "frame_orthogonality_error": frame_diagnostics["frame_orthogonality_error"],
                "frame_determinant": frame_diagnostics["frame_determinant"],
                "frame_rotation_angle": frame_diagnostics["frame_rotation_angle"],
                "point_radial_field": (
                    physical_spoke_field[:, 0, self.radial_map.own_rows]
                    if (
                        self.config.radial_chart == "quantile"
                        and not self.config.quantile_direct_parameters
                    )
                    else physical_spoke_field[:, self.radial_map.own_rows]
                ),
                "_rotated_point_directions": direction,
                "spoke_outputs_by_l": own_by_l,
                "_spoke_evaluation_outputs_by_l": head_diagnostics["spoke_outputs_by_l"],
                "hub_feature_rms_by_l": head_diagnostics["hub_feature_rms_by_l"],
                "tp_weight_rms_by_l": head_diagnostics["tp_weight_rms_by_l"],
                "inactive_tp_fraction_by_l": head_diagnostics["inactive_tp_fraction_by_l"],
                "active_l_max": head_diagnostics["active_l_max"],
                "resolution_allowed_l": head_diagnostics["resolution_allowed_l"],
                "frame_id": (
                    positions.new_full(
                        (positions.shape[0],),
                        -1,
                        dtype=torch.long,
                    )
                    if frame_ids is None
                    else frame_ids
                ),
                "state_conditioning_correction_rms": state_correction_rms,
                "hub_spoke_summary": compact.as_dict(),
            }
            | {
                name: frame_diagnostics[name]
                for name in (
                    "frame_activation",
                    "frame_symmetry_discriminant",
                    "frame_raw_rotation_norm",
                    "frame_rotation_vector",
                    "frame_axis_strength",
                    "frame_transverse_strength",
                    "frame_axis_gate",
                    "frame_transverse_gate",
                    "frame_normalized_axis_strength",
                    "frame_normalized_transverse_strength",
                    "frame_principal_axis",
                    "frame_transverse_tensor",
                    "frame_seed_axis_strength",
                    "frame_seed_tensor_strength",
                    "frame_level2_tie_breaker",
                    "frame_level3_dummy",
                    "frame_degenerate",
                    "frame_sg1_discriminant",
                    "frame_laboratory_salt_gate",
                    "frame_unsalted_gram_determinant",
                    "frame_learned_first_norm",
                    "frame_learned_second_norm",
                    "frame_final_first_norm",
                    "frame_final_transverse_norm",
                    "frame_eigenline_strength",
                    "frame_positive_eigenline_strength",
                    "frame_negative_eigenline_strength",
                    "frame_positive_eigenline_fraction",
                    "frame_sg1_eigengap",
                    "frame_salted_sg1_eigengap",
                    "frame_final_eigengap",
                    "frame_learned_tensor_norm",
                    "frame_sg1_tensor_norm",
                    "frame_learned_to_sg1_ratio",
                    "frame_tensor_norm",
                    "symmetry_operator_multiplier",
                    "symmetry_oriented_fraction",
                    "symmetry_axis_fraction",
                    "symmetry_isotropic_fraction",
                )
                if name in frame_diagnostics
            }
            | measure_diagnostics
            | residual_diagnostics,
        )

    def checkpoint(self) -> dict[str, Any]:
        return {
            "architecture": "hub-and-spoke-grid",
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }


class ResolutionPortableQuantileController(nn.Module):
    """Sample one fixed learned quantile controller at another radial rank.

    The source controller and its radial-slot heads are left exactly as
    trained.  Only the resulting per-spoke continuous CDF is evaluated on the
    target template's native Chebyshev nodes.  This is intentionally distinct
    from resizing/interpolating the neural slot embeddings, which changes the
    learned geometry-to-CDF map and is not a zero-shot resolution transfer.
    """

    def __init__(
        self,
        source_controller: HubSpokeGridController,
        source_template: Any,
        target_template: Any,
    ) -> None:
        super().__init__()
        if source_controller.config.radial_chart != "quantile":
            raise ValueError("resolution portability requires a quantile chart")
        if source_controller.measure_head is not None:
            raise ValueError("resolution portability does not yet map learned point measures")
        if source_controller.residual_energy_head is not None:
            raise ValueError("resolution portability does not yet map residual-energy heads")
        if tuple(source_template.elements) != tuple(target_template.elements):
            raise ValueError("source and target templates have different elements")
        if not torch.equal(source_template.atomic_numbers, target_template.atomic_numbers):
            raise ValueError("source and target templates have different atoms")
        if not torch.equal(
            source_template.element_direction_counts,
            target_template.element_direction_counts,
        ):
            raise ValueError(
                "resolution-portable quantile evaluation requires unchanged angular rules"
            )
        self.source_controller = source_controller
        self.source_template = source_template
        self.config = source_controller.config
        self.target_chart = RadialImportanceQuantileChart(
            target_template,
            bins=source_controller.config.quantile_bins,
            height_logit_bound=(
                source_controller.config.quantile_height_logit_bound
                if source_controller.config.quantile_direct_parameters
                else None
            ),
            derivative_log_bound=(
                source_controller.config.quantile_derivative_log_bound
                if source_controller.config.quantile_direct_parameters
                else None
            ),
        )

    def _forward_batch(
        self,
        positions: torch.Tensor,
        target_template: Any,
        *,
        precomputed_features: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        _source_coordinates, _source_weights, source_diagnostics = (
            self.source_controller.forward_batch(
                positions,
                self.source_template,
                precomputed_features=precomputed_features,
            )
        )
        source_structured = self.source_template.unpack_physical(
            source_diagnostics["_rotated_point_directions"].transpose(-1, -2)
        ).permute(0, 2, 3, 4, 1)
        direction = source_structured[..., 0, :]

        radii, atomic_weights, chart_diagnostics = self.target_chart(
            source_diagnostics["quantile_scale_log_residual"],
            source_diagnostics["quantile_height_logits"],
            source_diagnostics["quantile_derivative_logits"],
        )
        structured_offsets = radii[..., None] * direction[..., None, :]
        flat_offsets = target_template.pack_structured(structured_offsets.movedim(-1, 1)).transpose(
            -1, -2
        )
        flat_radii = target_template.pack_structured(radii)
        flat_weights = target_template.pack_structured(atomic_weights)
        flat_jacobian = target_template.pack_structured(chart_diagnostics["radial_jacobian"])
        coordinates = positions[:, target_template.parent_atoms] + flat_offsets

        diagnostics = (
            source_diagnostics
            | chart_diagnostics
            | {
                "native_radii": flat_radii,
                "native_atomic_weights": flat_weights,
                "radial_jacobian": flat_jacobian,
                "angular_jacobian": torch.ones_like(flat_weights),
                "atomic_measure_multiplier": torch.ones_like(flat_weights),
                "radius_ratio": flat_radii
                / torch.linalg.vector_norm(target_template.offsets, dim=-1)[None].clamp_min(
                    1.0e-30
                ),
                "resolution_source_shell_counts": (self.source_template.element_shell_counts),
                "resolution_target_shell_counts": (target_template.element_shell_counts),
            }
        )
        return coordinates, flat_weights, diagnostics

    def forward_batch(
        self,
        positions: torch.Tensor,
        template: Any,
        *,
        parent_offsets: torch.Tensor | None = None,
        precomputed_features: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if parent_offsets is not None:
            raise ValueError("portable quantile evaluation does not accept parent offsets")
        return self._forward_batch(
            positions, template, precomputed_features=precomputed_features
        )

    def forward(
        self,
        positions: torch.Tensor,
        template: Any,
        *,
        parent_offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if parent_offsets is not None:
            raise ValueError("portable quantile evaluation does not accept parent offsets")
        if positions.ndim == 3:
            return self._forward_batch(positions, template)
        if positions.ndim != 2:
            raise ValueError("positions must have shape [atoms,3] or [batch,atoms,3]")
        coordinates, weights, diagnostics = self._forward_batch(positions.unsqueeze(0), template)
        return (
            coordinates.squeeze(0),
            weights.squeeze(0),
            {
                key: value.squeeze(0)
                if torch.is_tensor(value) and value.ndim and value.shape[0] == 1
                else value
                for key, value in diagnostics.items()
            },
        )


def cell_saturated_radii(radius, direction, positions, parent_atoms, a_matrix, *,
                         margin, power, softmin):
    """Saturate spoke radii at the owner's Becke cell boundary (exact radial reweighting).

    radius: [batch, points]; direction: [batch, points, 3]; positions:
    [batch, atoms, 3].  Along the bond, Becke's size-adjusted boundary sits at
    mu* solving mu + a(1 - mu^2) = 0, i.e. x = d (1 + mu*) / 2 from the owner.
    For spoke direction n the boundary plane is reached at t = x / cos(n, AB).
    L = margin * softmin_B t; r' = r / (1 + (r/L)^p)^(1/p).  Returns r' and the
    atomic-weight factor (r'/r)^2 dr'/dr (weights are proportional to r^2 dr/du).
    """
    owner = parent_atoms.to(device=positions.device, dtype=torch.long)
    vec = positions[:, None, :, :] - positions[:, owner, None, :]          # [b,p,n,3]
    dist = vec.norm(dim=-1)                                                  # [b,p,n]
    self_mask = dist < 1e-8
    unit = vec / dist.clamp_min(1e-8)[..., None]
    cos = (direction[:, :, None, :].to(unit) * unit).sum(-1)
    a = a_matrix.to(positions)[owner][None]                                  # [1,p,n]
    safe_a = torch.where(a.abs() > 1e-12, a, torch.full_like(a, 1e-12))
    mu_star = torch.where(a.abs() > 1e-12,
                          (1.0 - torch.sqrt(1.0 + 4.0 * safe_a * safe_a)) / (2.0 * safe_a),
                          torch.zeros_like(a))
    boundary = dist * 0.5 * (1.0 + mu_star)
    beta = 20.0
    facing = torch.nn.functional.softplus(beta * cos) / beta + 1e-3
    t = boundary / facing
    t = torch.where(self_mask, torch.full_like(t, 1e6), t)
    limit = margin * (-softmin * torch.logsumexp(-t / softmin, dim=-1))      # [b,p]
    ratio = (radius / limit.to(radius)).clamp_min(0.0)
    base = 1.0 + ratio.pow(power)
    new_radius = radius / base.pow(1.0 / power)
    jacobian = base.pow(-1.0 / power - 1.0)
    scale = torch.where(radius > 0, (new_radius / radius.clamp_min(1e-30)).square(),
                        torch.ones_like(radius))
    return new_radius, scale * jacobian
