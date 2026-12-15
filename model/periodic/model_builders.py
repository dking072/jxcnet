"""Constructor of M2's periodic learned grid: the periodic cell, the grid controller (Equiformer hub-spoke trunk on a
consistent Lebedev template) and the periodic atomic XC-grid functional (scripts/m2_grid_model.build).

The periodic learned-J builder of the former W64 production was removed (M2 evaluates J on the mesh)."""

from __future__ import annotations


import numpy as np
import torch

from model.pbe_operator.classical_grid_rules import (
    CanonicalGridRule, ElementGridRule, classical_rule_ladder,
)
from model.pbe_operator.hub_spoke_grid import (
    EquiformerV3HubAdapter,
    HubSpokeGridConfig,
    HubSpokeGridController,
)
from model.pbe_operator.periodic_xc_grid import PeriodicAtomicXCGridFunctional
from model.pbe_operator.radial_attention_grid import (
    ConsistentLebedevGridTemplate,
)

from .periodic_cell import build_periodic_cell
from .radial_regularity import configure_radial_regularity
from .grid_rule_loading import resolve_grid_rule




def build_grid_model(first: dict[str, np.ndarray], args):
    """Construct the exact grid controller and periodic revPBE functional."""

    cell = build_periodic_cell(first, args.pseudo, precision=1.0e-10)
    architecture = torch.load(
        args.architecture_manifest, map_location="cpu", weights_only=False
    )
    if "adaptive_config" not in architecture:
        if "architecture_config" not in architecture:
            raise ValueError("grid architecture has no adaptive configuration")
        architecture = dict(architecture)
        architecture["adaptive_config"] = dict(architecture["architecture_config"])
    accepted_rule = "r7-screen-heavy16-h8-a50"
    manifest_rule = architecture["parent_rule"]["name"]
    if manifest_rule != accepted_rule:
        raise ValueError("architecture manifest is not the accepted 16/8 grid")
    selected_rule = (
        manifest_rule if getattr(args, "grid_rule", None) is None else args.grid_rule
    )
    rule = resolve_grid_rule(
        selected_rule, serialized=getattr(args, "grid_rule_payload", None),
        ladder=classical_rule_ladder(), canonical_type=CanonicalGridRule,
        element_type=ElementGridRule,
    )
    template = ConsistentLebedevGridTemplate(
        cell, rule, dtype=torch.float64, device=args.device
    )
    config_payload = dict(architecture["adaptive_config"])
    encoder_lmax = getattr(args, "encoder_lmax", None)
    if encoder_lmax is not None:
        config_payload["l_max"] = int(encoder_lmax)
        widths = tuple(config_payload["feature_widths"])
        if encoder_lmax >= len(widths):
            raise ValueError(
                f"encoder l_max={encoder_lmax} exceeds the architecture's "
                f"available l_max={len(widths) - 1}"
            )
        config_payload["feature_widths"] = widths[: encoder_lmax + 1]
    encoder_channels = int(getattr(args, "encoder_channels", 64))
    if encoder_channels <= 0 or encoder_channels % 4:
        raise ValueError("encoder channels must be positive and divisible by 4")
    config_payload["feature_widths"] = tuple(
        encoder_channels for _ in config_payload["feature_widths"]
    )
    encoder_cutoff = getattr(args, "encoder_cutoff_angstrom", None)
    if encoder_cutoff is not None:
        if encoder_cutoff <= 0.0:
            raise ValueError("encoder cutoff must be positive")
        config_payload["cutoff_angstrom"] = float(encoder_cutoff)
    config_payload["backbone"] = "injected"
    config = HubSpokeGridConfig(**config_payload)
    backbone = EquiformerV3HubAdapter(
        source_root=args.equiformer_root,
        cutoff_angstrom=config.cutoff_angstrom,
        average_neighbors=config.average_neighbors,
        l_max=config.l_max,
        m_max=int(getattr(args, "encoder_mmax", 2)),
        num_layers=int(getattr(args, "encoder_layers", 4)),
        num_channels=encoder_channels,
        num_radial_basis=48,
        attn_hidden_channels=encoder_channels // 2,
        num_heads=4,
        ffn_hidden_channels=6 * encoder_channels,
        edge_channels=encoder_channels,
    ).to(args.device)
    controller = HubSpokeGridController(template, config, backbone=backbone).to(
        args.device
    )
    configure_radial_regularity(
        controller, getattr(args, "cdf_inverse_join_fraction", 0.0),
        getattr(args, "cdf_inverse_join_order", 3),
    )
    functional = PeriodicAtomicXCGridFunctional(
        template,
        controller,
        torch.as_tensor(first["cell_bohr"], dtype=torch.float64),
        compact_relative_amplitude=args.compact_cutoff_amplitude,
        compact_maximum_radius=args.compact_maximum_cutoff_bohr,
        coordinate_tile_points=args.coordinate_tile,
        contraction_tile_points=args.contraction_tile,
        becke_candidates=args.becke_candidates,
        becke_candidate_block=args.becke_candidate_block,
        becke_point_tile=args.becke_point_tile,
        becke_image_extent=args.becke_image_extent,
        becke_checkpoint_tiles=(not args.disable_becke_checkpoint),
        becke_partition_policy=getattr(args, "becke_partition_policy", "smooth-radius-v1"),
        becke_smooth_inner_bohr=getattr(args, "becke_smooth_inner_bohr", 10.0),
        becke_smooth_outer_bohr=getattr(args, "becke_smooth_outer_bohr", 6.0 / 0.529177210903),
        becke_smooth_skin_bohr=getattr(args, "becke_smooth_skin_bohr", 0.5),
    ).to(args.device)
    return cell, template, controller, functional, architecture
