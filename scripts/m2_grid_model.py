#!/usr/bin/env python3
"""M2's learned-grid model builder: the periodic Equiformer / hub-spoke grid controller and the periodic tiled
semilocal functional on the QM9 learned-grid recipe (12 O / 5 H radial shells x 146 Lebedev for the semilocal grid,
8 / 4 x 50 for the exchange chart; lab frame; cell-saturated radii, margin 2.2; inner-shell drops for GTH valence
densities).  Used by the runtime (scripts/pbeh40_fast_scf.load_learned_grid), the trainers
(scripts/train_w64_joint_grid.py, scripts/train_w64_xc_tiled.py, scripts/train_w64_exchange_grid.py) and the
controls.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

for _key in ("NAO_CONTROLLER_GEOMETRY_MODE", "NAO_EXACT_SPLIT_REMATERIALIZE_MODE", "NAO_FORCE_PHYSICS_MODE"):
    os.environ.setdefault(_key, "reverse")
os.environ.setdefault("FOCK_INFERENCE_DISABLE_GPU4PYSCF", "1")

import torch

PILOT = Path("runs/w64_spherical_transport_pilot_20261006")


def qm9_rule(oxygen=12, hydrogen=5, angular=146, oxygen_drop=0, hydrogen_drop=0):
    """QM9 B97 radial/angular rule on water (the periodic consistent-Lebedev template takes one angular rule per
    atom, so QM9's 26-point innermost heavy shell (s0_26) is not applied: 1,071 instead of 1,031 points/atom)."""
    element = lambda n: dict(radial_shells=n, angular_points=angular)  # noqa: E731
    rule = dict(name=f"qm9recipe-o{oxygen}-h{hydrogen}-a{angular}", hydrogen=element(hydrogen - hydrogen_drop),
                carbon=element(oxygen - oxygen_drop), oxygen=element(oxygen - oxygen_drop), pruning="none")
    if oxygen_drop or hydrogen_drop:
        # GTH valence densities: the innermost all-electron shells are empty; keep the outer shells of the
        # oxygen/hydrogen-shell rule at their positions (CanonicalGridRule.inner_shell_drop_counts)
        rule["name"] += f"-drop{oxygen_drop}{hydrogen_drop}"
        rule["inner_shell_drop_counts"] = [hydrogen_drop, oxygen_drop, oxygen_drop]
    return rule


def build(first, args):
    from model.periodic.model_builders import build_grid_model
    from model.pbe_operator.cell_adaptive_spokes import promote_to_cell_saturation
    from model.pbe_operator.bounded_equiformer import _BoundedBlock, bound_equiformer_blocks
    config = json.loads(args.architecture_config.read_text())
    architecture = config["architecture"]
    adaptive = architecture["adaptive_config"]
    adaptive["enable_frame_rotation"] = not bool(args.lab_frame)
    if args.trunk_cutoff_angstrom is not None:
        adaptive["cutoff_angstrom"] = float(args.trunk_cutoff_angstrom)
    payload = qm9_rule(args.oxygen_shells, args.hydrogen_shells, args.angular,
                       int(getattr(args, "oxygen_inner_drop", 0) or 0), int(getattr(args, "hydrogen_inner_drop", 0) or 0))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "architecture.pt"
    torch.save(architecture, path)
    settings = SimpleNamespace(
        pseudo=args.pseudo, architecture_manifest=path, equiformer_root=args.equiformer_root, device="cuda",
        compact_cutoff_amplitude=1e-5, compact_maximum_cutoff_bohr=10.0, coordinate_tile=32768,
        contraction_tile=32, becke_candidates=64, becke_candidate_block=8, becke_point_tile=1024,
        becke_image_extent=1, disable_becke_checkpoint=False, becke_partition_policy="smooth-radius-v1",
        becke_smooth_inner_bohr=args.becke_inner_bohr, becke_smooth_outer_bohr=args.becke_outer_bohr,
        becke_smooth_skin_bohr=0.5, cdf_inverse_join_fraction=0.0, cdf_inverse_join_order=3,
        grid_rule=payload["name"], grid_rule_payload=payload, encoder_layers=config["encoder_layers"],
        encoder_channels=config["encoder_channels"], encoder_mmax=config["encoder_mmax"])
    _cell, template, controller, functional, _ = build_grid_model(first, settings)
    functional.local_training_tiles = True
    functional.training_coordinate_tile = args.local_training_tile
    functional.training_contraction_tile = 16
    functional.training_contraction_dtype = torch.float32
    functional.training_orbital_block = 64
    bound_equiformer_blocks(controller)
    assert any(isinstance(m, _BoundedBlock) for m in controller.modules())
    if args.saturation_margin > 0:
        promote_to_cell_saturation(controller, template, margin=args.saturation_margin)
    return template, controller, functional, payload
