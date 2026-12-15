"""Fixed contract of the organic / transition-metal models (M1, M3): the architecture files the model builder reads,
the accepted THC hyperparameters, the B97 grid wrapper of the dense path, and the teacher-error convention and loss
of the component trainers (scripts/train_qm9_cs.py, scripts/train_tm_cs.py, scripts/train_qm9_j_grid.py).

The two architecture files (ACCEPTED_XCK, GRID_ARCHITECTURE) are runtime inputs of ColdComponentBoundary: the
grid-controller and Equiformer trunk configuration, and the THC / environment-dualizer hyperparameters.  They are the
configuration fields (no weights) of two development checkpoints, committed as JSON in configs/model_architecture/;
load_architecture also reads the original .pt files.
"""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model.functional_spec import semilocal_functional
from model.hybrid.teacher_constraint import constrained_force_error
from model.pbe_operator.adaptive_quadrature_v3 import DifferentiableGeometryAdaptiveXCFunctional

BOHR_ANG = 0.529177210903

SPECIES = (1, 6, 7, 8, 9)


MEV_PER_HA = 27211.386245988


ARCHITECTURE_DIR = Path(__file__).resolve().parents[1] / "configs" / "model_architecture"
ACCEPTED_XCK = ARCHITECTURE_DIR / "thc_chart.json"            # from mlk_joint_curriculum_20260916 step 300
GRID_ARCHITECTURE = ARCHITECTURE_DIR / "grid_architecture.json"   # from aspirin_b97_grid_r12h5_a50_step200.pt
_TUPLE_FIELDS = ("feature_widths", "elements", "protected_core_shells")


def load_architecture(path):
    """Configuration dict of an architecture file: the committed JSON (adaptive_config tuples restored) or the original
    checkpoint (.pt, read for its configuration fields only)."""
    path = Path(path)
    if path.suffix != ".json":
        return torch.load(path, map_location="cpu", weights_only=False)
    payload = json.loads(path.read_text())
    config = payload.get("adaptive_config")
    if config is not None:
        for key in _TUPLE_FIELDS:
            if isinstance(config.get(key), list):
                config[key] = tuple(config[key])
    return payload


def native_grid_arguments(manifest, device, architecture=GRID_ARCHITECTURE):
    payload = load_architecture(architecture)
    args = payload["args"]
    config = payload["adaptive_config"]
    return Namespace(
        manifest=Path(manifest), device=str(device), architecture=Path(architecture),
        warm_start_aspirin=False, frame_mode="atom-feature-l1-l2",
        frame_eigenline_gauge="projector-column",
        frame_moment_absolute_floor=1e-5,
        frame_axis_samples=4, frame_isotropic_samples=8,
        heavy_radial_shells=12, hydrogen_radial_shells=5,
        frame_symmetry_threshold=None, template_cache=4,
        backbone_options=dict(
            cutoff_angstrom=config["cutoff_angstrom"],
            average_neighbors=config["average_neighbors"],
            l_max=config["l_max"], m_max=args["equiformer_v3_m_max"],
            num_layers=args["equiformer_v3_layers"],
            num_channels=args["equiformer_v3_channels"],
            num_radial_basis=args["equiformer_v3_radial_channels"],
            num_heads=args["equiformer_v3_attention_heads"],
            attn_hidden_channels=args["equiformer_v3_attention_hidden_channels"],
            ffn_hidden_channels=args["equiformer_v3_ffn_hidden_channels"],
            edge_channels=args["equiformer_v3_edge_channels"],
        ),
    )


def accepted_contract(payload):
    """Fail closed rather than interpreting a historical 4/4 run as primary."""
    contract, config = payload["contract"], payload["configuration"]
    expected = dict(radial_shells=6, angular_points=50,
                    k_grid_architecture="xc-cdf", force_convention="occupied-transport",
                    low_virtual_count=26)
    for key, value in expected.items():
        # Grid architecture is also recorded in the runtime configuration.
        actual = contract.get(key, config.get(key))
        if actual != value:
            raise ValueError(f"not the accepted aspirin contract: {key}={actual!r}")
    for key in ("compact_dual_chart", "sparse_product_gram", "owner_block_product_gram"):
        if config.get(key):
            raise ValueError(f"unexpected alternate product-Gram path: {key}")
    if contract.get("separate_analytic_lr_deformation", False):
        raise ValueError("the selected primary does not subtract a separate LR scalar")
    return config


class _PreparedB97(nn.Module):
    def __init__(self, controller, template):
        super().__init__()
        self.grid = DifferentiableGeometryAdaptiveXCFunctional(
            semilocal_functional(evaluation_dtype=torch.float64), template, controller,
            measure_mode="complete", atomic_measure_mode="pushforward",
        )

    def forward(self, positions, features, density, return_operator=False, create_graph=False):
        prepared = self.grid.prepare_density_batch(
            positions[None], detach_geometry=False, evaluate_ao=True,
            precomputed_controller_features=features,
        )
        energy = self.grid.xc_energies_from_prepared_batch(
            density[None] * 0.5, density[None] * 0.5, prepared).sum()
        # Composition templates live across molecules; their diagnostic
        # fields must not keep the preceding molecule's geometry tape alive.
        # The scalar/prepared tensors still own every required derivative.
        self.grid.last_transport_grids = ()
        self.grid.last_transport_grid = None
        self.grid.last_diagnostics = None
        if return_operator:
            operator = torch.autograd.grad(energy, density, create_graph=create_graph,
                                           retain_graph=True)[0]
            return energy, operator
        return energy


def teacher_errors(operator_error, partial_force_error, data, ip_s, ao_owner):
    """Accepted occupied-transport convention; no SCF or observable target."""
    like = operator_error
    full_p = torch.as_tensor(data["p_alpha"] + data["p_beta"], device=like.device,
                             dtype=torch.float64)
    proper = constrained_force_error(
        partial_force_error.double(), operator_error.double(), full_p,
        torch.as_tensor(ip_s, device=like.device, dtype=torch.float64),
        torch.as_tensor(ao_owner, device=like.device, dtype=torch.long),
    )
    coeff = torch.as_tensor(data["mo_coeff"], device=like.device, dtype=torch.float64)
    occupied = int(np.count_nonzero(data["mo_occ"] > 1.5))
    mo = coeff.mT @ operator_error.double() @ coeff
    return dict(
        oo_mha=1000 * mo[:occupied, :occupied],
        ov_mha=1000 * mo[:occupied, occupied:],
        vv_mha=1000 * mo[occupied:occupied + 26, occupied:occupied + 26],
        force_mev_per_ang=proper * (MEV_PER_HA / BOHR_ANG),
        partial_force_mev_per_ang=partial_force_error * (MEV_PER_HA / BOHR_ANG),
    )


def teacher_loss(errors, *, force_loss):
    scaled_force = errors["force_mev_per_ang"] / 50.0
    if force_loss == "mse":
        force = scaled_force.square().mean()
    elif force_loss == "pseudo-huber":
        force = ((1.0 + scaled_force.square()).sqrt() - 1.0).mean()
    else:
        raise ValueError("unknown aspirin force loss")
    return force + sum(weight * (errors[key] / 0.6).square().mean()
                       for key, weight in (("oo_mha", .1), ("ov_mha", 1.), ("vv_mha", 1.)))
