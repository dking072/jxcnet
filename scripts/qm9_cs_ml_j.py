"""ML-J readout on the trained native QM9 B97 grid (M1's stage-1 / stage-5 J component, scripts/train_qm9_cs.py
--components j; the runtime drops it with MLES_ML_J=0), and the grid-preparation wrapper of the learned grids.

J_ARCHITECTURE is a runtime input of the readout (its multipole / density-space configuration).

The initial experiment freezes the XC/K boundary and learns J heads from
scratch. Geometry derivatives through its frozen encoder/grid remain live.
P0 is sampled from the same rigid AO density as the exact J0 label bank.
All species receive explicit training-only density-moment calibration.
This module does not construct the external affine J0 authority.
"""
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call

from model.learned_hartree.density_space_operator import (
    DensitySpaceHartreeConfig,
    DensitySpaceLearnedHartree,
)
from model.learned_hartree.erf_multipole_energy import ErfMultipoleEnergyConfig
from model.nao.aims_hartree import FreeAtomReferenceBank


# the learned_j_config of aspirin_mlj_separate12_native_snapshot600_20260914.pt (configs/model_architecture/)
J_ARCHITECTURE = Path(__file__).resolve().parents[1] / "configs" / "model_architecture" / "ml_j_architecture.json"


class _GridPreparation(nn.Module):
    def __init__(self, grid):
        super().__init__()
        self.grid = grid

    def forward(self, positions, features):
        result = self.grid.prepare_density_batch(
            positions[None], detach_geometry=False, evaluate_ao=True,
            precomputed_controller_features=features)
        self.grid.last_transport_grids = ()
        self.grid.last_transport_grid = None
        self.grid.last_diagnostics = None
        return result


def calibration_scales(sums, counts, species, minimum=1e-5):
    if minimum <= 0 or any(counts[z] <= 0 for z in species):
        raise ValueError("calibration must contain every supported species")
    scales = tuple((x / counts.clamp_min(1)[:, None]).sqrt().clamp_min(minimum)
                   for x in sums)
    if any(not bool(torch.isfinite(s).all()) for s in scales):
        raise ValueError("nonfinite local-feature calibration")
    return scales


class NativeQM9J:
    def __init__(self, boundary, free_atoms, *, architecture=J_ARCHITECTURE,
                 high_l_bound=4., long_range_lmax=2):
        self.boundary, self.device = boundary, boundary.device
        from scripts.qm9_cs_contract import load_architecture
        payload = load_architecture(architecture)
        config = dict(payload["learned_j_config"])
        lr = dict(config["long_range"])
        lr["maximum_degree"] = long_range_lmax
        config["long_range"] = ErfMultipoleEnergyConfig(**lr)
        config["local_high_degree_soft_bound"] = high_l_bound
        self.config = DensitySpaceHartreeConfig(**config)
        if not (self.config.neutral_atom_reference and self.config.external_neutral_atom_reference):
            raise ValueError("requires external exact affine J0")
        self.free_atoms = FreeAtomReferenceBank.load(str(free_atoms))
        # Only readout parameters are new; this is NOT the old independent
        # aspirin J trunk or a silently transferred HCO moment calibration.
        backbone = boundary.grid.master.backbone
        self.master = DensitySpaceLearnedHartree(
            backbone, torch.tensor([1, 6, 7, 8, 9]), self.config,
            free_atom_reference=self.free_atoms).to(self.device)
        backbone.eval().requires_grad_(False)
        self.scales = None
        self.cache = OrderedDict()

    def parameters(self):
        return {n: p for n, p in self.master.named_parameters() if not n.startswith("backbone.")}

    def _clone(self, numbers):
        key = tuple(numbers)
        if key not in self.cache:
            # Topology creation must not perturb any training RNG stream.
            devices = [] if self.device.type == "cpu" else [self.device.index or 0]
            with torch.random.fork_rng(devices=devices):
                clone = DensitySpaceLearnedHartree(
                    self.master.backbone, torch.tensor(key), self.config,
                    free_atom_reference=self.free_atoms).to(self.device)
            params = {n: p.shape for n, p in clone.named_parameters() if not n.startswith("backbone.")}
            if params != {n: p.shape for n, p in self.parameters().items()}:
                raise ValueError("J readout has composition-dependent parameters")
            self.cache[key] = clone
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        clone = self.cache[key]
        # Apply calibration scales only when they changed: re-writing the buffers in place
        # on every call would invalidate graphs that already used them (e.g. two J energies
        # inside one excited-state Lagrangian).
        if self.scales is not None and getattr(clone, "_applied_scales", None) is not self.scales:
            z = clone.atomic_numbers.to(self.device)
            clone.set_local_feature_scales(tuple(s.to(self.device)[z] for s in self.scales))
            clone._applied_scales = self.scales
        return clone

    def prepare(self, row, positions):
        _template, z, (b97, _k) = self.boundary.topology(row)
        features, edges = self.master.backbone.hub_features_and_edges_batch(positions.float()[None], z)
        prepared = functional_call(
            _GridPreparation(b97.grid),
            {"grid.controller." + n: p for n, p in self.boundary.grid.master.named_parameters()},
            (positions, features), strict=False)
        return prepared, self._clone(row["numbers"]), features, edges

    def raw_features(self, row, positions, density, reference):
        prepared, clone, _features, _edges = self.prepare(row, positions)
        ao = prepared.ao.float()
        delta = torch.einsum("bpi,ij,bpj->bp", ao, (density-reference).float(), ao)
        return clone.pool(delta, prepared)[0]

    def energy(self, row, positions, density, reference, *, electron_count=None):
        if self.scales is None:
            raise ValueError("J requires training-only all-species calibration")
        prepared, clone, features, edges = self.prepare(row, positions)
        ao = prepared.ao.float()
        rho = torch.einsum("bpi,ij,bpj->bp", ao, density.float(), ao)
        rho0 = torch.einsum("bpi,ij,bpj->bp", ao, reference.float(), ao)
        count = sum(row["numbers"]) if electron_count is None else electron_count
        result = functional_call(clone, self.parameters(), (rho, prepared), dict(
            reference_density=rho0, total_electron_count=rho.new_tensor([count]),
            compute_potential=False, create_potential_graph=False,
            precomputed_features=features, precomputed_edge_scalars=edges), strict=False)
        return result.energy.sum()

    def contract(self):
        return dict(config=asdict(self.config), initialization="cold J readout; no legacy weights",
            grid="frozen trained native B97 12/5 CDF", geometry="shared frozen l6 encoder; live R derivatives",
            density_reference="same rigid AO P0 as J0 bank, sampled on live grid",
            calibration="all HCNOF, training-only complete-irrep RMS",
            reference="exact affine J0 external; not an integral-free J0 timing claim")
