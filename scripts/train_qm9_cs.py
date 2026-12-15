#!/usr/bin/env python3
"""Cold-start, component-separated QM9 B97 + K trainer (scripts/qm9_cs_boundary.py).

Each component is fit to its own exact teacher-density target, so errors cannot
cancel between components:

  B97 : remainder scalar vs (v_semilocal - V_sl[P0]) and (F_semilocal - F_sl0_affine)
        from the neutral-reference semilocal bank (generate_qm9_sl0_reference_bank.py)
  K   : THC scalar vs exact Delta-K (v_delta_k, F_delta_k) from the K0 bank

Loss = sum over components of the accepted teacher loss
(force/50)^2 + .1 (OO/.6)^2 + (OV/.6)^2 + (lowVV26/.6)^2.  Validation reports
each component and their assembled sum (the full B97K error).  The test split
is never loaded.

Label controls (--loss total-ef / total-efo, total_loss): the same components judged only through their sum, on the
labels of an energy + force data set (total energy and total force) or of an energy + force + Fock data set (plus the
total Fock blocks), so that component errors can cancel.  --component-energy-weight W adds each component's own energy
to its component loss, W (E err / sqrt(N))^2 with E err in mHa (the energy term of the total-label controls, per
component).
"""
from __future__ import annotations

import os

os.environ.setdefault("FOCK_INFERENCE_DISABLE_GPU4PYSCF", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# The runtime's compiled spherical-harmonic and Becke kernels (model/pbe_operator/hub_spoke_grid.py,
# model/grids/becke.py; CUDA default on) have no double backward under aot_autograd, which the force and operator
# losses need (and their donated buffers refuse retain_graph): the trainer keeps them eager.  (Set at import, for the
# trainers that import this module; the M1 runtime no longer imports it, see qm9_local_one_electron.M1_FREE_ATOMS.)
os.environ.setdefault("MLES_SH_COMPILE", "0")
os.environ.setdefault("MLES_BECKE_COMPILE", "0")

import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from model.integrals.one_electron import build_mol
from scripts.data_files import data_file
from scripts.qm9_cs_boundary import ColdComponentBoundary
from scripts.qm9_cs_contract import BOHR_ANG, teacher_errors, teacher_loss

DATASETS = Path(os.environ.get("QM9_DATASETS", os.environ.get("MLES_DATA", "datasets")))   # remote runs override the bank root
COHORT = Path("data/manifests/qm9_wb97xd_def2svpd_c1_2092_100_100_20260927.json")
MANIFEST = Path("data/manifests/qm9_wb97xd_def2svpd_3000_20260925.json")
SOURCES = dict(
    original=dict(teacher=DATASETS / "qm9_wb97xd_def2svpd_3000_20260925/bank/records",
                  k0=DATASETS / "qm9_wb97xd_def2svpd_3000_20260925/k0_exact_bank/records",
                  sl0=DATASETS / "qm9_sl0_reference_20261007/bank3000/records",
                  j0=Path("runs/audits/qm9_wb97xd_3000_20260925/j0_bank/records")),
    extension=dict(teacher=DATASETS / "qm9_wb97xd_def2svpd_c1_subset4683_20261006/bank/records",
                   k0=DATASETS / "qm9_wb97xd_def2svpd_c1_subset4683_20261006/k0_bank/records",
                   sl0=DATASETS / "qm9_sl0_reference_20261007/ext4683/records",
                   j0=DATASETS / "qm9_wb97xd_def2svpd_c1_subset4683_20261006/j0_bank/records"),
)
ADMISSION = DATASETS / "qm9_wb97xd_def2svpd_c1_subset4683_20261006/admission.json"
# Additional teacher banks outside QM9 (e.g. the proton-transfer pilot): QM9_EXTRA_ROOT=<dir> with split.json
# {"train": [...], "validation": [...]} and bank/records, k0/records, sl0/records, j0/records (same generators).
EXTRA_ROOT = os.environ.get("QM9_EXTRA_ROOT")
if EXTRA_ROOT:
    SOURCES["extra"] = dict(teacher=Path(EXTRA_ROOT) / "bank/records", k0=Path(EXTRA_ROOT) / "k0/records",
                            sl0=Path(EXTRA_ROOT) / "sl0/records", j0=Path(EXTRA_ROOT) / "j0/records")
# J-only training on slim records (QM9_SLIM_J_ROOT): teacher + j0 banks only.
SLIM_J = os.environ.get("QM9_SLIM_J_ROOT")
if SLIM_J:
    SOURCES = {src: dict(teacher=Path(SLIM_J) / src / "teacher", j0=Path(SLIM_J) / src / "j0")
               for src in ("original", "extension")}
    ADMISSION = Path(SLIM_J) / "admission.json"
COMPONENTS = ("b97", "k", "j", "jgrid")
_JGRID_CELL = {}


def jgrid_energy(model, record, r, p, p0, shared, device, *, twice):
    """Learned J grid (CDF heads on the shared trunk) with the parameter-free Gaussian-cell Coulomb and AO-charge
    correction (scripts/train_qm9_j_grid.py): the J grid trained alongside B97 and K as component jgrid."""
    from model.integrals.one_electron import overlap_of_positions
    from scripts.qm9_gaussian_cell_j import GaussianCellJ
    from scripts.train_qm9_j_grid import cell_energy, j_grid
    if "cell" not in _JGRID_CELL:
        _JGRID_CELL["cell"] = GaussianCellJ(0.0, 1.0, points="b97", chunk=2048, linear_min_points=10 ** 9)
    cell = _JGRID_CELL["cell"]
    t = record["teacher"]
    tensor = lambda x: torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)  # noqa: E731
    owner = torch.as_tensor(record["owner"], dtype=torch.long, device=device)
    live_s = overlap_of_positions(r[None], tensor(t["overlap"])[None], tensor(record["ip"])[None], owner,
                                  len(record["row"]["numbers"]))[0]
    prepared = j_grid(model, model.j_grid_master, record["row"], r, shared)
    return cell_energy(cell, float(model.config["width_scale"]) * cell.width_scale, prepared, p - p0, live_s, "ao",
                       twice=twice)
FREE_ATOMS = Path(data_file("runs/audits/qm9_wb97xd_3000_20260925/free_atoms_hcnof_def2svpd_wb97xd_r2048.pt"))   # (= qm9_local_one_electron.M1_FREE_ATOMS)
METRICS = ("oo_mha", "ov_mha", "vv_mha", "force_mev_per_ang")


class Records:
    """Teacher, K0 and semilocal-reference records keyed by QM9 config ID."""

    def __init__(self, *, use_extension=True, holdout=()):
        cohort = json.loads(COHORT.read_text())["selected_ids"]
        self.source = {cid: "original" for split in ("train", "validation", "test") for cid in cohort[split]}
        train = list(cohort["train"])
        if use_extension:
            admitted = json.loads(ADMISSION.read_text())["admitted_ids"]
            for cid in admitted:
                self.source[cid] = "extension"
            train += list(admitted)
        extra = dict(train=[], validation=[])
        if EXTRA_ROOT:
            extra = json.loads((Path(EXTRA_ROOT) / "split.json").read_text())
            for cid in extra["train"] + extra["validation"]:
                self.source[cid] = "extra"
        holdout = set(holdout)
        self.roster = dict(train=[c for c in train if c not in holdout],
                           validation=list(cohort["validation"]),
                           validation_ext=[c for c in train if c in holdout],
                           test=list(cohort["test"]),     # held out: qualification only, never trained/selected on
                           extra_train=list(extra["train"]), extra_validation=list(extra["validation"]))
        if set(self.roster["train"]) & set(self.roster["validation"]):
            raise ValueError("train/validation overlap")
        if set(self.roster["test"]) & (set(self.roster["train"]) | set(self.roster["validation"])):
            raise ValueError("test overlaps train/validation")
        self.cache: OrderedDict[str, dict] = OrderedDict()

    def path(self, cid, kind):
        return SOURCES[self.source[cid]][kind] / f"{cid}.npz"

    def complete(self, cid):
        """All four record kinds present (extra banks may be partly generated)."""
        return all(self.path(cid, kind).exists() for kind in SOURCES[self.source[cid]])

    def available(self, split):
        return [c for c in self.roster[split] if self.path(c, "j0" if SLIM_J else "sl0").exists()]

    def load(self, cid):
        entry = self.cache.get(cid)
        if entry is None and SLIM_J:
            teacher = {k: v for k, v in np.load(self.path(cid, "teacher")).items()}
            j0 = np.load(self.path(cid, "j0"))
            mol = build_mol(tuple(int(z) for z in teacher["numbers"]),
                            np.asarray(teacher["positions_ang"]) / BOHR_ANG, "def2-svpd")
            owner = np.concatenate([[a] * (e - s) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())])
            entry = dict(teacher=teacher, p0=np.asarray(j0["p0_total_ao"], dtype=np.float64),
                         ip=mol.intor("int1e_ipovlp", comp=3), owner=owner,
                         target=dict(j=(np.asarray(j0["v_delta_j_ao"], dtype=np.float64),
                                        np.asarray(j0["force_delta_j_fixed_p_ha_per_bohr"]))),
                         row=dict(numbers=teacher["numbers"].tolist(),
                                  positions_ang=teacher["positions_ang"].tolist()))
            self.cache[cid] = entry
            if len(self.cache) > 512:
                self.cache.popitem(last=False)
        elif entry is None:
            teacher = {k: v for k, v in np.load(self.path(cid, "teacher")).items()}
            k0 = np.load(self.path(cid, "k0"))
            sl0 = np.load(self.path(cid, "sl0"))
            j0 = np.load(self.path(cid, "j0"))
            for other in (sl0, j0):
                if float(np.abs(k0["p0_total_ao"] - other["p0_total_ao"]).max()) > 1e-12:
                    raise ValueError(f"{cid}: reference-bank P0 matrices differ")
            mol = build_mol(tuple(int(z) for z in teacher["numbers"]),
                            np.asarray(teacher["positions_ang"]) / BOHR_ANG, "def2-svpd")
            owner = np.concatenate([[a] * (e - s) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())])
            entry = dict(
                teacher=teacher, p0=np.asarray(k0["p0_total_ao"]),
                energy_k0_affine_ha=float(k0["energy_k0_affine_ha"]) if "energy_k0_affine_ha" in k0.files else None,
                ip=mol.intor("int1e_ipovlp", comp=3), owner=owner,
                target=dict(b97=(np.asarray(sl0["v_delta_sl_alpha_ao"]),
                                 np.asarray(sl0["force_delta_sl_fixed_p_ha_per_bohr"])),
                            k=(np.asarray(k0["v_delta_k_alpha_ao"]),
                               np.asarray(k0["force_delta_k_fixed_p_ha_per_bohr"])),
                            j=(np.asarray(j0["v_delta_j_ao"]),
                               np.asarray(j0["force_delta_j_fixed_p_ha_per_bohr"])),
                            # A/B control only: full semilocal target, no affine reference.
                            b97_full=(np.asarray(teacher["v_semilocal_alpha_ao"]),
                                      np.asarray(teacher["force_semilocal_fixed_p_ha_per_bohr"]))),
                # energies of the same targets (the total-label controls, --loss total-ef / total-efo); None where a
                # bank lacks the field
                energy=dict(b97=float(sl0["energy_delta_sl_ha"]) if "energy_delta_sl_ha" in sl0.files else None,
                            b97_full=float(teacher["energy_semilocal_xc_ha"]),
                            k=(float(teacher["energy_exact_exchange_weighted_ha"]) - float(k0["energy_k0_affine_ha"])
                               if "energy_k0_affine_ha" in k0.files else None),
                            j=float(j0["energy_delta_j_ha"]) if "energy_delta_j_ha" in j0.files else None),
                row=dict(numbers=teacher["numbers"].tolist(), positions_ang=teacher["positions_ang"].tolist()))
            self.cache[cid] = entry
            if len(self.cache) > 512:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(cid)
        return entry


def rotate_record(record, rotation):
    """The same molecule rigidly rotated (x -> Q x), with every AO quantity transformed.

    PySCF's ao_rotation_matrix U satisfies S' = U^T S U; U is orthogonal, so
    densities, operators and MO coefficients transform as U^T A U / U^T C, and
    nuclear forces as F Q^T.  Lab-fixed grids make predictions depend on Q.
    """
    t = record["teacher"]
    q = np.asarray(rotation, dtype=np.float64)
    positions = np.asarray(t["positions_ang"]) @ q.T
    mol = build_mol(tuple(int(z) for z in t["numbers"]), positions / BOHR_ANG, "def2-svpd")
    u = mol.ao_rotation_matrix(q)
    if not np.allclose(u.T @ np.asarray(t["overlap"]) @ u, mol.intor("int1e_ovlp"), atol=1e-10):
        raise ValueError("AO rotation convention check failed")
    mat = lambda a: u.T @ np.asarray(a) @ u  # noqa: E731
    teacher = dict(t, positions_ang=positions, overlap=mat(t["overlap"]), p_alpha=mat(t["p_alpha"]),
                   p_beta=mat(t["p_beta"]), mo_coeff=u.T @ np.asarray(t["mo_coeff"]))
    return dict(record, teacher=teacher, p0=mat(record["p0"]), ip=mol.intor("int1e_ipovlp", comp=3),
                target={k: (mat(v), np.asarray(f) @ q.T) for k, (v, f) in record["target"].items()},
                row=dict(record["row"], positions_ang=positions.tolist()))


def canonical_rotation(record):
    """Rows: principal axes of the nuclear-charge second moment, so x -> Q x puts the molecule in its principal
    frame.  The Lebedev rules are invariant under the octahedral group, so the order and signs of the axes do not
    change the grid; only near-degenerate moments (symmetric tops) leave the frame undetermined."""
    t = record["teacher"]
    z = np.asarray(t["numbers"], dtype=np.float64)
    x = np.asarray(t["positions_ang"], dtype=np.float64)
    d = x - (z[:, None] * x).sum(0) / z.sum()
    _, vectors = np.linalg.eigh(np.einsum("i,ij,ik->jk", z, d, d))
    q = vectors.T.copy()
    if np.linalg.det(q) < 0:
        q[2] *= -1.0
    return q


class CanonicalRecords:
    """Records rotated into their principal-axis frame: the lab-fixed grid then acts as a molecular-frame grid
    (rotation-invariant except for symmetric tops).  Frame derivatives are not part of the forces."""

    def __init__(self, base):
        self.base, self.cache = base, OrderedDict()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def load(self, cid):
        entry = self.cache.get(cid)
        if entry is None:
            record = self.base.load(cid)
            entry = rotate_record(record, canonical_rotation(record))
            self.cache[cid] = entry
            if len(self.cache) > 512:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(cid)
        return entry


def component_errors(model, record, components, *, training, device, j_trunk_gradients=False, energies=False):
    """Errors of each component's operator and partial force at the teacher density (teacher_errors); energies=True
    also the energy error of the component against its bank energy (energy_mha, a 0-d tensor; b97, k and jgrid)."""
    t = record["teacher"]

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)

    r = tensor(t["positions_ang"] / BOHR_ANG).requires_grad_(True)
    p = tensor(t["p_alpha"] + t["p_beta"]).requires_grad_(True)
    p0 = tensor(record["p0"])
    features = model.features(record["row"], r)
    out = {}
    for name in components:
        if name == "b97":
            energy, operator = model.b97(record["row"], r, p, p0, features, create_graph=training)
            gradient, = torch.autograd.grad(energy, r, create_graph=training, retain_graph=True)
        elif name == "k":
            energy, operator = model.k(record["row"], r, p, p0, tensor(t["overlap"]),
                                       tensor(record["ip"]), record["owner"], features)
            gradient, = torch.autograd.grad(energy, r, create_graph=training, retain_graph=True)
        elif name == "jgrid":
            # J heads only unless j_trunk_gradients: the trunk enters with detached parameters (the J force still
            # differentiates its features in the geometry)
            shared = (model.features(record["row"], r, detach_parameters=True)
                      if training and not j_trunk_gradients else features)
            energy = jgrid_energy(model, record, r, p, p0, shared, device, twice=training)
            operator, gradient = torch.autograd.grad(energy, (p, r), create_graph=training, retain_graph=True)
            operator = 0.5 * (operator + operator.mT)
        else:
            shared = features
            if training and not j_trunk_gradients:
                shared = model.features(record["row"], r, detach_parameters=True)
            energy = model.j.energy(record["row"], r, p, p0, shared)
            operator, gradient = torch.autograd.grad(energy, (p, r), create_graph=training,
                                                     retain_graph=True)
            operator = 0.5 * (operator + operator.mT)
            if model.j_cell is not None:
                # Parameter-free (trunk/CDF parameters detached): a constant operator and force.
                cell = model.j_cell.energy(model, record["row"], r, p, p0, tensor(t["overlap"]),
                                           tensor(record["ip"]), record["owner"], shared)
                cell_operator, cell_gradient = torch.autograd.grad(cell, (p, r), retain_graph=True)
                operator = operator + 0.5 * (cell_operator + cell_operator.mT).to(operator)
                gradient = gradient + cell_gradient
        target_operator, target_force = record["target"][
            "b97_full" if name == "b97" and model.b97_mode in ("full", "core") else "j" if name == "jgrid" else name]
        out[name] = teacher_errors(operator.double() - tensor(target_operator),
                                   -gradient - tensor(target_force), t, record["ip"], record["owner"])
        if energies:
            if name not in ("b97", "k", "jgrid"):
                raise ValueError(f"component energies are defined for b97, k and jgrid, not {name}")
            target_energy = record["energy"].get(_target_key(model, name))
            if target_energy is None:
                raise ValueError(f"energy target missing: {_target_key(model, name)}")
            out[name]["energy_mha"] = 1000.0 * (energy.double() - float(target_energy))
    return out


def component_energy_term(errors, record, weight):
    """weight * (E err / sqrt(N))^2, E err in mHa (the energy convention of energy_force_loss and total_loss)."""
    return weight * (errors["energy_mha"] / math.sqrt(len(record["teacher"]["numbers"]))).square()


def energy_force_loss(model, record, *, training, device, energy_weight=0.1, energy_scale_mha=1.0, backward_scale=1.0):
    """Control A4: the learned B97 + K part judged only by its energy and its total force at the teacher
    density (no Fock-block terms, no per-component force split).

    The force is the physical fixed-density force of the sum, in the same occupied-transport (constrained)
    convention as every reported force error: the partial derivative at fixed AO density plus the orthonormality
    term of the summed operator (qm9_cs_contract.teacher_errors).  The operator enters only through that force term;
    its blocks are not targets.  (The first version used the partial derivative alone, which leaves the operator
    unconstrained: its Fock blocks and physical forces diverged within 250 steps.)

    Targets: E_sl (teacher grid) + [E_x,weighted - E_K0,affine]; operator and partial force of B97 (+ K) from the bank.
    Loss = mean((F err / 50 meV/A)^2) + energy_weight * (E err / (energy_scale_mha * sqrt(N)))^2 (E err in mHa).
    training=True runs the backward itself, one component graph at a time (the other component's energy, force and
    operator enter as constants: the summed parameter gradient is exactly that of the joint loss).
    Returns (loss value, energy error mHa, force RMS meV/A)."""
    t = record["teacher"]

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)

    p = tensor(t["p_alpha"] + t["p_beta"])
    p0 = tensor(record["p0"])
    target_e = (float(t["energy_semilocal_xc_ha"]) + float(t["energy_exact_exchange_weighted_ha"])
                - float(record["energy_k0_affine_ha"]))
    key_b97 = "b97_full" if model.b97_mode in ("full", "core") else "b97"
    target_op = tensor(record["target"][key_b97][0]) + tensor(record["target"]["k"][0])
    target_f = tensor(record["target"][key_b97][1]) + tensor(record["target"]["k"][1])
    natm = len(t["numbers"])

    def component(name, create_graph):
        r = tensor(t["positions_ang"] / BOHR_ANG).requires_grad_(True)
        pp = p.clone().requires_grad_(True)
        features = model.features(record["row"], r)
        if name == "b97":
            energy, operator = model.b97(record["row"], r, pp, p0, features, create_graph=create_graph)
        else:
            energy, operator = model.k(record["row"], r, pp, p0, tensor(t["overlap"]), tensor(record["ip"]),
                                       record["owner"], features)
        gradient, = torch.autograd.grad(energy, r, create_graph=create_graph, retain_graph=True)
        return energy.double(), -gradient, operator.double()

    def loss_of(energy, force, operator):
        de = 1000.0 * (energy - target_e)
        df = teacher_errors(operator - target_op, force - target_f, t, record["ip"], record["owner"])[
            "force_mev_per_ang"]
        return (df / 50.0).square().mean() + energy_weight * (de / (energy_scale_mha * math.sqrt(natm))).square(), de, df

    values = {}
    for name in ("b97", "k"):
        with torch.enable_grad():
            e, f, o = component(name, False)
        values[name] = (e.detach(), f.detach(), o.detach())
    total, de, df = loss_of(*(values["b97"][i] + values["k"][i] for i in range(3)))
    if training:
        for name, other in (("b97", "k"), ("k", "b97")):
            e, f, o = component(name, True)
            term, _, _ = loss_of(e + values[other][0], f + values[other][1], o + values[other][2])
            (term * backward_scale).backward()
            del e, f, o, term
    return float(total.detach()), float(de.detach()), float(df.detach().square().mean().sqrt())


TOTAL_LOSSES = {"total-ef": "energy + total force", "total-efo": "energy + total force + total Fock blocks"}


def _target_key(model, name):
    return "b97_full" if name == "b97" and model.b97_mode in ("full", "core") else "j" if name == "jgrid" else name


def component_piece(model, record, name, *, graph, device, j_trunk_gradients=False):
    """Energy, partial (fixed AO density) force and operator of one learned component at the teacher density, as in
    component_errors.  graph=True keeps the graph for the parameter gradient (training: force and operator are
    differentiated twice); graph=False returns detached values."""
    t = record["teacher"]

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)

    r = tensor(t["positions_ang"] / BOHR_ANG).requires_grad_(True)
    p = tensor(t["p_alpha"] + t["p_beta"]).requires_grad_(True)
    p0 = tensor(record["p0"])
    with torch.enable_grad():
        if name == "jgrid":
            # J heads only unless j_trunk_gradients (as component_errors): the trunk enters with detached parameters
            shared = model.features(record["row"], r, detach_parameters=graph and not j_trunk_gradients)
            energy = jgrid_energy(model, record, r, p, p0, shared, device, twice=graph)
            operator, gradient = torch.autograd.grad(energy, (p, r), create_graph=graph, retain_graph=graph)
            operator = 0.5 * (operator + operator.mT)
        else:
            features = model.features(record["row"], r)
            if name == "b97":
                energy, operator = model.b97(record["row"], r, p, p0, features, create_graph=graph)
            elif name == "k":
                energy, operator = model.k(record["row"], r, p, p0, tensor(t["overlap"]), tensor(record["ip"]),
                                           record["owner"], features)
            else:
                raise ValueError(f"total-label losses train b97, k and jgrid, not {name}")
            gradient, = torch.autograd.grad(energy, r, create_graph=graph, retain_graph=True)
    values = (energy.double(), -gradient.double(), operator.double())
    return values if graph else tuple(v.detach() for v in values)


def total_loss(model, record, components, *, kind, training, device, energy_weight=0.1, energy_scale_mha=1.0,
               backward_scale=1.0, overlap_weight=0.0, overlap_scale=5.0e-3, j_trunk_gradients=False):
    """Total-label controls: the learned components are judged only through their sum, so their errors can cancel.

    total-ef  : energy and total fixed-density force (the labels of an energy + force data set).
    total-efo : the same plus the total Fock blocks (OO, OV, lowest 26 VV in the teacher MO basis), with the weights
                of the component loss (teacher_loss) applied to the summed operator.
    The force is the physical fixed-density force of the sum (constrained convention with the summed operator,
    teacher_errors), as in every reported force error.  Targets are the sums of the component targets: energies
    E_sl + [E_x,weighted - E_K0,affine] + E_J[P - P0], operators and partial forces from the banks.
    Loss = force (and block) terms + energy_weight * (E err / (energy_scale_mha * sqrt(N)))^2 (E err in mHa), plus the
    label-free overlap residual of the exchange chart (weight overlap_weight) when the K component is trained.

    training=True runs the backward itself, one component graph at a time: the other components' energies, forces and
    operators enter as constants, so the summed parameter gradient is exactly that of the joint loss.  The first
    component's graph is built first and kept while the others are evaluated without one.
    Returns (loss value, energy error mHa, errors of the sum, overlap residual or None)."""
    t = record["teacher"]

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)

    keys = {c: _target_key(model, c) for c in components}
    missing = [keys[c] for c in components if record["energy"].get(keys[c]) is None]
    if missing:
        raise ValueError(f"energy targets missing: {missing}")
    target_e = sum(float(record["energy"][keys[c]]) for c in components)
    target_op = sum(tensor(record["target"][keys[c]][0]) for c in components)
    target_f = sum(tensor(record["target"][keys[c]][1]) for c in components)
    natm = len(t["numbers"])

    def loss_of(energy, force, operator):
        de = 1000.0 * (energy - target_e)
        errors = teacher_errors(operator - target_op, force - target_f, t, record["ip"], record["owner"])
        if kind == "total-efo":
            base = teacher_loss(errors, force_loss="mse")
        elif kind == "total-ef":
            base = (errors["force_mev_per_ang"] / 50.0).square().mean()
        else:
            raise ValueError(f"unknown total loss {kind!r}")
        return base + energy_weight * (de / (energy_scale_mha * math.sqrt(natm))).square(), de, errors

    def overlap_term():
        residual = model.k_overlap_residual(model._k_points_last)
        return residual, overlap_weight * residual / overlap_scale ** 2

    if not training:
        values = {c: component_piece(model, record, c, graph=False, device=device) for c in components}
        loss, de, errors = loss_of(*(sum(values[c][i] for c in components) for i in range(3)))
        return float(loss), float(de), {k: v.detach() for k, v in errors.items()}, None

    first, rest = components[0], components[1:]
    live = component_piece(model, record, first, graph=True, device=device, j_trunk_gradients=j_trunk_gradients)
    residual = penalty = None
    if first == "k" and overlap_weight > 0:
        residual, penalty = overlap_term()
    values = {first: tuple(v.detach() for v in live)}
    for c in rest:
        values[c] = component_piece(model, record, c, graph=False, device=device)
    total, de, errors = None, None, None
    for c in components:
        if c != first:
            live = component_piece(model, record, c, graph=True, device=device, j_trunk_gradients=j_trunk_gradients)
            if c == "k" and overlap_weight > 0:
                residual, penalty = overlap_term()
        summed = [live[i] + sum(values[o][i] for o in components if o != c) for i in range(3)]
        term, de_c, errors_c = loss_of(*summed)
        if c == first:          # the loss value and errors of the sum (identical in every component's pass)
            total, de, errors = term.detach(), de_c.detach(), {k: v.detach() for k, v in errors_c.items()}
        if c == "k" and penalty is not None:
            term = term + penalty
            penalty = None
        if not bool(torch.isfinite(term)):
            raise FloatingPointError(f"nonfinite {kind} loss ({c} pass)")
        (term * backward_scale).backward()
        del live, summed, term, errors_c
    return float(total), float(de), errors, (None if residual is None else float(residual.detach()))


class Pool:
    """Pooled signed-element RMS (sum of squares / count), as in the project metrics."""

    def __init__(self):
        self.sq, self.n = {}, {}

    def add(self, prefix, errors):
        for key in METRICS:
            value = errors[key].detach().double()
            self.sq[f"{prefix}_{key}"] = self.sq.get(f"{prefix}_{key}", 0.) + float(value.square().sum())
            self.n[f"{prefix}_{key}"] = self.n.get(f"{prefix}_{key}", 0) + value.numel()

    def result(self):
        return {k: math.sqrt(self.sq[k] / self.n[k]) for k in self.sq}


def evaluate(model, records, names, components, device, total=None, component_energy_weight=0.0):
    """Validation metrics per component and of their assembled sum; loss = the sum of the component losses.
    total (dict kind=, energy_weight=; the total-label controls): also the total loss and the energy errors of the
    sum (total_*), and loss = the total loss, so that best.pt is chosen on the labels the run trains on.
    component_energy_weight > 0: the component losses include their energy terms, and the energy errors of each
    component and of the assembled sum are reported (<component>_energy_rms_mha, assembled_energy_rms_mha)."""
    pool, losses = Pool(), {c: 0. for c in components}
    total_value, energy_sq, energy_abs = 0., 0., 0.
    with_energy = component_energy_weight > 0
    component_energy_sq = {c: 0. for c in (*components, "assembled")}
    for name in names:
        record = records.load(name)
        errors = component_errors(model, record, components, training=False, device=device, energies=with_energy)
        for c in components:
            pool.add(c, errors[c])
            losses[c] += float(teacher_loss(errors[c], force_loss="mse")) / len(names)
            if with_energy:
                losses[c] += float(component_energy_term(errors[c], record, component_energy_weight)) / len(names)
                component_energy_sq[c] += float(errors[c]["energy_mha"]) ** 2 / len(names)
        if with_energy:
            component_energy_sq["assembled"] += sum(float(errors[c]["energy_mha"]) for c in components) ** 2 / len(names)
        if len(components) > 1:
            pool.add("assembled", {k: sum(errors[c][k] for c in components) for k in METRICS})
        del errors
        if total is not None:
            value, de, errors, _ = total_loss(model, record, components, kind=total["kind"], training=False,
                                              device=device, energy_weight=total["energy_weight"])
            pool.add("total", errors)
            total_value += value / len(names)
            energy_sq += de * de / len(names)
            energy_abs += abs(de) / len(names)
            del errors
    out = dict(**pool.result(), **{f"{c}_loss": v for c, v in losses.items()}, loss=sum(losses.values()))
    if with_energy:
        out.update({f"{c}_energy_rms_mha": math.sqrt(v) for c, v in component_energy_sq.items()})
    if total is not None:
        out.update(component_loss=out["loss"], total_loss=total_value, total_energy_rms_mha=math.sqrt(energy_sq),
                   total_energy_mae_mha=energy_abs, loss=total_value)
    return out


def parse_overrides(items):
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def calibrate_j(model, records, names, device, emit):
    """Training-only per-species RMS of the J readout's local density features."""
    from scripts.qm9_cs_ml_j import calibration_scales
    from scripts.qm9_cs_contract import SPECIES
    config = model.j.inner.config
    for z in SPECIES:
        if not any(z in records.load(n)["row"]["numbers"] for n in names):
            names = names + [next(n for n in records.available("train")
                                  if z in records.load(n)["row"]["numbers"])]
    sums = [torch.zeros(119, config.radial_channels, dtype=torch.float64, device=device)
            for _ in range(config.density_lmax + 1)]
    counts = torch.zeros(119, dtype=torch.float64, device=device)
    for name in names:
        rec = records.load(name)
        t = rec["teacher"]
        r = torch.as_tensor(t["positions_ang"] / BOHR_ANG, device=device, dtype=torch.float64)
        p = torch.as_tensor(t["p_alpha"] + t["p_beta"], device=device, dtype=torch.float64)
        p0 = torch.as_tensor(rec["p0"], device=device, dtype=torch.float64)
        with torch.no_grad():
            values = model.j.raw_features(rec["row"], r, p, p0, model.features(rec["row"], r))
            z = torch.as_tensor(rec["row"]["numbers"], device=device)
            counts.index_add_(0, z, torch.ones(len(z), dtype=torch.float64, device=device))
            for total, value in zip(sums, values, strict=True):
                total.index_add_(0, z, value.double().square().sum(dim=(0, 3)))
    model.j.scales = calibration_scales(sums, counts, SPECIES)
    emit(dict(event="j-calibration", frames=len(names),
              species_counts={str(z): float(counts[z]) for z in SPECIES}))


def rotation_spread(model, records, names, components, device, count, seed=11, canonical=False):
    """RMS deviation of force/operator errors across rigid rotations (lab-grid orientation noise).  ``canonical``:
    each rotated copy is put back into its principal-axis frame, as the canonical-frame model does."""
    from scipy.spatial.transform import Rotation
    rotations = [np.eye(3)] + list(Rotation.random(count - 1, random_state=seed).as_matrix())
    sq, n = {}, {}
    for name in names:
        base = records.load(name)
        per = {c: [] for c in components}
        for q in rotations:
            record, total = rotate_record(base, q), q
            if canonical:
                frame = canonical_rotation(record)
                record, total = rotate_record(record, frame), frame @ q
            errors = component_errors(model, record, components, training=False, device=device)
            for c in components:
                # Back to the reference frame before comparing orientations.
                per[c].append(errors[c]["force_mev_per_ang"].detach().double().cpu().numpy() @ total)
            del errors
        for c in components:
            values = np.asarray(per[c])
            dev = values - values.mean(0, keepdims=True)
            sq[c] = sq.get(c, 0.) + float(np.sum(dev ** 2)); n[c] = n.get(c, 0) + dev.size
        total = sum(np.asarray(per[c]) for c in components)
        dev = total - total.mean(0, keepdims=True)
        sq["assembled"] = sq.get("assembled", 0.) + float(np.sum(dev ** 2))
        n["assembled"] = n.get("assembled", 0) + dev.size
    return {f"{k}_rotation_spread_mev_per_ang": math.sqrt(sq[k] / n[k]) for k in sq}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-limit", type=int, default=100)
    p.add_argument("--components", default="b97,k")
    p.add_argument("--b97-angular", type=int, default=110)
    p.add_argument("--lr-trunk", type=float, default=1e-4)
    p.add_argument("--lr-b97", type=float, default=2e-4)
    p.add_argument("--lr-k", type=float, default=2e-4)
    p.add_argument("--lr-core", type=float, default=2e-4)
    p.add_argument("--lr-j", type=float, default=2e-4)
    p.add_argument("--lr-jgrid", type=float, default=1e-4, help="J grid CDF heads (component jgrid)")
    p.add_argument("--j-grid-shell-plan", default=None, help="component jgrid: J grid shell-subset plan (B97 rule)")
    p.add_argument("--k-shells", type=int, default=6)
    p.add_argument("--k-angular", type=int, default=50)
    p.add_argument("--k-inner-drop", type=int, default=0,
                   help="K chart: the --k-shells nodes are the outer ones of a (k-shells + drop)-node quantile rule "
                        "(5 + drop 1 keeps the 6-shell chart's shells 1-5 where they are)")
    p.add_argument("--k-gram-iterations", type=int, default=4, help="0 = exact dense solve")
    p.add_argument("--k-overlap-weight", type=float, default=0.0,
                   help="weight of the label-free K chart overlap residual (ColdComponentBoundary.k_overlap_residual) "
                        "added to the K loss as weight * mean square / scale^2; 0 = off")
    p.add_argument("--k-overlap-scale", type=float, default=5.0e-3,
                   help="scale of the K chart overlap residual (RMS element of the orthonormalised residual)")
    p.add_argument("--k-weights", choices=("dual", "quadrature"), default="dual",
                   help="K point weights: dual = product-Gram overlap duals (--k-gram-iterations), quadrature = the "
                        "chart's own quadrature weights w_p |phi(p)|^2 (no overlap fit)")
    p.add_argument("--b97-full-integrand", action="store_true", help="alias of --b97-mode full")
    p.add_argument("--b97-mode", default="remainder", choices=("remainder", "full", "core"))
    p.add_argument("--core-radius-heavy", type=float, default=0.7)
    p.add_argument("--core-radius-h", type=float, default=0.35)
    p.add_argument("--cell-saturation", type=float, default=0.0,
                   help="cell-aware radial saturation margin for the B97 grid (0 = off; e.g. 1.4)")
    p.add_argument("--becke-iterations", type=int, default=3,
                   help="Becke cell-function iterations for the B97 partition (3 = original)")
    p.add_argument("--heavy-shells", type=int, default=12, help="B97 (= ML-J) radial shells of C/N/O/F")
    p.add_argument("--hydrogen-shells", type=int, default=5, help="B97 (= ML-J) radial shells of H")
    p.add_argument("--b97-shell-plan", default="none",
                   help="static B97 shell-subset plan (scripts/qm9_cs_grid_plans.py): none, s0_26, "
                        "s0_drop, or tokens such as heavy0=26")
    p.add_argument("--j-own-trunk", action="store_true", help="J gets its own geometry encoder")
    p.add_argument("--lr-j-trunk", type=float, default=2.5e-5)
    p.add_argument("--j-trunk-gradients", action="store_true",
                   help="let the J loss train the shared trunk (default: blocked)")
    p.add_argument("--j-grid-gradients", action="store_true",
                   help="let the J loss move the B97 radial CDF (default: blocked)")
    p.add_argument("--calibration-frames", type=int, default=128)
    p.add_argument("--j-cell-omega", type=float, default=None,
                   help="add the parameter-free Gaussian-cell Hartree on the K chart with an erf(omega r)/r "
                        "kernel (0: full 1/r); ML-J learns the remainder")
    p.add_argument("--j-cell-width-scale", type=float, default=1.0)
    p.add_argument("--j-cell-no-neutralize", action="store_true")
    p.add_argument("--j-cell-charge", choices=["raw", "global", "ao"], default=None,
                   help="cell-charge tie to tr(S dP): raw, global (= neutralize) or ao (per-AO, local); "
                        "default from --j-cell-no-neutralize")
    p.add_argument("--j-cell-points", choices=["kchart", "b97"], default="kchart")
    p.add_argument("--j-local", action="store_true",
                   help="replace the ML-J readout by the GNN-free local moment correction (scripts/qm9_local_j.py)")
    p.add_argument("--j-local-options", default=None,
                   help='JSON keyword options of LocalHartreeCorrection, e.g. {"radial": 12, "pair_quadrupole": true}')
    p.add_argument("--j-override", action="append", default=[], metavar="KEY=VALUE",
                   help="DensitySpaceHartreeConfig override for the J readout (repeatable)")
    p.add_argument("--init-from", type=Path,
                   help="start from this checkpoint's weights (fresh optimizer); missing modules stay cold")
    p.add_argument("--spherical-transport", default=None, metavar="JSON",
                   help="promote the B97 grid to the learned spherical-density (Moser-flow) transport after "
                        "--init-from; JSON SphericalTransportConfig options ('{}' = defaults: L=4, spoke mode)")
    p.add_argument("--lr-transport", type=float, default=2e-5, help="learning rate of the spherical-transport head")
    p.add_argument("--rotation-augment", action="store_true", help="random rigid rotation per TRAIN sample")
    p.add_argument("--canonical-frame", action="store_true",
                   help="rotate every molecule into its principal-axis frame (molecular-frame grid; no augmentation)")
    p.add_argument("--rotation-eval", type=int, default=0, help="molecules for the rotation-spread metric")
    p.add_argument("--rotation-count", type=int, default=6)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--cosine", action="store_true")
    p.add_argument("--clip", type=float, default=100.)
    p.add_argument("--train-limit", type=int, default=0, help="restrict to the first N available TRAIN IDs")
    p.add_argument("--train-ids", type=Path, help="JSON list: fixed TRAIN subset (screening runs)")
    p.add_argument("--eval-ids", type=Path, help="JSON list: evaluation IDs instead of validation100")
    p.add_argument("--no-extension", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--resume-if-exists", action="store_true", help="continue OUTPUT/last.pt when it exists (requeue)")
    p.add_argument("--stop-at", type=int, default=0, help="stop after this step (schedule still over --steps)")
    p.add_argument("--k-seed-b97", action="store_true",
                   help="start the K CDF heads from the B97 grid's heads (after --init-from; not on resume)")
    p.add_argument("--freeze", default="",
                   help="comma-separated optimizer groups to freeze (requires_grad off, not in the optimizer), e.g. "
                        "trunk,core: a heads-only run; a frozen T = I core takes the exact identity-dual path")
    p.add_argument("--reset-core", action="store_true",
                   help="ablation: reset the K dualizer T to the analytic identity after --init-from")
    p.add_argument("--memory-fraction", type=float, default=0.0,
                   help="cap this process's CUDA memory (share the GPU with another run)")
    p.add_argument("--seed", type=int, default=20261007)
    p.add_argument("--device", default="cuda")
    p.add_argument("--thc-pair-cutoff", type=float, default=None,
                   help="K THC pair range (A) during training; default: the checkpoint/model config (6)")
    p.add_argument("--loss", choices=["component", "ef", *TOTAL_LOSSES], default="component",
                   help="ef: control A4, energies + total fixed-density forces of B97 + K only; total-ef / total-efo: "
                        "every trained component judged through the sum only, on energy + total force (+ total Fock "
                        "blocks), see total_loss")
    p.add_argument("--ef-energy-weight", type=float, default=0.1, help="energy weight of --loss ef / total-*")
    p.add_argument("--component-energy-weight", type=float, default=0.0,
                   help="--loss component: add each component's energy term, W (E err mHa / sqrt(N))^2 (0: none, "
                        "the published recipe; 0.1: the weight of the total-label controls)")
    p.add_argument("--extra-fraction", type=float, default=0.0,
                   help="fraction of each batch drawn from the QM9_EXTRA_ROOT train roster (0 = QM9 only)")
    a = p.parse_args()
    # data parallel under torchrun (as scripts/train_tm_cs.py): every rank trains its share of
    # each batch, the gradients are summed over the ranks (the single-process full-batch gradient), rank 0 alone
    # evaluates, logs and saves.  M1_DIST_BACKEND (default nccl; gloo for single-GPU tests: LOCAL_RANK modulo devices)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    dist = None
    if world > 1:
        import datetime
        import torch.distributed as dist
        local = int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count()
        torch.cuda.set_device(local)
        dist.init_process_group(os.environ.get("M1_DIST_BACKEND", "nccl"), timeout=datetime.timedelta(hours=3))
        a.device = f"cuda:{local}"
    if a.resume_if_exists and (a.output / "last.pt").exists():
        a.resume = a.output / "last.pt"
    a.output.mkdir(parents=True, exist_ok=bool(a.resume) or world > 1)   # a resumed run continues its own directory
    if world > 1:
        dist.barrier()
    if a.memory_fraction and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    os.environ["MLES_BECKE_ITERATIONS"] = str(a.becke_iterations)
    if a.b97_full_integrand:
        a.b97_mode = "full"
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    device = torch.device(a.device)
    components = tuple(a.components.split(","))
    total_spec = dict(kind=a.loss, energy_weight=a.ef_energy_weight) if a.loss in TOTAL_LOSSES else None
    if total_spec is not None and not set(components) <= {"b97", "k", "jgrid"}:
        raise ValueError("--loss total-* trains components drawn from b97,k,jgrid")
    if not set(components) <= set(COMPONENTS):
        raise ValueError("components must be drawn from b97,k,j,jgrid")
    if a.component_energy_weight > 0 and (a.loss != "component" or not set(components) <= {"b97", "k", "jgrid"}):
        raise ValueError("--component-energy-weight applies to --loss component with components from b97,k,jgrid")
    log = (a.output / "metrics.jsonl").open("a") if rank == 0 else None

    def emit(row):
        if rank != 0:
            return
        row = dict(row, time=time.time(), gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30
                   if device.type == "cuda" else 0.)
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps(row), flush=True)

    records = Records(use_extension=not a.no_extension)
    if a.canonical_frame:
        if a.rotation_augment:
            raise ValueError("--canonical-frame replaces --rotation-augment")
        records = CanonicalRecords(records)
    model = ColdComponentBoundary(MANIFEST, device=device, b97_angular=a.b97_angular, seed=a.seed,
                                  k_shells=a.k_shells,
                                  k_angular=a.k_angular, k_gram_iterations=a.k_gram_iterations,
                                  k_weights=a.k_weights,
                                  b97_mode=a.b97_mode, core_radius_heavy=a.core_radius_heavy,
                                  core_radius_h=a.core_radius_h, cell_saturation=a.cell_saturation,
                                  heavy_shells=a.heavy_shells, hydrogen_shells=a.hydrogen_shells,
                                  b97_shell_plan=a.b97_shell_plan, k_inner_drop=a.k_inner_drop)
    if "j" in components:
        model.attach_j(FREE_ATOMS, grid_gradients=a.j_grid_gradients,
                       overrides=parse_overrides(a.j_override), own_trunk=a.j_own_trunk)
        if a.j_local:
            import json as _json
            from scripts.qm9_local_j import LocalJ
            model.j = LocalJ(model, **_json.loads(a.j_local_options or "{}"))
        if a.j_cell_omega is not None:
            from scripts.qm9_gaussian_cell_j import GaussianCellJ
            model.j_cell = GaussianCellJ(a.j_cell_omega, a.j_cell_width_scale, not a.j_cell_no_neutralize,
                                         points=a.j_cell_points, charge=a.j_cell_charge)
    if a.init_from:
        from scripts.qm9_cs_grid_plans import load_module_state
        source = torch.load(a.init_from, map_location="cpu", weights_only=False)["model"]
        for name, module in model.modules().items():
            if name in source:
                # Strict load; a source of another B97 radial rank keeps the new grid's
                # template-shaped buffers (identical to load_state_dict when shapes match).
                load_module_state(module, source[name])
        if model.j is not None and "j_scales" in source and "j" in source:
            model.j.scales = tuple(s.to(device) for s in source["j_scales"])
    if a.k_seed_b97 and not (a.resume or (a.resume_if_exists and (a.output / "last.pt").exists())):
        emit(dict(event="k-heads-seeded-from-b97", tensors=model.seed_k_heads_from_b97()))
    if a.thc_pair_cutoff is not None:
        model.config["thc_pair_cutoff_angstrom"] = float(a.thc_pair_cutoff)
    if a.spherical_transport is not None:
        cfg = model.enable_spherical_transport(json.loads(a.spherical_transport))
        emit(dict(event="spherical-transport", config={k: v for k, v in vars(cfg).items()}))
    if a.reset_core:
        with torch.no_grad():   # T = I: zero element couplings and the environment network output
            model.core.radial_couplings.zero_()
            model.core.environment_network[-1].weight.zero_()
            model.core.environment_network[-1].bias.zero_()
    rates = dict(trunk=a.lr_trunk, b97_cdf=a.lr_b97, k_cdf=a.lr_k, core=a.lr_core, j=a.lr_j,
                 j_trunk=a.lr_j_trunk, transport=a.lr_transport)
    groups = model.parameter_groups(rates)
    frozen = {name for name in a.freeze.split(",") if name}
    if frozen - {g["name"] for g in groups}:
        raise ValueError(f"--freeze: unknown groups {sorted(frozen - {g['name'] for g in groups})}")
    for g in groups:
        if g["name"] in frozen:
            for q in g["params"]:
                q.requires_grad_(False)
    groups = [g for g in groups if g["name"] not in frozen]
    state = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    if "jgrid" in components:
        # the learned J grid trained alongside B97 and K: its CDF heads start from the B97 heads (cold or init-from)
        # or from a saved J grid (resume / --init-from carrying j_master)
        if state is not None:
            model.load_state_dict(state["model"])
        j_master = model.new_j_grid_master("b97", a.j_grid_shell_plan)
        heads = (state or {}).get("j_master")
        if heads is None and a.init_from:
            heads = torch.load(a.init_from, map_location="cpu", weights_only=False).get("j_master")
        if heads is not None:
            j_master.load_state_dict(heads, strict=False)
        for name, parameter in j_master.named_parameters():
            if not name.startswith("backbone."):
                parameter.requires_grad_(True)
        model.j_grid_master = j_master
        groups.append(dict(name="j_grid", params=[q for n, q in j_master.named_parameters()
                                                  if not n.startswith("backbone.")], lr=a.lr_jgrid))
    for g in groups:
        g["base_lr"] = g["lr"]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.)
    step0 = 0
    if state is not None:
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        step0 = int(state["step"])
    params = [q for g in groups for q in g["params"]]
    trained = [q for q in params if q.requires_grad]
    if world > 1:
        with torch.no_grad():                       # identical start on every rank
            extra = [model.j_grid_master] if getattr(model, "j_grid_master", None) is not None else []
            for module in list(model.modules().values()) + extra:
                for q in list(module.parameters()) + list(module.buffers()):
                    if q.is_floating_point():
                        if q.data.is_contiguous():
                            dist.broadcast(q.data, src=0)
                        else:                         # (strided buffers: broadcast a contiguous copy)
                            buf = q.data.contiguous()
                            dist.broadcast(buf, src=0)
                            q.data.copy_(buf)

    def all_reduce_gradients():
        """Sum every trained gradient over the ranks (missing gradients count as zero), one flat buffer per dtype."""
        by_dtype = {}
        for q in trained:
            if q.grad is None:
                q.grad = torch.zeros_like(q)
            by_dtype.setdefault(q.grad.dtype, []).append(q)
        for qs in by_dtype.values():
            flat = torch.cat([q.grad.reshape(-1) for q in qs])
            dist.all_reduce(flat)
            offset = 0
            for q in qs:
                q.grad.copy_(flat[offset:offset + q.numel()].view_as(q.grad))
                offset += q.numel()

    natoms_of = {}

    def share(batch):
        """This rank's names of the batch: longest-processing-time on natoms^2 (the same on every rank)."""
        if world == 1:
            return list(batch)
        for n in batch:
            if n not in natoms_of:
                natoms_of[n] = int(np.load(records.path(n, "teacher"))["numbers"].shape[0])
        load, mine = [0.] * world, []
        for n in sorted(batch, key=lambda n: (-natoms_of[n], n)):
            r = min(range(world), key=lambda i: (load[i], i))
            load[r] += natoms_of[n] ** 2
            if r == rank:
                mine.append(n)
        return mine
    if rank == 0:
        (a.output / "identity.json").write_text(json.dumps(dict(
        args={k: str(v) for k, v in vars(a).items()}, contract=model.contract(),
        groups={g["name"]: dict(count=sum(q.numel() for q in g["params"]), lr=g["lr"]) for g in groups},
        roster={k: len(v) for k, v in records.roster.items()}, test_accessed=False, world_size=world), default=str,
        indent=1))

    if "j" in components and not a.resume and model.j.scales is None:
        names = records.available("train")[:a.calibration_frames]
        if a.j_local:
            model.j.calibrate(records, names, device)
            emit(dict(event="j-calibration", frames=len(names), kind="local-moments"))
        else:
            calibrate_j(model, records, names, device, emit)
    validation = records.available("validation")[:a.eval_limit]
    fixed_train = None
    if a.train_ids:
        fixed_train = json.loads(a.train_ids.read_text())
        if not set(fixed_train) <= set(records.roster["train"]):
            raise ValueError("--train-ids must be TRAIN identities")
    if a.eval_ids:
        validation = json.loads(a.eval_ids.read_text())
        if fixed_train and set(validation) & set(fixed_train):
            raise ValueError("evaluation and training IDs overlap")
        if not set(validation) <= set(records.roster["train"]) | set(records.roster["validation"]):
            raise ValueError("evaluation IDs must be TRAIN/validation identities; never test")
    best = math.inf

    def transport_stats():
        """Size of the learned spherical transport in this step's grids: the largest angular displacement of a point
        (degrees) and the range of the angular Jacobian 1/rho, over the composition controllers used."""
        if model.transport_config is None:
            return {}
        from model.pbe_operator.spherical_density_transport import SphericalTransportHubSpokeGridController
        disp, jmin, jmax = [], [], []
        for b97, _ in model.clones.values():
            for m in b97.modules():
                summary = getattr(m, "last_transport_summary", None) \
                    if isinstance(m, SphericalTransportHubSpokeGridController) else None
                if summary:
                    disp.append(float(summary["maximum_angular_displacement_radians"]))
                    jmin.append(float(summary["minimum_angular_jacobian"]))
                    jmax.append(float(summary["maximum_angular_jacobian"]))
        if not disp:
            return {}
        return dict(transport_max_displacement_deg=math.degrees(max(disp)), transport_jacobian_min=min(jmin),
                    transport_jacobian_max=max(jmax))

    def save(filename, step):
        if rank != 0:
            return
        tmp = a.output / (filename + ".tmp")
        extra = ({} if model.j_grid_master is None or "jgrid" not in components else dict(
            j_master={n: v.detach().cpu() for n, v in model.j_grid_master.named_parameters()
                      if not n.startswith("backbone.")},
            j_grid=dict(template="b97", shell_plan=a.j_grid_shell_plan)))     # loadable as MLES_J_GRID
        torch.save(dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        contract=model.contract(), args=vars(a), **extra), tmp)
        tmp.replace(a.output / filename)

    extra_validation = [c for c in records.roster["extra_validation"] if records.complete(c)]

    def run_eval(step):
        nonlocal best
        if rank != 0:                      # rank 0 evaluates and saves; the others wait for it
            dist.barrier()
            return
        model.trunk.eval()
        result = evaluate(model, records, validation, components, device, total=total_spec,
                          component_energy_weight=a.component_energy_weight)
        if a.rotation_eval:
            result.update(rotation_spread(model, records, validation[:a.rotation_eval], components,
                                          device, a.rotation_count, canonical=a.canonical_frame))
        selection = result["loss"]
        if extra_validation:
            extra = evaluate(model, records, extra_validation, components, device, total=total_spec,
                             component_energy_weight=a.component_energy_weight)
            emit(dict(event="evaluation", step=step, split="extra_validation", molecules=len(extra_validation),
                      **extra))
            selection += extra["loss"]
        model.trunk.train()
        emit(dict(event="evaluation", step=step, split="validation", molecules=len(validation), **result,
                  selection_loss=selection))
        if selection < best:
            best = selection
            save("best.pt", step)
        save("last.pt", step)
        if world > 1:
            dist.barrier()

    if step0 == 0:
        run_eval(0)
    else:   # a resumed run continues with a fresh batch order and fresh rotations, not a replay of the first steps
        random.seed(a.seed + 1000003 * step0)
    order, cursor = [], 0
    for step in range(step0 + 1, a.steps + 1):
        if cursor + a.batch > len(order):
            order = list(fixed_train) if fixed_train else records.available("train")
            if a.train_limit:
                order = order[:a.train_limit]
            random.shuffle(order); cursor = 0
        batch = order[cursor:cursor + a.batch]; cursor += a.batch
        if a.extra_fraction > 0:
            pool = [c for c in records.roster["extra_train"] if records.complete(c)]
            n_extra = sum(random.random() < a.extra_fraction for _ in batch)
            batch = batch[:len(batch) - n_extra] + random.sample(pool, min(n_extra, len(pool)))
        scale = min(1., step / max(1, a.warmup))
        if a.cosine:
            scale *= 0.5 * (1 + math.cos(math.pi * min(1., step / a.steps)))
        for g in groups:
            g["lr"] = g["base_lr"] * scale
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); tick = time.perf_counter()
        totals = ({c: 0. for c in components} if total_spec is None
                  else {"total": 0., "total_energy_abs_mha": 0., "total_force_rms_mev": 0.})
        if total_spec is None and a.component_energy_weight > 0:
            totals.update({f"{c}_energy_abs_mha": 0. for c in components})
        extras = {"k_overlap_rms": 0.} if a.k_overlap_weight > 0 else {}
        for name in share(batch):
            record = records.load(name)
            if a.rotation_augment:
                from scipy.spatial.transform import Rotation
                if world == 1:
                    seed = random.getrandbits(32)
                else:                      # per (step, molecule): the same rotation whichever rank trains it
                    import hashlib
                    seed = int(hashlib.sha256(f"{a.seed}:{step}:{name}".encode()).hexdigest()[:8], 16)
                record = rotate_record(record, Rotation.random(random_state=seed).as_matrix())
            if total_spec is not None:
                # the backward (scaled by the batch) runs inside, one component graph at a time
                term, de, errors, residual = total_loss(
                    model, record, components, kind=a.loss, training=True, device=device,
                    energy_weight=a.ef_energy_weight, backward_scale=1.0 / len(batch),
                    overlap_weight=a.k_overlap_weight, overlap_scale=a.k_overlap_scale,
                    j_trunk_gradients=a.j_trunk_gradients)
                if not math.isfinite(term):
                    raise FloatingPointError(f"nonfinite {a.loss} loss on {name}")
                totals["total"] += term / len(batch)
                totals["total_energy_abs_mha"] += abs(de) / len(batch)
                totals["total_force_rms_mev"] += float(errors["force_mev_per_ang"].square().mean().sqrt()) / len(batch)
                if residual is not None:
                    extras["k_overlap_rms"] += math.sqrt(residual) / len(batch)
                del errors
                continue
            if a.loss == "ef":
                if set(components) != {"b97", "k"}:
                    raise ValueError("--loss ef trains the B97 + K pair")
                # the backward (scaled by the batch) runs inside; gradients accumulate over the batch
                term, de, df = energy_force_loss(model, record, training=True, device=device,
                                                 energy_weight=a.ef_energy_weight, backward_scale=1.0 / len(batch))
                if not math.isfinite(term):
                    raise FloatingPointError(f"nonfinite EF loss on {name}")
                totals["b97"] += term / len(batch)            # logged as b97_loss: the EF loss
                totals["k"] += abs(de) / len(batch)          # logged as k_loss: mean |energy error| (mHa)
                continue
            # One backward per component: the peak holds one component graph, not all of
            # them.  The trunk forward is repeated per component; gradients are identical.
            for c in components:
                errors = component_errors(model, record, (c,), training=True, device=device,
                                          j_trunk_gradients=a.j_trunk_gradients,
                                          energies=a.component_energy_weight > 0)
                term = teacher_loss(errors[c], force_loss="mse")
                if a.component_energy_weight > 0:
                    term = term + component_energy_term(errors[c], record, a.component_energy_weight)
                    totals[f"{c}_energy_abs_mha"] += float(errors[c]["energy_mha"].detach().abs()) / len(batch)
                if c == "k" and a.k_overlap_weight > 0:
                    residual = model.k_overlap_residual(model._k_points_last)
                    extras["k_overlap_rms"] += float(residual.detach().sqrt()) / len(batch)
                    term = term + a.k_overlap_weight * residual / a.k_overlap_scale ** 2
                if not bool(torch.isfinite(term)):
                    raise FloatingPointError(f"nonfinite {c} loss on {name}")
                totals[c] += float(term.detach()) / len(batch)
                (term / len(batch)).backward()
                del errors, term
        if world > 1:
            all_reduce_gradients()
            summed = torch.tensor(list(totals.values()), dtype=torch.float64, device=device)
            dist.all_reduce(summed)
            totals = {c: float(v) for c, v in zip(totals, summed.tolist())}
        # Per-group clipping: one component's large gradients cannot throttle another's.
        norms = {g["name"]: float(torch.nn.utils.clip_grad_norm_(g["params"], a.clip,
                                                                  error_if_nonfinite=True))
                 for g in groups}
        norm = math.sqrt(sum(v * v for v in norms.values()))
        optimizer.step()
        torch.cuda.synchronize()
        emit(dict(event="update", step=step, batch=batch, gradient_norm=float(norm), lr_scale=scale,
                  group_norms=norms,
                  seconds=time.perf_counter() - tick, train_pool=len(order),
                  **({(f"{c}_loss" if c in components else c): v for c, v in totals.items()} if total_spec is None else
                     dict(total_loss=totals["total"], total_energy_abs_mha=totals["total_energy_abs_mha"],
                          total_force_rms_mev=totals["total_force_rms_mev"])),
                  **extras, **transport_stats()))
        if step % a.eval_every == 0 or step == a.steps or step == a.stop_at:
            run_eval(step)
        elif step % 50 == 0:
            save("last.pt", step)
            if world > 1:
                dist.barrier()
        if a.stop_at and step >= a.stop_at:
            # stop inside the --steps schedule (the learning rate keeps its --steps cosine), e.g. M1 at 2500 of 8000
            save(f"step{step}.pt", step)
            emit(dict(event="stopped", step=step))
            return
    emit(dict(event="complete", best_validation_loss=best))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
