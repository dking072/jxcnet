#!/usr/bin/env python3
"""Component-separated trainer for the transition-metal ML-B97K+J model (B3LYP5/def2-TZVP, tmQM wave 1).

The organic recipe (scripts/train_qm9_cs.py) on the transition-metal teacher:

  B97 : the full B3LYP5 semilocal integrand on the learned quadrature vs the teacher's v_semilocal and fixed-P
        semilocal force (target key b97_full);
  K   : the THC deformation exchange (kernel 0.2 K_full, T = I dualizer) vs the exact
        dE/dP of -(0.2/4) dP:K[dP] and its fixed-(P, P0) force (scripts/generate_tm_reference_bank.py);

each with the accepted per-component teacher loss (force/50)^2 + .1 (OO/.6)^2 + (OV/.6)^2 + (lowVV26/.6)^2 in the
reconstructed canonical teacher orbitals, one backward per component, so errors cannot cancel between components.
  J   : the learned J grid against the exact deformation J (component j, J heads only).  Opt-in J frontier term
        (--j-frontier N ...): the diagonal J operator errors in the N highest occupied / N lowest virtual canonical
        teacher orbitals and in the metal-d orbitals near the gap (first-derivative operator elements at the teacher
        density; the block loss averages over all OO / OV / low-VV elements and does not weight them).
  KT  : (opt-in, component kt) the THC exchange's TDA action on the teacher's lowest singlet and triplet transition
        amplitudes X against the exact -0.2 C_o^T K[C_o X C_v^T] C_v (--kt-bank; its generator is not part of
        the repository): the transition-density exchange channel that the ground-state K target does not constrain
        (Ni(CO)4 / Cr(CO)6 T1).  Loss per root (Rayleigh error X.dR / --kt-rayleigh-mev)^2 + (|dR| / --kt-action-mha)^2,
        times --kt-weight; K heads only (the trunk is trained by B97 and K).

Data: teacher records (scripts/generate_tm_teacher_labels.py) + the reference bank; the split
(scripts/build_tm_split_labelled.py) trains on everything labelled at the 2026-10-14 freeze except 50 validation
complexes, and tests on the rest of wave 1 (plus the transfer-test complexes).  Test complexes are never loaded.
Validation reports every component per metal and per size bin (atoms <= 40, 41-70, > 70).
"""
from __future__ import annotations

import os

if os.environ.setdefault("MLES_FUNCTIONAL", "b3lyp5") != "b3lyp5":
    raise SystemExit("train_tm_cs.py trains the B3LYP5 teacher: unset MLES_FUNCTIONAL or set it to b3lyp5")
os.environ.setdefault("FOCK_INFERENCE_DISABLE_GPU4PYSCF", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# the J energy and its first derivatives by the linear-scaling cell Hartree (FP64 mesh), dense HVP
# (scripts/train_qm9_j_grid.py; 3090 benchmark 43.0 -> 40.1 s/step, j_loss within run-to-run noise); 0 = dense rows
os.environ.setdefault("MLES_CELL_LINEAR_GRADIENT", "1")

import argparse  # noqa: E402
from collections import OrderedDict  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

BOHR_ANG = 0.529177210903
BASIS = "def2-tzvp"
TM_SPECIES = (1, 6, 7, 8, 9, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30)
METALS = ("Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn")
DEFAULT_ELEMENT_SHELLS = dict(Si=16, P=16, S=16, Cl=16, **{m: 24 for m in METALS})
QM9_MANIFEST = Path("data/manifests/qm9_wb97xd_def2svpd_3000_20260925.json")   # backbone options / architecture only
SPLIT = Path("data/manifests/tm_wave1_split_labelled_20261014.json")   # labelled at the freeze -> train / 50 val
LABELS = Path(os.environ.get("TM_LABELS", os.path.expandvars("$MLES_WORK/tm_labels/b3lyp5_def2tzvp")))
METRICS = ("oo_mha", "ov_mha", "vv_mha", "force_mev_per_ang")
SIZE_BINS = ("<=40", "41-70", ">70")


def size_bin(natoms):
    return SIZE_BINS[0] if natoms <= 40 else SIZE_BINS[1] if natoms <= 70 else SIZE_BINS[2]


def build_mol(numbers, positions_ang, charge):
    from pyscf import gto
    return gto.M(atom=[(int(z), tuple(x)) for z, x in zip(numbers, positions_ang)], basis=BASIS, ecp=BASIS,
                  charge=int(charge), spin=0, unit="Angstrom", cart=False, verbose=0)


def _record_bytes(entry):
    """Host bytes of the arrays of a loaded record (nested dicts / tuples)."""
    total, stack = 0, [entry]
    while stack:
        item = stack.pop()
        if isinstance(item, np.ndarray):
            total += item.nbytes
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)) and item and not isinstance(item[0], (int, float)):
            stack.extend(item)
    return total


class TMRecords:
    """Teacher + reference-bank records keyed by CSD code, with the fixed split."""

    def __init__(self, teacher_dirs, bank_dir, free_atoms, *, split=SPLIT, max_atoms=0, max_nao=0,
                 exclude_unstable=False, cache=256, extra_split=None, extra_bank=None, kt_banks=()):
        from model.nao.aims_hartree import FreeAtomReferenceBank
        self.split = json.loads(Path(split).read_text())["complexes"]
        # augmentation records (--extra-split): their own pool "train_extra", never part of the frozen split's
        # validation or test; a code already in the split is refused (no leakage into or out of the test set)
        self.extra_bank = Path(extra_bank) if extra_bank else None
        if extra_split:
            extra = json.loads(Path(extra_split).read_text())["complexes"]
            if isinstance(extra, list):
                extra = {row["code"]: row for row in extra}
            overlap = sorted(set(extra) & set(self.split))
            if overlap:
                raise ValueError(f"--extra-split codes already in the split: {overlap[:5]}")
            for cid, row in extra.items():
                self.split[cid] = dict(row, split="train_extra")
        self.teacher, self.teacher_dirs = {}, [Path(d) for d in teacher_dirs]
        for d in teacher_dirs:
            for f in Path(d).glob("*.npz"):
                self.teacher.setdefault(f.stem, f)
        self.bank_dir = Path(bank_dir)
        self.kt_banks = [Path(d) for d in kt_banks or ()]
        self.free_atoms = FreeAtomReferenceBank.load(str(free_atoms))
        self.free_atoms_sha = hashlib.sha256(Path(free_atoms).read_bytes()).hexdigest()
        self.max_atoms, self.max_nao, self.exclude_unstable = int(max_atoms), int(max_nao), bool(exclude_unstable)
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.capacity = int(cache)
        # host-memory bound of the record cache (records of 90-atom complexes are ~100 MB; 256 of them exhausted a
        # 28 GB scope once the pool held the large complexes): least recently used records are dropped above it
        self.cache_bytes_limit = float(os.environ.get("TM_RECORD_CACHE_GB", "8")) * 2**30
        self._cache_bytes = {}
        self._meta = {}

    def bank_path(self, cid):
        """Reference-bank record (the extra bank directory first for augmentation records)."""
        if self.extra_bank is not None and self.split.get(cid, {}).get("split") == "train_extra":
            return self.extra_bank / f"{cid}.npz"
        return self.bank_dir / f"{cid}.npz"

    def bank_meta(self, cid):
        if cid not in self._meta:
            with np.load(self.bank_path(cid)) as z:
                self._meta[cid] = json.loads(str(z["meta"]))
        return self._meta[cid]

    def _teacher_path(self, cid):
        """Teacher record path; looked up again for codes labelled after the start (the pool keeps running)."""
        if cid not in self.teacher:
            for d in self.teacher_dirs:
                if (Path(d) / f"{cid}.npz").exists():
                    self.teacher[cid] = Path(d) / f"{cid}.npz"
                    break
        return self.teacher.get(cid)

    def load_kt(self, cid, bank, overlap):
        """Transition-exchange targets of ``cid`` (first --kt-bank holding it) in the bank's canonical orbitals.
        Entries generated from the teacher record alone (orbitals "rebuilt", stored with them) are rotated into the
        bank's orbitals: T = C_o X C_v^T is basis-free, so X' = U_o^T X U_v and KX' = U_o^T KX U_v with
        U_o = C_o,kt^T S C_o,bank, U_v = C_v,kt^T S C_v,bank (same occupied space; checked)."""
        for d in self.kt_banks:
            path = d / f"{cid}.npz"
            if not path.exists():
                continue
            with np.load(path) as z:
                meta = json.loads(str(z["meta"]))
                x, kx = np.asarray(z["x"], dtype=np.float64), np.asarray(z["kx"], dtype=np.float64)
                own = np.asarray(z["mo_coeff"], dtype=np.float64) if "mo_coeff" in z.files else None
            c = np.asarray(bank["mo_coeff"], dtype=np.float64)
            nocc = int((np.asarray(bank["mo_occ"]) > 0).sum())
            nvir = c.shape[1] - nocc
            if meta.get("orbitals", "bank") != "bank":
                if own is None or own.shape != c.shape:
                    raise ValueError(f"{cid}: transition bank {path} has no usable orbitals")
                u = own.T @ overlap @ c
                u_o, u_v = u[:nocc, :nocc], u[nocc:, nocc:]
                leak = max(float(np.abs(u_o.T @ u_o - np.eye(nocc)).max()), float(np.abs(u[:nocc, nocc:]).max()))
                if leak > 1e-6:
                    raise ValueError(f"{cid}: transition bank orbitals span another occupied space ({leak:.1e})")
                x = np.einsum("ia,mij,jb->mab", u_o, x, u_v)
                kx = np.einsum("ia,mij,jb->mab", u_o, kx, u_v)
            if x.shape[1:] != (nocc, nvir) or kx.shape != x.shape:
                raise ValueError(f"{cid}: transition bank {path} does not match the reference bank's orbitals")
            return dict(x=x.astype(np.float32), target=(-0.2 * kx).astype(np.float32), spins=list(meta["spins"]),
                        roots_ev=list(meta["roots_ev"]))
        return None

    def available(self, split):
        if split == "test":
            raise ValueError("the test split is qualification only")
        out = []
        for cid, row in self.split.items():
            if row["split"] != split or not self.bank_path(cid).exists() or self._teacher_path(cid) is None:
                continue
            if self.max_atoms and row["natoms"] > self.max_atoms:
                continue
            meta = self.bank_meta(cid)
            if self.max_nao and meta["nao"] > self.max_nao:
                continue
            if self.exclude_unstable and meta.get("triplet_unstable") is not False:
                continue
            out.append(cid)
        return sorted(out)

    def load(self, cid):
        if self.split[cid]["split"] == "test":
            raise ValueError("the test split is qualification only")
        entry = self.cache.get(cid)
        if entry is not None:
            self.cache.move_to_end(cid)
            return entry
        teacher = np.load(self._teacher_path(cid))
        meta = json.loads(str(teacher["meta"]))
        bank = np.load(self.bank_path(cid))
        bmeta = json.loads(str(bank["meta"]))
        if bmeta.get("free_atoms_sha256") not in (None, self.free_atoms_sha):
            raise ValueError(f"{cid}: reference bank built with another free-atom P0")
        numbers, positions = np.asarray(teacher["numbers"]), np.asarray(teacher["positions_ang"])
        if not np.array_equal(numbers, bank["numbers"]) or not np.allclose(positions, bank["positions_ang"]):
            raise ValueError(f"{cid}: teacher and bank geometries differ")
        mol = build_mol(numbers, positions, meta["charge"])
        c = np.asarray(teacher["mo_coeff_occ"], dtype=np.float64)
        p = 2.0 * c @ c.T
        overlap = mol.intor_symmetric("int1e_ovlp")
        p0 = self.free_atoms.promolecular_density_matrix(
            torch.as_tensor(mol.atom_charges()), torch.from_numpy(mol.aoslice_by_atom()),
            torch.zeros(mol.nao, mol.nao, dtype=torch.float64), overlap=torch.from_numpy(overlap)).numpy()
        owner = np.concatenate([[a] * (e - s) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())])
        entry = dict(
            code=cid, metal=meta["metal"], charge=int(meta["charge"]), natoms=int(mol.natm), nao=int(mol.nao),
            triplet_unstable=bmeta.get("triplet_unstable"),
            teacher=dict(numbers=numbers, positions_ang=positions, p_alpha=0.5 * p, p_beta=0.5 * p, overlap=overlap,
                         mo_coeff=np.asarray(bank["mo_coeff"]), mo_occ=np.asarray(bank["mo_occ"])),
            p0=p0, ip=mol.intor("int1e_ipovlp", comp=3), owner=owner,
            target=dict(
                b97_full=(np.asarray(teacher["v_semilocal_ao"], dtype=np.float64),
                          -np.asarray(teacher["grad_semilocal_fixed_p_ha_per_bohr"])),
                k=(np.asarray(bank["v_delta_k_alpha_ao"], dtype=np.float64),
                   np.asarray(bank["force_delta_k_fixed_p_ha_per_bohr"])),
                j=(np.asarray(bank["v_delta_j_ao"], dtype=np.float64),
                   np.asarray(bank["force_delta_j_fixed_p_ha_per_bohr"]))),
            energies=dict(semilocal=float(meta["energy_semilocal_ha"]), delta_k=float(bmeta["energy_delta_k_ha"]),
                          delta_j=float(bmeta["energy_delta_j_ha"])),
            row=dict(numbers=numbers.tolist(), positions_ang=positions.tolist(), charge=int(meta["charge"])),
            kt=self.load_kt(cid, bank, overlap),
            # rotation-invariant frontier data of the canonical teacher orbitals (J frontier term)
            frontier_info=dict(mo_energy=np.asarray(bank["mo_energy"], dtype=np.float64),
                               nocc=int((np.asarray(bank["mo_occ"]) > 0).sum()),
                               metal_d=metal_d_population(mol, bank["mo_coeff"], overlap)))
        self.cache[cid] = entry
        self._cache_bytes[cid] = _record_bytes(entry)
        while len(self.cache) > 1 and (len(self.cache) > self.capacity
                                       or sum(self._cache_bytes.values()) > self.cache_bytes_limit):
            old, _ = self.cache.popitem(last=False)
            self._cache_bytes.pop(old, None)
        return entry


def rotate_record(record, rotation, *, check=False):
    """The same complex rigidly rotated (x -> Q x), every AO quantity transformed (train_qm9_cs.rotate_record).
    The overlap and the dipole-derivative integrals are rotated, not recomputed: S' = U^T S U and
    ip'_c = sum_d Q_cd U^T ip_d U (ip transforms as a Cartesian vector).  ``check`` compares both with fresh integrals
    (the old path: ~1 s per complex of CPU integrals at TZVP sizes)."""
    t = record["teacher"]
    q = np.asarray(rotation, dtype=np.float64)
    positions = np.asarray(t["positions_ang"]) @ q.T
    mol = build_mol(t["numbers"], positions, record["charge"])
    u = mol.ao_rotation_matrix(q)
    from scipy.sparse import csr_matrix
    ut = csr_matrix(u.T)                       # block diagonal (one Wigner block per shell): sparse products
    mat = lambda a: np.asarray(ut @ np.asarray(ut @ np.asarray(a).T).T)  # noqa: E731    U^T A U
    overlap = mat(t["overlap"])
    ip = np.einsum("cd,dij->cij", q, np.stack([mat(c) for c in np.asarray(record["ip"])]))
    if check:
        if not np.allclose(overlap, mol.intor("int1e_ovlp"), atol=1e-10):
            raise ValueError("AO rotation convention check failed (overlap)")
        if not np.allclose(ip, mol.intor("int1e_ipovlp", comp=3), atol=1e-10):
            raise ValueError("AO rotation convention check failed (ipovlp)")
    teacher = dict(t, positions_ang=positions, overlap=overlap, p_alpha=mat(t["p_alpha"]),
                   p_beta=mat(t["p_beta"]), mo_coeff=np.asarray(ut @ np.asarray(t["mo_coeff"])))
    return dict(record, teacher=teacher, p0=mat(record["p0"]), ip=ip, ao_rotation=np.asarray(u),
                target={k: (mat(v), np.asarray(f) @ q.T) for k, (v, f) in record["target"].items()},
                row=dict(record["row"], positions_ang=positions.tolist()))


def build_model(args, device):
    from scripts.qm9_cs_boundary import ColdComponentBoundary
    shells = dict(DEFAULT_ELEMENT_SHELLS)
    if args.element_shells:
        shells.update({k: int(v) for k, v in json.loads(args.element_shells).items()})
    model = ColdComponentBoundary(
        QM9_MANIFEST, device=device, b97_angular=args.b97_angular, seed=args.seed, k_shells=args.k_shells,
        k_angular=args.k_angular, k_gram_iterations=args.k_gram_iterations, b97_mode="full",
        cell_saturation=args.cell_saturation, heavy_shells=args.heavy_shells, hydrogen_shells=args.hydrogen_shells,
        b97_shell_plan="none", species=TM_SPECIES, basis=BASIS, element_shells=shells)
    if args.k_identity:
        # T = I (the accepted organic scheme; required by the linear runtime K): zero couplings and environment output,
        # frozen.
        with torch.no_grad():
            model.core.radial_couplings.zero_()
            model.core.environment_network[-1].weight.zero_()
            model.core.environment_network[-1].bias.zero_()
        for p in model.core.parameters():
            p.requires_grad_(False)
    return model


class Pool:
    """Pooled signed-element RMS per (group, metric)."""

    def __init__(self):
        self.sq, self.n = {}, {}

    def add(self, prefix, errors):
        for key in METRICS + (("energy_mha",) if "energy_mha" in errors else ()):
            value = errors[key].detach().double().reshape(-1)
            name = f"{prefix}_{key}"
            self.sq[name] = self.sq.get(name, 0.) + float(value.square().sum())
            self.n[name] = self.n.get(name, 0) + value.numel()

    def merge(self, other):
        for k in other.sq:
            self.sq[k] = self.sq.get(k, 0.) + other.sq[k]
            self.n[k] = self.n.get(k, 0) + other.n[k]

    def result(self):
        return {k: math.sqrt(self.sq[k] / self.n[k]) for k in self.sq}


ENERGY_KEY = dict(b97="semilocal", k="delta_k", j="delta_j")
_CELL = {}


def j_cell():
    """The parameter-free Gaussian-cell Coulomb of the learned J grid (scripts/train_qm9_j_grid.py settings)."""
    if "cell" not in _CELL:
        from scripts.qm9_gaussian_cell_j import GaussianCellJ
        _CELL["cell"] = GaussianCellJ(0.0, 1.0, points="b97", chunk=2048, linear_min_points=10 ** 9)
    return _CELL["cell"]


def attach_j_grid_master(model, shell_plan=None, heads=None):
    """The learned J grid's controller (CDF heads on the shared trunk) for joint training: a copy of the current B97
    heads (ColdComponentBoundary.new_j_grid_master), or ``heads`` (a saved {name: tensor} of a previous run)."""
    j_master = model.new_j_grid_master("b97", shell_plan)
    if heads is not None:
        result = j_master.load_state_dict(heads, strict=False)
        names = {n for n, _ in j_master.named_parameters() if not n.startswith("backbone.")}
        if names & set(result.missing_keys):
            raise ValueError(f"J grid heads missing {sorted(names & set(result.missing_keys))[:4]}")
    for name, parameter in j_master.named_parameters():
        if not name.startswith("backbone."):          # the shared trunk keeps its own flags
            parameter.requires_grad_(True)
    model.j_grid_master = j_master
    return j_master


def j_grid_heads(model):
    return {n: v.detach().cpu() for n, v in model.j_grid_master.named_parameters() if not n.startswith("backbone.")}


def component_errors(model, record, components, *, training, device, bounded=False, b97_dense_max_atoms=0,
                     b97_local=None, frontier=None, levels=None):
    """train_qm9_cs.component_errors for B97 and K, plus each component's energy error (mHa; not a loss term).
    ``bounded``: the memory-bounded energies of scripts/tm_bounded.py (same values and derivatives).
    ``b97_local``: dict of tm_bounded.local_b97 options (tile-local screened AOs) for the B97 component.
    ``frontier``: (window, d_threshold, d_window_ev) adds the J operator's frontier-orbital errors (frontier_errors).
    ``levels``: options of the level-oriented J terms (j_level_errors; the kernel apply only when trained or for
    validation metrics)."""
    from scripts.qm9_cs_contract import teacher_errors
    t = record["teacher"]

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)

    only_kt = tuple(components) == ("kt",)
    r = tensor(t["positions_ang"] / BOHR_ANG).requires_grad_(not only_kt)
    p = tensor(t["p_alpha"] + t["p_beta"]).requires_grad_(not only_kt)
    p0 = tensor(record["p0"])
    # B97 of complexes up to b97_dense_max_atoms runs dense (about 3x faster, same values and gradients) while it fits
    b97_bounded = bounded and len(record["row"]["numbers"]) > int(b97_dense_max_atoms)
    if b97_local is not None:
        b97_bounded = False
    if only_kt:
        # the transition term trains the K heads only: the trunk features enter as constants
        from scripts.tm_bounded import bounded_features
        with torch.no_grad():
            features = bounded_features(model, record["row"], r)
    elif bounded and (b97_bounded or "k" in components or "kt" in components or b97_local is not None):
        from scripts.tm_bounded import bounded_features
        features = bounded_features(model, record["row"], r)
    else:
        features = model.features(record["row"], r)
    out = {}
    for name in components:
        if name == "kt":
            if record.get("kt") is not None:
                with torch.set_grad_enabled(training):
                    out[name] = kt_errors(model, record, r.detach(), features, device)
            continue
        if name == "b97" and b97_local is not None:
            from scripts.tm_bounded import local_b97
            energy, operator = local_b97(model, record["row"], r, p, features, create_graph=training, **b97_local)
        elif name == "b97" and b97_bounded:
            from scripts.tm_bounded import bounded_b97
            energy, operator = bounded_b97(model, record["row"], r, p, features, create_graph=training)
        elif name == "b97":
            energy, operator = model.b97(record["row"], r, p, p0, features, create_graph=training)
        elif name == "j":
            energy, prepared, live_s = j_grid_energy(model, record, r, p, p0, features, device, training=training,
                                                     b97_local=b97_local, return_prepared=True)
            operator, = torch.autograd.grad(energy, p, create_graph=training, retain_graph=True)
            operator = 0.5 * (operator + operator.mT)
        elif bounded:
            from scripts.tm_bounded import bounded_k
            energy, operator = bounded_k(model, record["row"], r, p, p0, tensor(t["overlap"]), tensor(record["ip"]),
                                         record["owner"], features)
        else:
            energy, operator = model.k(record["row"], r, p, p0, tensor(t["overlap"]), tensor(record["ip"]),
                                       record["owner"], features)
        gradient, = torch.autograd.grad(energy, r, create_graph=training, retain_graph=True)
        target_operator, target_force = record["target"]["b97_full" if name == "b97" else name]
        operator_error = operator.double() - tensor(target_operator)
        out[name] = teacher_errors(operator_error, -gradient - tensor(target_force), t, record["ip"], record["owner"])
        out[name]["energy_mha"] = 1000.0 * (energy.detach().double() - record["energies"][ENERGY_KEY[name]])
        if levels is not None and getattr(levels, "keep_operator", False):     # diagnostics: the AO operator error
            out[name]["operator_error"] = operator_error.detach()
        if name == "j" and frontier is not None:
            out[name].update(frontier_errors(operator_error, record, t, frontier))
        if name == "j" and levels is not None and getattr(levels, "jt_bank", None) is not None:
            path = levels.jt_bank / f"{record['code']}.npz"
            if path.exists() and record.get("kt") is not None:
                jt = load_jt(path, record, device)
                out["jt"] = jt_operator_errors(prepared, live_s, record, jt, device, training=training,
                                               b97_local=b97_local)
        if name == "j" and levels is not None:
            kernel = None
            if (levels.level_weight > 0 or getattr(levels, "dp_weight", 0) > 0
                    or (not training and levels.metrics)):
                kernel = (FixedJKernel(prepared, live_s, b97_local, linear=getattr(levels, "linear", False))
                          if getattr(levels, "fast_kernel", True) else j_kernel(prepared, live_s, b97_local))
            out[name].update(j_level_errors(operator_error, record, t, levels, kernel, training=training))
            if getattr(levels, "keep_kernel", False):    # diagnostics: the learned J's Coulomb kernel (fixed grid)
                out[name]["kernel"] = kernel
    return out


class _KernelApply(torch.autograd.Function):
    """v = K X with the learned J's Coulomb kernel K at a fixed (detached) J grid.  K is self-adjoint on symmetric
    matrices, so the backward pass is the same map."""

    @staticmethod
    def forward(ctx, x, apply):
        ctx.apply = apply
        return apply(x.detach())

    @staticmethod
    def backward(ctx, grad):
        return ctx.apply(0.5 * (grad + grad.mT)), None


def j_kernel(prepared, live_s, b97_local=None):
    """X -> J_L[X] = d/dX of the learned J energy 1/2 X:K:X (the deformation J of the cell Coulomb is quadratic in
    P - P0, so its operator is linear: J_L(P_T + X) - J_L(P_T) = K X).  The grid, cell widths and the live overlap
    are detached: the kernel is a fixed Coulomb metric of the level terms, not trained through this path.  Returns
    the plain map (no autograd graph)."""
    from types import SimpleNamespace
    from scripts.tm_bounded import bounded_cell_energy, local_cell_energy
    fixed = SimpleNamespace(coordinates=prepared.coordinates.detach(), grid_weights=prepared.grid_weights.detach(),
                            positions=prepared.positions.detach(), grid=prepared.grid)
    overlap = live_s.detach()
    cell = j_cell()
    base = float(prepared.width_base)

    def apply(x):
        with torch.enable_grad():
            leaf = x.detach().double().requires_grad_(True)
            if b97_local is not None:
                energy = local_cell_energy(cell, base, fixed, leaf, overlap, "ao",
                                           ao_threshold=b97_local.get("ao_threshold"),
                                           ao_dtype=b97_local.get("ao_dtype"))
            else:
                energy = bounded_cell_energy(cell, base, fixed, leaf, overlap, "ao")
            out, = torch.autograd.grad(energy, leaf)
        return 0.5 * (out + out.mT)

    return apply


class FixedJKernel:
    """j_kernel without autograd: the tile-local AO values of the (fixed) J grid are evaluated once and kept, and each
    apply is one charge pass, one Gaussian-cell product and one potential-matrix pass (the hand-written transpose of
    the charge map, including the AO-charge correction).  Same values as j_kernel (local tiles, ``ao_dtype`` AOs)."""

    def __init__(self, prepared, live_s, b97_local=None, linear=False):
        from scripts.qm9_b97_tiled import TiledOptions, _table_groups, build_plan, build_shell_table
        from scripts.tm_bounded import _tile_ao_values
        b97_local = b97_local or {}
        grid, r = prepared.grid, prepared.positions.detach()
        self.coords = prepared.coordinates[0].detach().double()
        w = prepared.grid_weights[0].detach().double()
        threshold = b97_local.get("ao_threshold")
        threshold = TiledOptions().ao_threshold if threshold is None else float(threshold)
        table = build_shell_table(grid.template.basis, threshold, r.device)
        plan = build_plan(self.coords, r, table, tile_points=128, batch_elements=1 << 23,
                          max_batch_tiles=int(os.environ.get("TM_B97_BATCH_TILES", "128")))
        self.work = b97_local.get("ao_dtype") or torch.float64
        groups = _table_groups(table, self.work)
        self.nao = nao = live_s.shape[0]
        # tile sub-batches of at most ~2^24 density-block elements: the gathered [tiles, n, n] blocks stay small (index
        # tensors are rebuilt per apply, not stored)
        limit = int(os.environ.get("TM_JKERNEL_BLOCK_ELEMENTS", str(1 << 24)))
        self.batches = []
        s_grid = torch.zeros(nao, nao, dtype=torch.float64, device=r.device)
        with torch.no_grad():
            for batch in plan.batches:
                phi_all = _tile_ao_values(self.coords[batch.points].to(self.work), r.to(self.work), batch, groups)
                wts_all = (w[batch.points] * batch.weight.to(w)).to(self.work)
                B, n = batch.ao_index.shape
                step = max(1, limit // max(1, n * n))
                for k in range(0, B, step):
                    sl = slice(k, min(B, k + step))
                    idx, phi, wts = batch.ao_index[sl], phi_all[sl], wts_all[sl]
                    block = torch.einsum("btm,bt,btn->bmn", phi, wts, phi).double()
                    self._scatter(s_grid, idx, block)
                    self.batches.append((batch.points[sl], idx, phi, wts))
                del phi_all, wts_all
        self.error = s_grid - live_s.detach().double()
        self.s_diag = s_grid.diagonal().clone()
        self.sigma = w.abs().clamp_min(1e-18).pow(1.0 / 3.0) * float(prepared.width_base)
        self.cell = j_cell()
        # linear: the Gaussian-cell product by scripts/qm9_cell_j_linear.py (exact range split, tiled near field,
        # B-spline mesh far field; ~1e-7 relative of the dense kernel), one plan per J grid
        self.plan = None
        if linear:
            from scripts.qm9_cell_j_linear import LinearCellConfig, LinearCellPlan
            self.plan = LinearCellPlan(self.coords, self.sigma, self.cell.omega, LinearCellConfig())

    @staticmethod
    def _flat(idx, nao):
        return (idx[:, :, None] * nao + idx[:, None, :]).reshape(-1)

    def _scatter(self, target, idx, block):
        target.view(-1).index_add_(0, self._flat(idx, self.nao), block.reshape(-1))

    @torch.no_grad()
    def __call__(self, x):
        from scripts.qm9_gaussian_cell_j import _cell_apply
        x = x.double()
        d = x - torch.diag_embed((x * self.error).sum(-1) / self.s_diag)
        q = torch.zeros(self.coords.shape[0], dtype=torch.float64, device=x.device)
        for points, idx, phi, wts in self.batches:
            block = d.view(-1).index_select(0, self._flat(idx, self.nao)).view(idx.shape[0], idx.shape[1], -1)
            block = (0.5 * (block + block.mT)).to(self.work)
            q.index_add_(0, points.reshape(-1), (wts * ((phi @ block) * phi).sum(-1)).double().reshape(-1))
        y = (self.plan.apply(q) if self.plan is not None else _cell_apply(self.cell, q, self.coords, self.sigma))
        g = torch.zeros(self.nao, self.nao, dtype=torch.float64, device=x.device)
        for points, idx, phi, wts in self.batches:
            block = torch.einsum("btm,bt,btn->bmn", phi, wts * y[points].to(self.work), phi).double()
            self._scatter(g, idx, block)
        out = g - (g.diagonal() / self.s_diag)[:, None] * self.error
        return 0.5 * (out + out.mT)


class HartreeResponse:
    """Static closed-shell response of the teacher's orbitals to an OV operator error E_ov (MO basis), with the
    Hartree (RPA) coupling of the learned J kernel K (fixed):

        (Delta + 4K) u = E_ov,   Delta_ia = eps_a - eps_i,   dP(u) = -2 (C_o u C_v^T + h.c.),
        4K u = -C_o^T J_L[dP(u)] C_v

    (``coupled`` False: the uncoupled u = E_ov / Delta).  The operator is symmetric positive definite: preconditioned
    CG (preconditioner Delta) to a relative residual ``tol``.  The induced level shift of orbital p is
    <p|J_L[dP(u)]|p>; it is linear in E_ov, and its gradient is the same solve on -4 C_o^T J_L[rho] C_v
    (rho = sum_p g_p |p><p|)."""

    def __init__(self, gap, c_occ, c_vir, apply, coupled=True, iterations=20, tol=1e-2):
        self.gap, self.c_occ, self.c_vir, self.apply = gap, c_occ, c_vir, apply
        self.coupled, self.iterations, self.tol = bool(coupled), int(iterations), float(tol)
        self.last_iterations = 0

    def dp(self, u):
        x = self.c_occ @ u @ self.c_vir.mT
        return -2.0 * (x + x.mT)

    def matvec(self, u):
        return self.gap * u - self.c_occ.mT @ self.apply(self.dp(u)) @ self.c_vir

    @torch.no_grad()
    def solve(self, b):
        u = b / self.gap
        if not self.coupled:
            return u
        r = b - self.matvec(u)
        z = r / self.gap
        p = z.clone()
        rz = (r * z).sum()
        norm_b = b.norm()
        for k in range(self.iterations):
            if r.norm() <= self.tol * norm_b:
                break
            ap = self.matvec(p)
            alpha = rz / (p * ap).sum()
            u = u + alpha * p
            r = r - alpha * ap
            z = r / self.gap
            rz_new = (r * z).sum()
            p = z + (rz_new / rz) * p
            rz = rz_new
        self.last_iterations = k
        return u


class _InducedShift(torch.autograd.Function):
    """induced_p = <p| J_L[dP(u)] |p>, u = response(E_ov), for the window orbitals C_w (linear in E_ov)."""

    @staticmethod
    def forward(ctx, e_ov, response, c_win):
        u = response.solve(e_ov.detach())
        v = response.apply(response.dp(u))
        ctx.response, ctx.c_win = response, c_win
        ctx.u = u
        return ((c_win.mT @ v) * c_win.mT).sum(-1)

    @staticmethod
    def backward(ctx, grad):
        r, cw = ctx.response, ctx.c_win
        rho = (cw * grad[None, :]) @ cw.mT
        g = -4.0 * r.c_occ.mT @ r.apply(rho) @ r.c_vir
        return r.solve(g), None, None


class _DensityNorm(torch.autograd.Function):
    """dP . J_L[dP] for dP = dP(u), u = response(E_ov) (Ha): one solve forward; the gradient is one more solve,
    d/dE_ov = A^-1 (-8 C_o^T J_L[dP] C_v) (A = Delta + 4K symmetric, dP linear in u, J_L symmetric)."""

    @staticmethod
    def forward(ctx, e_ov, response):
        u = response.solve(e_ov.detach())
        dp = response.dp(u)
        v = response.apply(dp)
        ctx.response, ctx.v = response, v
        return (dp * v).sum()

    @staticmethod
    def backward(ctx, grad):
        r = ctx.response
        g = -8.0 * r.c_occ.mT @ ctx.v @ r.c_vir
        return grad * r.solve(g), None


def chemical_core(numbers):
    """Core orbitals of a molecule (PySCF chemical-core convention: noble-gas core, the 3d / 4d shell inside it from
    Ga / In on)."""
    def core(z):
        for limit, n in ((2, 0), (10, 1), (18, 5), (30, 9), (36, 14), (48, 18), (54, 23)):
            if z <= limit:
                return n
        return 34
    return int(sum(core(int(z)) for z in np.asarray(numbers).ravel()))


def level_window(record, window_ev):
    """Canonical teacher orbitals within ``window_ev`` below the HOMO and above the LUMO (indices; occupied mask)."""
    info = record["frontier_info"]
    eps, nocc = info["mo_energy"], info["nocc"]
    w = window_ev / 27.211386245988
    index = np.nonzero((eps >= eps[nocc - 1] - w) & (eps <= eps[nocc] + w))[0]
    return index, index < nocc


def j_level_errors(operator_error, record, t, levels, kernel=None, training=False):
    """Level-oriented J errors at the teacher density, all in the canonical teacher orbitals (eps = teacher orbital
    energies, E = C^T (J_L - J_T) C):

      window diagonal  E_pp for every orbital within --j-window-ev of the gap (fixed-density level errors);
      response         the uncoupled first-order orbital rotation the operator error drives,
                       U_ia = E_ia / (eps_a - eps_i), summed as sum_ia U_ia^2 (the size of the density change an SCF
                       makes from the static error: the OV error weighted by its 1 / gap^2 polarizability);
      level            (with ``kernel``, the learned J's Coulomb kernel) E_pp + <p| J_L[dP] |p>: the first-order SCF
                       level error, the static error plus the Coulomb potential of the density dP it induces
                       (HartreeResponse: Hartree-coupled by default, --j-level-response uncoupled for the bare one).
    Ground-state teacher quantities only (bank MOs and orbital energies)."""
    info = record["frontier_info"]
    nocc = info["nocc"]
    device = operator_error.device
    c = torch.as_tensor(np.asarray(t["mo_coeff"]), device=device, dtype=torch.float64)
    eps = torch.as_tensor(info["mo_energy"], device=device, dtype=torch.float64)
    mo = c.mT @ operator_error.double() @ c
    index, occupied = level_window(record, levels.window_ev)
    index_t = torch.as_tensor(index, device=device)
    diag = 1000.0 * mo.diagonal()[index_t]
    gap = eps[nocc:][None, :] - eps[:nocc][:, None]
    e_ov = mo[:nocc, nocc:]
    out = dict(win_diag_mha=diag, win_occ=torch.as_tensor(occupied, device=device),
               homo_mha=1000.0 * mo[nocc - 1, nocc - 1], lumo_mha=1000.0 * mo[nocc, nocc],
               resp_sq=(e_ov / gap).square().sum())
    valence_set = getattr(levels, "level_set", "window") == "valence"
    if getattr(levels, "static_weight", 0) > 0 or not training or valence_set:
        # all valence levels: occupied above the chemical core and virtuals up to --j-static-virtual-ev above the
        # LUMO; the static diagonal there (fixed-density level errors, no induced part)
        ncore = chemical_core(t["numbers"])
        top = eps[nocc] + getattr(levels, "static_virtual_ev", 10.0) / 27.211386245988
        valence = torch.cat([torch.arange(ncore, nocc, device=device),
                             torch.nonzero((eps >= eps[nocc]) & (eps <= top)).flatten()])
        out["valence_diag_mha"] = 1000.0 * mo.diagonal()[valence]
        out["valence_occ"] = valence < nocc
    if kernel is not None and (getattr(levels, "dp_weight", 0) > 0 or not training):
        # Coulomb norm of the coupled induced density (dP . J_L[dP], mHa): the density the static OV error moves
        response_dp = HartreeResponse(gap, c[:, :nocc], c[:, nocc:], kernel, coupled=levels.response == "coupled",
                                      iterations=levels.iterations, tol=levels.tol)
        out["dp_norm_mha"] = 1000.0 * _DensityNorm.apply(e_ov, response_dp)
    if kernel is not None and (levels.level_weight > 0 or not training):
        if valence_set:          # --j-level-set valence: the first-order level errors of all valence levels
            lindex, ldiag, locc = valence, out["valence_diag_mha"], out["valence_occ"]
            h = int(nocc - 1 - ncore)
        else:                    # the +-window around the gap (scheme D)
            lindex, ldiag, locc = index_t, diag, torch.as_tensor(occupied, device=device)
            h = int(np.nonzero(index == nocc - 1)[0][0])
        cw = c[:, lindex]
        response = HartreeResponse(gap, c[:, :nocc], c[:, nocc:], kernel, coupled=levels.response == "coupled",
                                   iterations=levels.iterations, tol=levels.tol)
        induced = 1000.0 * _InducedShift.apply(e_ov, response, cw)
        out.update(level_mha=ldiag + induced, induced_mha=induced, level_occ=locc,
                   level_homo_mha=ldiag[h] + induced[h], level_lumo_mha=ldiag[h + 1] + induced[h + 1],
                   induced_homo_mha=induced[h], induced_lumo_mha=induced[h + 1],
                   cg_iterations=response.last_iterations)
        if getattr(levels, "keep_dp", False):           # diagnostics: the induced density matrix (AO)
            out["induced_dp"] = response.dp(response.solve(e_ov.detach()))
    return out


def j_level_loss(errors, levels):
    """Level-oriented J terms (added to the J teacher loss): (--j-force-weight - 1) mean (force / 50)^2 raises the J
    force's weight; (--j-oo-weight - 0.1) mean (OO / .6)^2 raises the OO
    block's weight; --j-window-weight mean (E_pp / --j-window-mha)^2 over the window orbitals; --j-response-weight
    sum_ia U_ia^2 / --j-response-scale^2; --j-level-weight mean ((E_pp + induced) / --j-level-mha)^2."""
    term = 0.
    if getattr(levels, "force_weight", 1.0) != 1.0:
        term = term + (levels.force_weight - 1.0) * (errors["force_mev_per_ang"] / 50.0).square().mean()
    if levels.oo_weight != 0.1:
        term = term + (levels.oo_weight - 0.1) * (errors["oo_mha"] / 0.6).square().mean()
    if levels.window_weight:
        term = term + levels.window_weight * (errors["win_diag_mha"] / levels.window_mha).square().mean()
    if levels.response_weight:
        term = term + levels.response_weight * errors["resp_sq"] / levels.response_scale ** 2
    parts = {}
    if levels.level_weight:
        parts["level"] = levels.level_weight * (errors["level_mha"] / levels.level_mha).square().mean()
        term = term + parts["level"]
    if getattr(levels, "dp_weight", 0):
        # coupled induced-density error: --j-dp-weight dP . J_L[dP] / s^2 (s^2 = --j-dp-scale-mha, mHa)
        parts["dp"] = levels.dp_weight * errors["dp_norm_mha"] / levels.dp_scale_mha
        term = term + parts["dp"]
    if getattr(levels, "static_weight", 0):
        parts["static"] = (levels.static_weight
                           * (errors["valence_diag_mha"] / levels.static_mha).square().mean())
        term = term + parts["static"]
    levels.last_terms = {k: float(v.detach()) for k, v in parts.items()}
    if "dp_norm_mha" in errors:
        levels.last_terms["dp_norm_mha"] = float(errors["dp_norm_mha"].detach())
    return term


def j_grid_energy(model, record, r, p, p0, features, device, *, training, b97_local=None, return_prepared=False):
    """The learned J grid (CDF heads on the shared trunk) with the parameter-free Gaussian-cell Coulomb and AO-charge
    correction: the deformation J energy of P - P0 (scripts/train_qm9_j_grid.py recipe, bounded); ``training`` keeps
    the second geometry derivatives (J force loss)."""
    from model.integrals.one_electron import overlap_of_positions
    from scripts.tm_bounded import bounded_cell_energy, bounded_j_grid
    t = record["teacher"]

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)

    owner = torch.as_tensor(record["owner"], dtype=torch.long, device=device)
    live_s = overlap_of_positions(r[None], tensor(t["overlap"])[None], tensor(record["ip"])[None], owner,
                                  len(record["row"]["numbers"]))[0]
    cell = j_cell()
    prepared = bounded_j_grid(model, model.j_grid_master, record["row"], r, features)
    base = float(model.config["width_scale"]) * cell.width_scale
    prepared.width_base = base
    if b97_local is not None:            # tile-local screened AOs for the J charges, as for B97
        from scripts.tm_bounded import local_cell_energy
        energy = local_cell_energy(cell, base, prepared, p - p0, live_s, "ao", twice=training,
                                   ao_threshold=b97_local.get("ao_threshold"), ao_dtype=b97_local.get("ao_dtype"))
    else:
        energy = bounded_cell_energy(cell, base, prepared, p - p0, live_s, "ao", twice=training)
    return (energy, prepared, live_s) if return_prepared else energy


def metal_d_population(mol, mo_coeff, overlap):
    """Mulliken population of every canonical orbital on the d AOs of the metal atoms (Sc-Zn), [nmo]."""
    labels = mol.ao_labels(fmt=False)
    metal = {a for a in range(mol.natm) if 21 <= int(mol.atom_charge(a)) <= 30}
    d = np.array([lab[0] in metal and lab[2].endswith("d") for lab in labels])
    c = np.asarray(mo_coeff, dtype=np.float64)
    return (c[d] * (np.asarray(overlap) @ c)[d]).sum(0)


def load_jt(path, record, device):
    """J transition labels of ``record`` (--jt-bank): the unrelaxed difference densities
    dP = C_v X^T X C_v^T - C_o X X^T C_o^T of its triplet roots (X from the transition bank, unit norm; in the bank's
    canonical orbitals, rotated with the record) and the exact J[dP] (AO; rotated like every AO operator)."""
    with np.load(path) as z:
        roots = [int(k) for k in z["root"]]
        j_ao = np.asarray(z["j_ao"], dtype=np.float64)
    if record.get("kt") is None:
        raise ValueError(f"{record['code']}: J transition labels need the transition bank's amplitudes (--kt-bank)")
    t = record["teacher"]
    c = torch.as_tensor(np.asarray(t["mo_coeff"]), device=device, dtype=torch.float64)
    nocc = record["frontier_info"]["nocc"]
    dps = []
    for k in roots:
        x = torch.as_tensor(np.asarray(record["kt"]["x"][k]), device=device, dtype=torch.float64)
        x = x / x.norm()
        dps.append(c[:, nocc:] @ (x.mT @ x) @ c[:, nocc:].mT - c[:, :nocc] @ (x @ x.mT) @ c[:, :nocc].mT)
    u = record.get("ao_rotation")
    if u is not None:                     # rotated record: J[dP] transforms as U^T J U
        j_ao = np.stack([u.T @ j @ u for j in j_ao])
    return roots, torch.stack(dps), torch.as_tensor(j_ao, device=device)


def jt_errors(model, record, r, features, device, jt, *, training, b97_local=None):
    """jt_operator_errors on a J grid built here (the trainer computes it from the J component's own grid)."""
    from model.integrals.one_electron import overlap_of_positions
    from scripts.tm_bounded import bounded_j_grid
    t = record["teacher"]
    tensor = lambda x: torch.as_tensor(np.asarray(x), device=device, dtype=torch.float64)  # noqa: E731
    owner = torch.as_tensor(record["owner"], dtype=torch.long, device=device)
    live_s = overlap_of_positions(r[None], tensor(t["overlap"])[None], tensor(record["ip"])[None], owner,
                                  len(record["row"]["numbers"]))[0].detach()
    with torch.set_grad_enabled(training):
        prepared = bounded_j_grid(model, model.j_grid_master, record["row"], r.detach(), features)
    prepared.width_base = float(model.config["width_scale"]) * j_cell().width_scale
    return jt_operator_errors(prepared, live_s, record, jt, device, training=training, b97_local=b97_local)


def jt_operator_errors(prepared, live_s, record, jt, device, *, training, b97_local=None):
    """The learned J's operator of each triplet difference density, K_L dP = d/d(dP) of the cell energy of dP on the
    J grid ``prepared`` (the J component's own, carrying the heads' graph), against the exact J[dP]: OO / OV / low-VV
    blocks in the canonical teacher orbitals (mHa, the ground-state J loss metric) and the Coulomb self-energy error
    1/2 dP.(K_L dP - J[dP]) (meV).  The geometry and the live overlap are constants here."""
    from scripts.tm_bounded import bounded_cell_energy, local_cell_energy
    roots, dps, targets = jt
    t = record["teacher"]
    cell = j_cell()
    base = float(prepared.width_base)
    live_s = live_s.detach()
    c = torch.as_tensor(np.asarray(t["mo_coeff"]), device=device, dtype=torch.float64)
    nocc = record["frontier_info"]["nocc"]
    blocks = dict(oo_mha=[], ov_mha=[], vv_mha=[], self_energy_mev=[])
    for dp, target in zip(dps, targets):
        leaf = dp.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            if b97_local is not None:
                energy = local_cell_energy(cell, base, prepared, leaf, live_s, "ao",
                                           ao_threshold=b97_local.get("ao_threshold"), ao_dtype=b97_local.get("ao_dtype"))
            else:
                energy = bounded_cell_energy(cell, base, prepared, leaf, live_s, "ao")
            op, = torch.autograd.grad(energy, leaf, create_graph=training, retain_graph=True)
        err = 0.5 * (op + op.mT) - target
        if not training:
            err = err.detach()
        mo = 1000.0 * (c.mT @ err @ c)
        blocks["oo_mha"].append(mo[:nocc, :nocc].reshape(-1))
        blocks["ov_mha"].append(mo[:nocc, nocc:].reshape(-1))
        blocks["vv_mha"].append(mo[nocc:nocc + 26, nocc:nocc + 26].reshape(-1))
        blocks["self_energy_mev"].append((0.5 * HA_MEV * (dp * err).sum()).reshape(1))
    return {k: torch.cat(v) for k, v in blocks.items()}


def jt_loss(errors, weight):
    """--jt-weight x [.1 (OO/.6)^2 + (OV/.6)^2 + (lowVV26/.6)^2] (the ground-state J block loss on the triplet
    difference densities' J operators)."""
    return weight * sum(w * (errors[k] / 0.6).square().mean() for k, w in (("oo_mha", .1), ("ov_mha", 1.),
                                                                           ("vv_mha", 1.)))


def frontier_orbitals(record, window, d_threshold=0.0, d_window_ev=0.0):
    """Canonical teacher orbitals of the J frontier term (indices into mo_coeff, sorted): the ``window`` highest occupied
    and lowest virtual orbitals, plus every orbital within ``d_window_ev`` below the HOMO / above the LUMO whose
    Mulliken population on the metal d AOs is at least ``d_threshold`` (the metal-d levels the triplets and the
    frontier levels are made of).  Ground-state teacher quantities only (bank MOs and energies, overlap)."""
    info = record["frontier_info"]
    eps, pop, nocc = info["mo_energy"], info["metal_d"], info["nocc"]
    keep = set(range(max(0, nocc - window), min(len(eps), nocc + window)))
    if d_threshold > 0 and d_window_ev > 0:
        window_ha = d_window_ev / 27.211386245988
        for k in np.nonzero(pop >= d_threshold)[0]:
            if (k < nocc and eps[k] >= eps[nocc - 1] - window_ha) or (k >= nocc and eps[k] <= eps[nocc] + window_ha):
                keep.add(int(k))
    return np.array(sorted(keep), dtype=np.int64)


def frontier_errors(operator_error, record, t, frontier):
    """The J operator error in the frontier orbitals (``frontier`` = (window, d_threshold, d_window_ev)): diagonal
    elements (orbital-energy errors at the teacher density, mHa; split into occupied / virtual) and the off-diagonal
    elements among them (frontier mixing)."""
    index = frontier_orbitals(record, *frontier)
    nocc = record["frontier_info"]["nocc"]
    c = torch.as_tensor(np.asarray(t["mo_coeff"])[:, index], device=operator_error.device, dtype=torch.float64)
    block = 1000.0 * (c.mT @ operator_error @ c)
    diag = block.diagonal()
    occupied = torch.as_tensor(index < nocc, device=block.device)
    off = block[~torch.eye(len(index), dtype=torch.bool, device=block.device)]
    return dict(frontier_diag_mha=diag, frontier_occ_mha=diag[occupied], frontier_vir_mha=diag[~occupied],
                frontier_off_mha=off)


HA_MEV = 27211.386245988


def kt_errors(model, record, r, features, device):
    """Transition-exchange errors of one record: per root the Rayleigh error X.(R - R_target) (meV), the action
    error |R - R_target| and the target's |R_target| (mHa), R = the THC TDA exchange action on the teacher's X."""
    from scripts.tm_bounded import bounded_k_transition
    t, kt = record["teacher"], record["kt"]
    mo = torch.as_tensor(np.asarray(t["mo_coeff"]), device=device, dtype=torch.float64)
    nocc = int((np.asarray(t["mo_occ"]) > 0).sum())
    x = torch.as_tensor(kt["x"], device=device)
    got = bounded_k_transition(
        model, record["row"], r, torch.as_tensor(np.asarray(t["overlap"]), device=device, dtype=torch.float64),
        torch.as_tensor(np.asarray(record["ip"]), device=device, dtype=torch.float64), record["owner"], features,
        mo[:, :nocc], mo[:, nocc:], x)
    target = torch.as_tensor(kt["target"], device=device, dtype=torch.float64)
    diff = got.double() - target                                                       # Ha
    return dict(rayleigh_mev=HA_MEV * (x.double() * diff).sum((-2, -1)),
                action_mha=1000.0 * diff.flatten(1).norm(dim=1),
                target_mha=1000.0 * target.flatten(1).norm(dim=1), spins=list(kt["spins"]))


def kt_loss(errors, scales):
    """--kt-weight * mean over roots of (Rayleigh error / --kt-rayleigh-mev)^2 + (action error / --kt-action-mha)^2."""
    weight, rayleigh, action = scales
    return weight * ((errors["rayleigh_mev"] / rayleigh).square().mean()
                     + (errors["action_mha"] / action).square().mean())


def frontier_loss(errors, scales):
    """J frontier term: --j-frontier-weight * mean (diagonal / --j-frontier-mha)^2 over the frontier orbitals
    + --j-frontier-off-weight * mean (off-diagonal / --j-frontier-mha)^2 among them."""
    weight, off_weight, scale = scales
    term = weight * (errors["frontier_diag_mha"] / scale).square().mean()
    if off_weight and errors["frontier_off_mha"].numel():
        term = term + off_weight * (errors["frontier_off_mha"] / scale).square().mean()
    return term


BALANCE_POWER = float(os.environ.get("TM_BALANCE_POWER", "3"))
# TM_ROTATION_BY_NAME=1: a single-process run draws its rotations like the data-parallel ranks (hash of seed, step and
# record), so runs with different world sizes see the same rotated records
ROTATION_BY_NAME = os.environ.get("TM_ROTATION_BY_NAME", "0") == "1"


def balanced(names, records, rank, world):
    """This rank's share of ``names``: longest-processing-time assignment on the cost estimate natoms^p (p =
    TM_BALANCE_POWER, default 3; the same on every rank: sorted by cost, then name)."""
    if world == 1:
        return list(names)
    load, mine = [0.] * world, []
    for n in sorted(names, key=lambda n: (-records.split[n]["natoms"], n)):
        r = min(range(world), key=lambda i: (load[i], i))
        load[r] += records.split[n]["natoms"] ** BALANCE_POWER
        if r == rank:
            mine.append(n)
    return mine


def evaluate(model, records, names, components, device, bounded=False, b97_local=None, rank=0, world=1,
             kt_scales=(1.0, 30.0, 5.0), frontier=None, frontier_scales=None, levels=None):
    """Validation metrics; with world > 1 every rank evaluates its balanced share and rank 0 merges the pools (the
    other ranks return None)."""
    from scripts.qm9_cs_contract import teacher_loss
    pool, groups, losses = Pool(), {}, {c: 0. for c in components}
    ground = tuple(c for c in components if c != "kt")
    kt_rows = []                 # (spin, Rayleigh error meV, action error mHa, target mHa) per root
    frontier_sums = {}           # J frontier elements: key -> [sum of squares, sum, count]
    for name in balanced(names, records, rank, world):
        record = records.load(name)
        errors = component_errors(model, record, components, training=False, device=device, bounded=bounded,
                                  b97_local=b97_local, frontier=frontier, levels=levels)
        for c in components:
            if c == "kt":
                if "kt" in errors:
                    e = errors["kt"]
                    losses[c] += float(kt_loss(e, kt_scales)) / len(names)
                    kt_rows += [(sp, float(ra), float(ac), float(ta)) for sp, ra, ac, ta in
                                zip(e["spins"], e["rayleigh_mev"], e["action_mha"], e["target_mha"])]
                continue
            pool.add(c, errors[c])
            losses[c] += float(teacher_loss(errors[c], force_loss="mse")) / len(names)
            if c == "j" and frontier is not None:
                losses[c] += float(frontier_loss(errors[c], frontier_scales)) / len(names)
                for key in ("frontier_diag_mha", "frontier_occ_mha", "frontier_vir_mha", "frontier_off_mha"):
                    value = errors[c][key].detach().double().reshape(-1)
                    frontier_sums[key] = [x + y for x, y in zip(frontier_sums.get(key, [0., 0., 0]),
                                                               (float(value.square().sum()), float(value.sum()),
                                                                value.numel()))]
            if c == "j" and "jt" in errors:
                losses[c] += float(jt_loss(errors["jt"], getattr(levels, "jt_weight", 1.0))) / len(names)
                for key in ("oo_mha", "ov_mha", "vv_mha", "self_energy_mev"):
                    value = errors["jt"][key].detach().double().reshape(-1)
                    key = "jt_" + key
                    frontier_sums[key] = [x + y for x, y in zip(frontier_sums.get(key, [0., 0., 0]),
                                                               (float(value.square().sum()), float(value.sum()),
                                                                value.numel()))]
            if c == "j" and levels is not None:
                e = errors[c]
                losses[c] += float(j_level_loss(e, levels)) / len(names)
                occ = e["win_occ"]
                parts = dict(win_occ=e["win_diag_mha"][occ], win_vir=e["win_diag_mha"][~occ], homo=e["homo_mha"],
                             lumo=e["lumo_mha"], resp_norm=e["resp_sq"].sqrt())
                if "dp_norm_mha" in e:
                    parts.update(dp_norm=e["dp_norm_mha"])
                if "valence_diag_mha" in e:
                    vocc = e["valence_occ"]
                    parts.update(valence_occ=e["valence_diag_mha"][vocc], valence_vir=e["valence_diag_mha"][~vocc])
                if "level_mha" in e:
                    locc = e.get("level_occ", occ)
                    parts.update(level_occ=e["level_mha"][locc], level_vir=e["level_mha"][~locc],
                                 level_homo=e["level_homo_mha"], level_lumo=e["level_lumo_mha"],
                                 induced_homo=e["induced_homo_mha"], induced_lumo=e["induced_lumo_mha"])
                for key, value in parts.items():
                    value = value.detach().double().reshape(-1)
                    key = "lv_" + key
                    frontier_sums[key] = [x + y for x, y in zip(frontier_sums.get(key, [0., 0., 0]),
                                                               (float(value.square().sum()), float(value.sum()),
                                                                value.numel()))]
            for g in (record["metal"], size_bin(record["natoms"])):
                groups.setdefault(g, Pool()).add(c, errors[c])
        if len(ground) > 1:
            pool.add("assembled", {k: sum(errors[c][k] for c in ground) for k in METRICS + ("energy_mha",)})
        del errors
    if world > 1:
        import torch.distributed as dist
        parts = [None] * world
        dist.all_gather_object(parts, (pool, groups, losses, kt_rows, frontier_sums))
        if rank != 0:
            return None
        pool, groups, losses, kt_rows, frontier_sums = Pool(), {}, {c: 0. for c in components}, [], {}
        for part_pool, part_groups, part_losses, part_kt, part_frontier in parts:
            pool.merge(part_pool)
            for g, q in part_groups.items():
                groups.setdefault(g, Pool()).merge(q)
            for c in components:
                losses[c] += part_losses[c]
            kt_rows += part_kt
            for key, sums in part_frontier.items():
                frontier_sums[key] = [x + y for x, y in zip(frontier_sums.get(key, [0., 0., 0]), sums)]
    kt = {}
    for spin in ("singlet", "triplet"):
        rows = [row for row in kt_rows if row[0] == spin]
        if rows:
            ray = np.array([row[1] for row in rows])
            kt.update({f"kt_{spin}_roots": len(rows), f"kt_{spin}_rayleigh_rms_mev": float(np.sqrt(np.mean(ray ** 2))),
                       f"kt_{spin}_rayleigh_mean_mev": float(ray.mean()),
                       f"kt_{spin}_action_rel": float(np.mean([row[2] / row[3] for row in rows]))})
    by_group = {g: dict(count=sum(1 for n in names if g in (records.split[n]["metal"],
                                                           size_bin(records.split[n]["natoms"]))), **p.result())
                for g, p in groups.items()}
    frontier_metrics = {}
    for key, (sq, total, count) in frontier_sums.items():
        if count and key.startswith("jt_"):
            frontier_metrics.update({f"j_{key}_rms": math.sqrt(sq / count), f"j_{key}_mean": total / count,
                                     f"j_{key}_count": count})
        elif count and key == "lv_resp_norm":          # sqrt(sum_ia U_ia^2) per complex (dimensionless, x 1e3)
            frontier_metrics.update(j_lv_resp_norm_rms=1e3 * math.sqrt(sq / count), j_lv_resp_norm_mean=1e3 * total / count)
        elif count and key.startswith("lv_"):
            name = "j_" + key
            frontier_metrics.update({f"{name}_rms_mev": HA_MEV / 1000 * math.sqrt(sq / count),
                                     f"{name}_mean_mev": HA_MEV / 1000 * total / count})
        elif count:
            name = "j_" + key[:-len("_mha")]
            frontier_metrics.update({f"{name}_rms_mev": HA_MEV / 1000 * math.sqrt(sq / count),
                                     f"{name}_mean_mev": HA_MEV / 1000 * total / count})
    return dict(**pool.result(), **kt, **frontier_metrics, **{f"{c}_loss": v for c, v in losses.items()},
                loss=sum(losses.values()), by_group=by_group)


def stratified(names, records, limit, seed=0):
    """Up to ``limit`` names, round-robin over metals in a seeded order (every metal represented)."""
    by_metal = {}
    for n in sorted(names, key=lambda n: hashlib.sha256(f"{seed}:{n}".encode()).hexdigest()):
        by_metal.setdefault(records.split[n]["metal"], []).append(n)
    out = []
    while len(out) < min(limit, len(names)):
        for metal in sorted(by_metal):
            if by_metal[metal] and len(out) < limit:
                out.append(by_metal[metal].pop(0))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True, help="reference bank directory")
    p.add_argument("--free-atoms", type=Path, required=True)
    p.add_argument("--teacher", type=Path, action="append", default=None,
                   help="teacher record directories (default: $TM_LABELS/wave1 and wave1_cpu)")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=50, help="write last.pt every this many steps (requeued runs resume from it)")
    p.add_argument("--eval-limit", type=int, default=60)
    p.add_argument("--components", default="b97,k")
    p.add_argument("--b97-angular", type=int, default=146)
    p.add_argument("--heavy-shells", type=int, default=12, help="B97 radial shells of C/N/O/F")
    p.add_argument("--hydrogen-shells", type=int, default=5)
    p.add_argument("--element-shells", default=None, help='JSON overrides of {"Fe": 24, "Cl": 16, ...}')
    p.add_argument("--cell-saturation", type=float, default=2.2)
    p.add_argument("--k-shells", type=int, default=6)
    p.add_argument("--k-angular", type=int, default=50)
    p.add_argument("--k-gram-iterations", type=int, default=64)
    p.add_argument("--k-overlap-weight", type=float, default=0.0,
                   help="weight of the label-free K chart overlap residual (ColdComponentBoundary.k_overlap_residual) "
                        "added to the K loss as weight * mean square / scale^2; 0 = off")
    p.add_argument("--k-overlap-scale", type=float, default=5.0e-3,
                   help="scale of the K chart overlap residual (RMS element of the orthonormalised residual)")
    p.add_argument("--k-overlap-cut", type=float, default=1.0e-3,
                   help="overlap eigenvectors below this are left out of the K chart overlap residual (the runtime's "
                        "linear-dependence threshold of the TM model)")
    p.add_argument("--k-identity", action=argparse.BooleanOptionalAction, default=True,
                   help="T = I dualizer (frozen), the accepted organic scheme")
    p.add_argument("--lr-trunk", type=float, default=1e-4)
    p.add_argument("--lr-b97", type=float, default=2e-4)
    p.add_argument("--lr-k", type=float, default=2e-4)
    p.add_argument("--lr-core", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--cosine", action="store_true")
    p.add_argument("--clip", type=float, default=100.)
    p.add_argument("--rotation-augment", action="store_true")
    p.add_argument("--split", type=Path, default=SPLIT,
                   help="split manifest (default: labelled at the 2026-10-14 freeze -> train, 50 validation, rest test)")
    p.add_argument("--max-atoms", type=int, default=0, help="train/validate only on complexes up to this size")
    p.add_argument("--extra-split", type=Path, default=None,
                   help="augmentation manifest ({complexes: {code: {metal, natoms, charge, ...}}}): an extra training "
                        "pool next to the frozen split (e.g. data/manifests/tm_carbonyl_augment_20261015.json)")
    p.add_argument("--extra-bank", type=Path, default=None, help="reference bank of the --extra-split records")
    p.add_argument("--extra-fraction", type=float, default=0.25,
                   help="share of every batch drawn from the --extra-split pool (oversampled; rounded per batch)")
    p.add_argument("--max-nao", type=int, default=0)
    p.add_argument("--exclude-unstable", action="store_true",
                   help="drop records whose triplet flag is set or uninformative (default: keep, P-local targets)")
    p.add_argument("--init-from", type=Path)
    p.add_argument("--init-registry", default=None,
                   help="registry key of --init-from in test-suite/checkpoints.json (e.g. "
                        "m3_pilot_f_final): its sha256 must match the file, else the run aborts; the key and hash are "
                        "recorded in identity.json")
    p.add_argument("--registry", type=Path,
                   default=Path(__file__).resolve().parents[1] / "test-suite" / "checkpoints.json")
    p.add_argument("--resume-if-exists", action="store_true")
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--device", default="cuda")
    p.add_argument("--memory-fraction", type=float, default=0.0)
    p.add_argument("--profile-steps", type=int, default=0, help="stop after N steps (timing/memory probes)")
    p.add_argument("--stop-at", type=int, default=0,
                   help="stop after this step (its evaluation and last.pt written): a chunk of a longer run that a later "
                        "--resume-if-exists continues (the learning-rate schedule follows --steps)")
    p.add_argument("--batches-from", type=Path, default=None,
                   help="take each step's batch from this run's metrics.jsonl (its update events), e.g. to train an arm "
                        "on exactly the batches of a reference run; steps it does not list use the normal selection")
    p.add_argument("--resume-replay", action="store_true",
                   help="on resume, replay the batch selection of steps 1..step0 so the resumed run draws the batches an "
                        "uninterrupted run would (exact within the first epoch, or with TM_ROTATION_BY_NAME=1)")
    p.add_argument("--bounded", action="store_true",
                   help="memory-bounded B97/K energies (scripts/tm_bounded.py): same loss and gradients, chunked")
    p.add_argument("--b97-dense-max-atoms", type=int, default=0,
                   help="with --bounded: B97 of complexes up to this size runs dense (faster; ~13 GiB at 30 atoms)")
    p.add_argument("--b97-local", action="store_true",
                   help="B97 on tile-local screened AOs (tm_bounded.local_b97, the runtime's k-d tile plan)")
    p.add_argument("--b97-ao-threshold", type=float, default=None, help="local B97 AO screening (default 1e-9)")
    p.add_argument("--b97-ao-dtype", choices=["float64", "float32"], default="float64",
                   help="local B97 AO / density-contraction precision (the integrand stays FP64)")
    p.add_argument("--becke-dtype", choices=["float64", "float32"], default="float64",
                   help="precision of the bounded Becke partition of the learned B97 grid (TM_BECKE_DTYPE); float32: "
                        "loss 1e-7..6e-5, parameter gradients 4e-5..1.5e-4 relative, ~1.5x faster B97 on the RTX 5090")
    p.add_argument("--lr-jgrid", type=float, default=1e-4, help="J grid CDF heads (component j)")
    p.add_argument("--j-shell-plan", default=None, help="J grid shell-subset plan on the B97 rule (default: B97's)")
    p.add_argument("--j-trunk-gradients", action="store_true",
                   help="component j also trains the shared trunk (default: J heads only)")
    p.add_argument("--kt-bank", type=Path, action="append", default=None,
                   help="transition-exchange target directories for "
                        "component kt; records without an entry skip the kt term")
    p.add_argument("--kt-weight", type=float, default=1.0, help="weight of the kt loss")
    p.add_argument("--kt-rayleigh-mev", type=float, default=30.0, help="kt: Rayleigh-error scale (meV per root)")
    p.add_argument("--kt-action-mha", type=float, default=5.0, help="kt: action-error scale (|dR|, mHa per root)")
    p.add_argument("--j-frontier", type=int, default=0,
                   help="J frontier term (component j): the diagonal J operator errors of the N highest occupied and N "
                        "lowest virtual canonical teacher orbitals (0: off)")
    p.add_argument("--j-frontier-d-threshold", type=float, default=0.0,
                   help="J frontier term: also every orbital with at least this Mulliken metal-d population ...")
    p.add_argument("--j-frontier-d-window-ev", type=float, default=0.0,
                   help="... within this window (eV) below the HOMO / above the LUMO")
    p.add_argument("--j-frontier-mha", type=float, default=0.2, help="J frontier term: element scale (mHa)")
    p.add_argument("--j-frontier-weight", type=float, default=1.0, help="J frontier term: weight of the diagonal")
    p.add_argument("--j-frontier-off-weight", type=float, default=0.0,
                   help="J frontier term: weight of the off-diagonal elements among the frontier orbitals")
    # level-oriented J terms (j_level_errors / j_level_loss): first-derivative J operator labels at the teacher
    # density, weighted by where the SCF levels feel them
    p.add_argument("--j-force-weight", type=float, default=1.0,
                   help="J: weight of the force term (force/50)^2 (the accepted teacher loss uses 1)")
    p.add_argument("--j-oo-weight", type=float, default=0.1,
                   help="J: weight of the occupied-occupied block (the accepted teacher loss uses 0.1)")
    p.add_argument("--j-window-ev", type=float, default=3.0,
                   help="J level terms: canonical teacher orbitals within this window below the HOMO / above the LUMO")
    p.add_argument("--j-window-weight", type=float, default=0.0,
                   help="J: weight of mean (E_pp / --j-window-mha)^2 over the window orbitals (diagonal level errors)")
    p.add_argument("--j-window-mha", type=float, default=0.6)
    p.add_argument("--j-response-weight", type=float, default=0.0,
                   help="J: weight of sum_ia (E_ia / (eps_a - eps_i))^2 / --j-response-scale^2 (the uncoupled density "
                        "change the OV error drives)")
    p.add_argument("--j-response-scale", type=float, default=1e-3)
    p.add_argument("--j-level-weight", type=float, default=0.0,
                   help="J: weight of mean ((E_pp + <p|J_L[dP]|p>) / --j-level-mha)^2 over the window orbitals "
                        "(first-order SCF level error: static + Coulomb potential of the induced density)")
    p.add_argument("--j-level-mha", type=float, default=0.6)
    p.add_argument("--j-level-set", choices=("window", "valence"), default="window",
                   help="orbitals of the first-order level term: the --j-window-ev window around the gap (scheme D) or "
                        "all valence levels (occupied above the chemical core, virtuals up to --j-static-virtual-ev)")
    p.add_argument("--j-dp-weight", type=float, default=0.0,
                   help="J: weight of dP . J_L[dP] / s^2, the Coulomb norm of the Hartree-coupled induced density of "
                        "the OV operator error at the teacher density (the level term's solve; s^2 = --j-dp-scale-mha)")
    p.add_argument("--j-dp-scale-mha", type=float, default=1.0, help="s^2 of the dP term (mHa)")
    p.add_argument("--j-static-weight", type=float, default=0.0,
                   help="J: weight of mean (E_pp / --j-static-mha)^2, the static diagonal over all valence levels "
                        "(occupied above the chemical core, virtuals up to --j-static-virtual-ev above the LUMO)")
    p.add_argument("--j-static-mha", type=float, default=0.6)
    p.add_argument("--j-static-virtual-ev", type=float, default=10.0)
    p.add_argument("--j-level-response", choices=["coupled", "uncoupled"], default="coupled",
                   help="induced density of the level term: Hartree-coupled (RPA, CG solve) or uncoupled response")
    p.add_argument("--j-level-iterations", type=int, default=20, help="CG iterations of the coupled response")
    p.add_argument("--j-level-tol", type=float, default=1e-2, help="relative CG residual of the coupled response")
    p.add_argument("--j-level-linear", action=argparse.BooleanOptionalAction, default=True,
                   help="level term: the learned J kernel's cell products by the linear-scaling Gaussian-cell Hartree "
                        "(scripts/qm9_cell_j_linear.py, default FP32-mesh config: 2-3e-7 relative on the AO charges, "
                        "better than the dense FP32 rows; --no-j-level-linear: the dense rows)")
    p.add_argument("--jt-bank", type=Path, default=None,
                   help="J transition labels (exact J of the teacher's "
                        "triplet difference densities; needs --kt-bank for the amplitudes): the J component also fits "
                        "the learned J's operator of those densities (records without labels skip the term)")
    p.add_argument("--jt-weight", type=float, default=1.0,
                   help="weight of the J transition term (the ground-state J block loss on the dP operators)")
    p.add_argument("--j-level-metrics", action=argparse.BooleanOptionalAction, default=True,
                   help="validation: report the level-oriented J metrics (one extra J kernel apply per complex)")
    p.add_argument("--no-initial-eval", action="store_true",
                   help="skip the step-0 validation of a fresh run (e.g. a fine-tune whose start is already evaluated)")
    p.add_argument("--skip-oom", action="store_true",
                   help="drop a training record's term from the step when it runs out of GPU memory (shared GPUs)")
    p.add_argument("--keep-eval-checkpoints", action="store_true",
                   help="also save step<N>.pt at every evaluation (checkpoint selection on downstream validation)")
    p.add_argument("--k-gram-points", type=int, default=None,
                   help="bounded K: explicit squared Gram up to this many K points (TM_K_GRAM_POINTS, default 15000)")
    a = p.parse_args()
    a.init_sha256 = None
    if a.init_from:
        digest = hashlib.sha256()
        with open(a.init_from, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                digest.update(chunk)
        a.init_sha256 = digest.hexdigest()
        if a.init_registry:
            entry = json.loads(a.registry.read_text())["files"].get(a.init_registry)
            if entry is None or entry.get("sha256") != a.init_sha256:
                raise SystemExit(f"--init-from {a.init_from}: sha256 {a.init_sha256} does not match the registry entry "
                                 f"{a.init_registry!r} ({None if entry is None else entry.get('sha256')}) in {a.registry}")
    os.environ["TM_BECKE_DTYPE"] = a.becke_dtype
    if a.j_trunk_gradients:
        # the J force loss then differentiates compiled trunk / grid functions twice through the trunk parameters:
        # their backward must not donate buffers (as in the runtime, scripts/runtime_model.py)
        import torch._functorch.config as functorch_config
        functorch_config.donated_buffer = False
    if a.lr_trunk > 0:
        # a trained trunk needs the force losses' double backward through the Becke partitions of the learned grids;
        # the compiled Becke row kernels (aot_autograd) have none: eager Becke (same values, slower)
        os.environ["MLES_BECKE_COMPILE"] = "0"
    if a.k_gram_points is not None:
        from scripts import tm_bounded
        tm_bounded.K_GRAM_POINTS = int(a.k_gram_points)
    # data parallel under torchrun: each rank trains its balanced share of every batch, gradients are summed over
    # ranks (the same full-batch gradient as one process), rank 0 alone logs and saves; validation is shared too
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        import datetime
        import torch.distributed as dist
        # more ranks than cards: fold the ranks onto the cards (0, 1, ..., n-1, n-1, ..., 1, 0, ...).  balanced() gives
        # rank 0 the largest record of a batch, so the largest then shares its card with the smallest
        turn, local = divmod(int(os.environ["LOCAL_RANK"]), torch.cuda.device_count())
        if turn % 2:
            local = torch.cuda.device_count() - 1 - local
        torch.cuda.set_device(local)
        dist.init_process_group(os.environ.get("TM_DIST_BACKEND", "nccl"), timeout=datetime.timedelta(hours=3))
        a.device = f"cuda:{local}"
    teacher_dirs = a.teacher or [LABELS / "wave1", LABELS / "wave1_cpu"]
    resume = a.output / "last.pt" if a.resume_if_exists and (a.output / "last.pt").exists() else None
    a.output.mkdir(parents=True, exist_ok=True)
    if a.memory_fraction and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    os.environ.setdefault("MLES_BECKE_ITERATIONS", "3")
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    device = torch.device(a.device)
    components = tuple(a.components.split(","))
    if not set(components) <= {"b97", "k", "j", "kt"}:
        raise ValueError("components: b97, k, j, kt")
    if "kt" in components and not a.kt_bank:
        raise ValueError("component kt needs --kt-bank")
    kt_scales = (a.kt_weight, a.kt_rayleigh_mev, a.kt_action_mha)
    frontier = ((a.j_frontier, a.j_frontier_d_threshold, a.j_frontier_d_window_ev)
                if a.j_frontier > 0 and "j" in components else None)
    frontier_scales = (a.j_frontier_weight, a.j_frontier_off_weight, a.j_frontier_mha)
    from types import SimpleNamespace
    levels = (SimpleNamespace(force_weight=a.j_force_weight, oo_weight=a.j_oo_weight, window_ev=a.j_window_ev, window_weight=a.j_window_weight,
                              window_mha=a.j_window_mha, response_weight=a.j_response_weight,
                              response_scale=a.j_response_scale, level_weight=a.j_level_weight,
                              level_mha=a.j_level_mha, metrics=a.j_level_metrics, response=a.j_level_response,
                              iterations=a.j_level_iterations, tol=a.j_level_tol, linear=a.j_level_linear,
                              dp_weight=a.j_dp_weight, dp_scale_mha=a.j_dp_scale_mha, static_weight=a.j_static_weight,
                              level_set=a.j_level_set,
                              static_mha=a.j_static_mha, static_virtual_ev=a.j_static_virtual_ev,
                              jt_bank=a.jt_bank,
                              jt_weight=a.jt_weight)
              if "j" in components else None)
    log = (a.output / "metrics.jsonl").open("a") if rank == 0 else None

    def emit(row):
        if rank != 0:
            return
        row = dict(row, time=time.time(), gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30
                   if device.type == "cuda" else 0.)
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps(row), flush=True)

    if a.jt_bank and not a.kt_bank:
        # the J transition labels need the transition bank's amplitudes: without --kt-bank every record would skip the
        # triplet-J term silently
        raise SystemExit("--jt-bank needs --kt-bank (the triplet amplitudes of the J transition labels)")
    records = TMRecords(teacher_dirs, a.bank, a.free_atoms, split=a.split, max_atoms=a.max_atoms, max_nao=a.max_nao,
                        exclude_unstable=a.exclude_unstable, extra_split=a.extra_split, extra_bank=a.extra_bank,
                        kt_banks=a.kt_bank if ("kt" in components or a.jt_bank) else ())
    b97_local = (dict(ao_threshold=a.b97_ao_threshold, ao_dtype=getattr(torch, a.b97_ao_dtype)) if a.b97_local
                 else None)
    model = build_model(a, device)
    if a.init_from:
        model.load_state_dict(torch.load(a.init_from, map_location="cpu", weights_only=False)["model"])
    rates = dict(trunk=a.lr_trunk, b97_cdf=a.lr_b97, k_cdf=a.lr_k, core=a.lr_core, j=0., pair_adapter=0.,
                 j_trunk=0.)
    groups = [g for g in model.parameter_groups(rates) if any(q.requires_grad for q in g["params"])]
    state = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    if state is not None:
        model.load_state_dict(state["model"])
    if "j" in components:
        # J grid heads trained alongside B97 and K (own exact target and backward); a run resumed from a checkpoint
        # without them starts them from its current B97 heads, as the separate J stage did
        heads = (state or {}).get("j_master")
        if heads is None and a.init_from:
            heads = torch.load(a.init_from, map_location="cpu", weights_only=False).get("j_master")
        j_master = attach_j_grid_master(model, a.j_shell_plan, heads)
        groups.append(dict(name="j_grid", params=[q for n, q in j_master.named_parameters()
                                                  if not n.startswith("backbone.")], lr=a.lr_jgrid))
    for g in groups:
        g["base_lr"] = g["lr"]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.)
    step0, best, validation = 0, math.inf, None
    if state is not None:
        saved = state["optimizer"]
        if len(saved["param_groups"]) == len(groups) - 1 and groups[-1]["name"] == "j_grid":
            # J joins a running stage 1: restore the other groups' moments, fresh moments for the J heads
            optimizer = torch.optim.AdamW(groups[:-1], weight_decay=0.)
            optimizer.load_state_dict(saved)
            optimizer.add_param_group(dict(groups[-1], weight_decay=0.))
            best = math.inf                              # the validation loss now includes J
        else:
            optimizer.load_state_dict(saved)
            best = float(state.get("best", math.inf))
        step0 = int(state["step"])
        validation = state.get("validation")
    train_names = records.available("train")
    if validation is None:
        validation = stratified(records.available("validation"), records, a.eval_limit)
    trained = [q for g in groups for q in g["params"] if q.requires_grad]
    if world > 1:
        box = [validation]
        dist.broadcast_object_list(box, src=0)
        validation = box[0]
        with torch.no_grad():                       # identical start on every rank
            extra = [model.j_grid_master] if "j" in components else []
            for module in list(model.modules().values()) + extra:
                for q in list(module.parameters()) + list(module.buffers()):
                    if q.is_floating_point():
                        if q.data.is_contiguous():
                            dist.broadcast(q.data, src=0)
                        else:                         # (strided buffers: broadcast a contiguous copy)
                            buf = q.data.contiguous()
                            dist.broadcast(buf, src=0)
                            q.data.copy_(buf)
    if rank == 0:
        (a.output / "identity.json").write_text(json.dumps(dict(
            args={k: str(v) for k, v in vars(a).items()}, contract=model.contract(), functional="b3lyp5",
            groups={g["name"]: dict(count=sum(q.numel() for q in g["params"]), lr=g["lr"]) for g in groups},
            free_atoms_sha256=records.free_atoms_sha, train_available=len(train_names), validation=validation,
            test_accessed=False, world_size=world), default=str, indent=1))
    emit(dict(event="start", train=len(train_names), validation=len(validation), step0=step0, world_size=world))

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

    def save(filename, step):
        if rank != 0:
            return
        tmp = a.output / (filename + ".tmp")
        extra = (dict(j_master=j_grid_heads(model), j_grid=dict(template="b97", shell_plan=a.j_shell_plan))
                 if "j" in components else {})   # j_master / j_grid: loadable as MLES_J_GRID (attach_j_grid)
        torch.save(dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        contract=model.contract(), args=vars(a), best=best, validation=validation, **extra), tmp)
        tmp.replace(a.output / filename)

    def run_eval(step):
        nonlocal best, validation
        if len(validation) < a.eval_limit and rank == 0:
            # the label pool and the bank are still filling: grow the validation set (never shrink or reorder it) up
            # to --eval-limit; the best-checkpoint selection restarts on the larger set
            extra = [n for n in stratified(records.available("validation"), records, a.eval_limit)
                     if n not in validation][:a.eval_limit - len(validation)]
            if extra:
                validation = validation + extra
                best = math.inf
                emit(dict(event="validation-grown", step=step, validation=len(validation), added=extra))
        if world > 1:
            box = [(validation, best)]
            dist.broadcast_object_list(box, src=0)
            validation, best = box[0]
        model.trunk.eval()
        result = evaluate(model, records, validation, components, device, bounded=a.bounded, b97_local=b97_local,
                          rank=rank, world=world, kt_scales=kt_scales, frontier=frontier,
                          frontier_scales=frontier_scales, levels=levels)
        model.trunk.train()
        if rank != 0:
            return
        emit(dict(event="evaluation", step=step, split="validation", molecules=len(validation), **result))
        if result["loss"] < best:
            best = result["loss"]
            save("best.pt", step)
        save("last.pt", step)
        if a.keep_eval_checkpoints:
            save(f"step{step}.pt", step)

    from scripts.qm9_cs_contract import teacher_loss
    if step0 == 0 and not a.profile_steps and not a.no_initial_eval:
        run_eval(0)
    order, cursor = [], 0
    extra_order, extra_cursor = [], 0
    n_extra = int(round(a.extra_fraction * a.batch)) if a.extra_split else 0
    n_base = a.batch - n_extra
    fixed_batches = {}
    if a.batches_from is not None:
        for line in a.batches_from.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") == "update":
                fixed_batches[int(event["step"])] = list(event["batch"])
    if a.resume_replay and step0 > 0:
        # the batch selection of the steps already taken (shuffles only; rank 0 draws, as in the loop)
        for _ in range(step0):
            if cursor + n_base > len(order):
                order = records.available("train") if rank == 0 else []
                random.shuffle(order); cursor = 0
            cursor += n_base
            if n_extra:
                if extra_cursor + n_extra > len(extra_order):
                    extra_order = records.available("train_extra") if rank == 0 else []
                    random.shuffle(extra_order); extra_cursor = 0
                extra_cursor += n_extra
        if world > 1:
            box = [(order, cursor, extra_order, extra_cursor)]
            dist.broadcast_object_list(box, src=0)
            order, cursor, extra_order, extra_cursor = box[0]
    for step in range(step0 + 1, a.steps + 1):
        if cursor + n_base > len(order):
            order = records.available("train") if rank == 0 else []   # picks up newly banked records each epoch
            random.shuffle(order); cursor = 0
            if world > 1:
                box = [order]
                dist.broadcast_object_list(box, src=0)
                order = box[0]
        batch = order[cursor:cursor + n_base]; cursor += n_base
        if n_extra:
            # augmentation records: their own shuffled cycle, n_extra per batch (oversampled relative to the pool)
            if extra_cursor + n_extra > len(extra_order):
                extra_order = records.available("train_extra") if rank == 0 else []
                random.shuffle(extra_order); extra_cursor = 0
                if world > 1:
                    box = [extra_order]
                    dist.broadcast_object_list(box, src=0)
                    extra_order = box[0]
            batch = batch + extra_order[extra_cursor:extra_cursor + n_extra]; extra_cursor += n_extra
        if step in fixed_batches:
            batch = fixed_batches[step]
        scale = min(1., step / max(1, a.warmup))
        if a.cosine:
            scale *= 0.5 * (1 + math.cos(math.pi * min(1., step / a.steps)))
        for g in groups:
            g["lr"] = g["base_lr"] * scale
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tick = time.perf_counter()
        totals = {c: 0. for c in components}
        overlap_square = 0.       # sum over the batch of the K chart overlap residual (mean square; diagnostics)
        level_terms = {}          # this rank's J level / dP / static terms (means over its records; diagnostics)
        skipped = []
        for name in balanced(batch, records, rank, world):
            record = records.load(name)
            if a.rotation_augment:
                from scipy.spatial.transform import Rotation
                seed = (random.getrandbits(32) if world == 1 and not ROTATION_BY_NAME else
                        int(hashlib.sha256(f"{a.seed}:{step}:{name}".encode()).hexdigest()[:8], 16))
                record = rotate_record(record, Rotation.random(random_state=seed).as_matrix())
            for c in components:
                if c == "kt" and record.get("kt") is None:
                    continue
                saved = None
                try:
                    errors = component_errors(model, record, (c,), training=True, device=device, bounded=a.bounded,
                                              b97_dense_max_atoms=a.b97_dense_max_atoms, b97_local=b97_local,
                                              frontier=frontier if c == "j" else None,
                                              levels=levels if c == "j" else None)
                    term = kt_loss(errors[c], kt_scales) if c == "kt" else teacher_loss(errors[c], force_loss="mse")
                    if c == "k" and a.k_overlap_weight > 0:
                        residual = model.k_overlap_residual(model._k_points_last, cut=a.k_overlap_cut)
                        overlap_square += float(residual.detach())
                        term = term + a.k_overlap_weight * residual / a.k_overlap_scale ** 2
                    if c == "j" and frontier is not None:
                        term = term + frontier_loss(errors[c], frontier_scales)
                    if c == "j" and levels is not None:
                        term = term + j_level_loss(errors[c], levels)
                        for key, value in getattr(levels, "last_terms", {}).items():
                            level_terms[key] = level_terms.get(key, 0.) + value
                        level_terms["records"] = level_terms.get("records", 0) + 1
                    if c == "j" and "jt" in errors:
                        term = term + jt_loss(errors["jt"], a.jt_weight)
                    if not bool(torch.isfinite(term)):
                        raise FloatingPointError(f"nonfinite {c} loss on {name}")
                    totals[c] += float(term.detach()) / len(batch)
                    if (c == "j" and not a.j_trunk_gradients) or c == "kt":
                        # J heads only: the J force still differentiates the trunk features in the geometry, but the J
                        # loss does not train the trunk (B97 and K train it), as in the separate J stage; the transition
                        # term likewise trains the K heads only
                        heads = (groups[-1]["params"] if c == "j" else
                                 next(g for g in groups if g["name"] == "k_cdf")["params"])
                        for q, g in zip(heads, torch.autograd.grad(term / len(batch), heads, allow_unused=True)):
                            if g is not None:
                                q.grad = g if q.grad is None else q.grad + g
                    else:
                        saved = ({q: (None if q.grad is None else q.grad.clone()) for q in trained}
                                 if a.skip_oom else None)
                        (term / len(batch)).backward()
                    del errors, term
                except torch.OutOfMemoryError:
                    if a.skip_oom and saved is not None:     # undo a partial backward of this record
                        for q, g in saved.items():
                            q.grad = g
                    # a shared GPU (another process's memory) can push the largest complexes over the card: with
                    # --skip-oom the record's term is dropped from this step (its gradient was not accumulated)
                    if not a.skip_oom:
                        raise
                    errors = term = None
                    skipped.append(name)
                if skipped and skipped[-1] == name:       # outside the handler: the traceback's frames are released
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
        if device.type == "cuda":
            torch.cuda.synchronize()
        local_seconds = time.perf_counter() - tick
        rank_seconds = [local_seconds]
        if world > 1:
            box = [None] * world
            dist.all_gather_object(box, local_seconds)      # each rank's own compute time (load balance)
            rank_seconds = box
            all_reduce_gradients()
            summed = torch.tensor([totals[c] for c in components] + [overlap_square], dtype=torch.float64,
                                  device=device)
            dist.all_reduce(summed)
            totals = {c: float(v) for c, v in zip(components, summed.tolist())}
            overlap_square = float(summed[-1])
        norms = {g["name"]: float(torch.nn.utils.clip_grad_norm_([q for q in g["params"] if q.requires_grad], a.clip,
                                                                  error_if_nonfinite=True))
                 for g in groups}
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        emit(dict(event="update", step=step, batch=batch, lr_scale=scale, group_norms=norms,
                  seconds=time.perf_counter() - tick, train_pool=len(order), extra_pool=len(extra_order),
                  atoms=[records.split[n]["natoms"] for n in batch], **{f"{c}_loss": v for c, v in totals.items()},
                  **(dict(oom_skipped=skipped) if skipped else {}),
                  **(dict(k_overlap_rms=math.sqrt(overlap_square / len(batch))) if a.k_overlap_weight > 0 else {}),
                  **({f"j_term_{k}_mean": v / level_terms["records"] for k, v in level_terms.items() if k != "records"}
                     if level_terms.get("records") else {}),
                  **(dict(rank_seconds=rank_seconds) if world > 1 else {})))
        if a.profile_steps and step - step0 >= a.profile_steps:
            emit(dict(event="profile-complete"))
            return
        if step % a.eval_every == 0 or step == a.steps:
            run_eval(step)
        elif step % a.save_every == 0 or step == a.stop_at:
            save("last.pt", step)
        if a.stop_at and step == a.stop_at and step < a.steps:
            emit(dict(event="stopped", step=step))
            if world > 1:
                dist.destroy_process_group()
            return
    emit(dict(event="complete", best_validation_loss=best))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
