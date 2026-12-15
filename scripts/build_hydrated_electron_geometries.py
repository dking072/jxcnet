#!/usr/bin/env python3
"""Periodic water geometries for the PBEh(40)-rVV10 hydrated-electron data campaign.

Cells follow Diaz Miron et al.: 64 H2O in a 12.42 A cube (1 g/cm^3).  Bulk seeds are the
papers' own ground-state ensemble (t=0 of their ROKS trajectories) and the Zenodo 17509496
water bank (Cheng et al. revPBE0-D3 frames over many thermodynamic states).  Classes:

  esmd_t0           the papers' S0 ensemble: t=0 frames of the 100 ROKS trajectories (SCAN0-DeePMD, 330 K)
  zenodo_near1g     Zenodo 17509496 frames with |L-12.42| < 0.5 %, COM-rescaled to 12.42 A
  zenodo_density    Zenodo 17509496 frames at other densities, native cubic cells (L 11.5-14.1 A)
  thermal           bulk + isotropic Gaussian atomic displacements (sigma 0.03-0.06 A)
  hbond_defect      one molecule rigidly rotated about its O (60-180 deg): broken/bifurcated H bonds
  compressed_oo     one H-bonded donor translated rigidly along O..O to 2.38-2.60 A
  proton_shared     compressed pair (2.38-2.55 A) with the bridging H at 0.42-0.58 of O..O (Zundel-like)
  ion_pair          bridging H fully transferred (H3O+ ... OH- contact pair, O..H 0.98-1.05 A)
  oh_stretch        one O-H bond stretched to 1.12-1.45 A along its bond (H-atom-transfer precursor)
  esmd_s0           S0 labels at frames of the published ROKS S1 trajectories (Zenodo 17714130)

W16 frames (7.82 A, 1 g/cm^3) come from the committed seed extxyz.  Planned-but-unlabelled
sets are listed in the manifest: W64 + e- (vertical anion doublets on bulk frames), and the
ESMD S1/triplet frames (ROKS) along the photochemical pathway (H3O+, OH*, e-(aq)).

Each geometry is written as an ``.npz`` (atomic_numbers, positions_angstrom, cell_angstrom,
metadata_json) and summarized in a JSON manifest.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path

import numpy as np

CELL_W64 = 12.42
MASS = {1: 1.00794, 8: 15.9994}
LIMITS = {"oo_min": 2.30, "hh_inter_min": 1.30, "oh_inter_min": 1.20}


def _mic(d, L):
    return d - L * np.round(d / L)


def _molecules(numbers):
    o = np.nonzero(numbers == 8)[0]
    return o


def _assign_waters(numbers, pos, L):
    """Return (n_wat, 3) indices O,H,H by nearest-O assignment of hydrogens (MIC)."""
    o_idx = np.nonzero(numbers == 8)[0]
    h_idx = np.nonzero(numbers == 1)[0]
    d = np.linalg.norm(_mic(pos[h_idx][:, None] - pos[o_idx][None], L), axis=-1)
    owner = d.argmin(1)
    groups = {i: [] for i in range(len(o_idx))}
    for h, w in zip(h_idx, owner):
        groups[w].append(h)
    return o_idx, groups


def _unwrap_molecule(pos, idx, L):
    ref = pos[idx[0]]
    return np.array([ref + _mic(pos[i] - ref, L) for i in idx])


def checks(numbers, pos, L):
    o_idx, groups = _assign_waters(numbers, pos, L)
    owner = np.full(len(numbers), -1)
    for w, o in enumerate(o_idx):
        owner[o] = w
        for h in groups[w]:
            owner[h] = w
    d = np.linalg.norm(_mic(pos[:, None] - pos[None], L), axis=-1)
    inter = owner[:, None] != owner[None]
    np.fill_diagonal(d, np.inf)
    oo = d[np.ix_(numbers == 8, numbers == 8)]
    hh = np.where(inter, d, np.inf)[np.ix_(numbers == 1, numbers == 1)]
    oh = np.where(inter, d, np.inf)[np.ix_(numbers == 8, numbers == 1)]
    oh_intra = [np.linalg.norm(_mic(pos[h] - pos[o_idx[w]], L)) for w in groups for h in groups[w]]
    return {"oo_min": float(oo.min()), "hh_inter_min": float(hh.min()), "oh_inter_min": float(oh.min()),
            "oh_intra_max": float(max(oh_intra)), "oh_intra_min": float(min(oh_intra)),
            "hydrogens_per_oxygen": sorted({len(v) for v in groups.values()})}


def rescale_to_cell(numbers, pos, lat, L_new):
    """Rescale molecular centres of mass from a cubic cell to L_new; keep intramolecular geometry."""
    L_old = float(lat[0, 0])
    o_idx, groups = _assign_waters(numbers, pos, L_old)
    out = pos.copy()
    for w, o in enumerate(o_idx):
        idx = [o] + groups[w]
        mol = _unwrap_molecule(pos, idx, L_old)
        m = np.array([MASS[int(numbers[i])] for i in idx])
        com = (m[:, None] * mol).sum(0) / m.sum()
        out[idx] = mol - com + com * (L_new / L_old)
    return out % L_new


def _hbond_pairs(numbers, pos, L, groups, o_idx):
    """Donor-acceptor pairs (donor water, H index, acceptor water) with O..O < 3.3 and angle < 35 deg."""
    pairs = []
    for wd, od in enumerate(o_idx):
        for h in groups[wd]:
            vh = _mic(pos[h] - pos[od], L)
            for wa, oa in enumerate(o_idx):
                if wa == wd:
                    continue
                voo = _mic(pos[oa] - pos[od], L)
                r = np.linalg.norm(voo)
                if r < 3.3:
                    cosang = np.dot(vh, voo) / (np.linalg.norm(vh) * r)
                    if cosang > np.cos(np.deg2rad(35.0)):
                        pairs.append((wd, h, wa, r))
    return pairs


def _rotation(axis, angle):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def perturb(kind, numbers, pos, L, rng, max_tries=400):
    """Apply one perturbation; accept when the new O-O / intermolecular H-H minima do not fall
    below min(limit, parent minimum - 0.02 A) (the parent frame may itself be below a limit)."""
    o_idx, groups = _assign_waters(numbers, pos, L)
    parent = checks(numbers, pos, L)
    for _ in range(max_tries):
        new = pos.copy()
        info = {"kind": kind}
        if kind == "thermal":
            sigma = rng.uniform(0.03, 0.06)
            new = new + rng.normal(scale=sigma, size=new.shape)
            info["sigma_angstrom"] = sigma
            lim = dict(LIMITS)
        elif kind == "hbond_defect":
            w = int(rng.integers(len(o_idx)))
            idx = [o_idx[w]] + groups[w]
            mol = _unwrap_molecule(pos, idx, L)
            ang = np.deg2rad(rng.uniform(60, 180))
            rot = _rotation(rng.normal(size=3), ang)
            new[idx] = (mol - mol[0]) @ rot.T + mol[0]
            info.update(water=w, angle_deg=float(np.rad2deg(ang)))
            lim = dict(LIMITS)
        elif kind in ("compressed_oo", "proton_shared", "ion_pair"):
            pairs = _hbond_pairs(numbers, pos, L, groups, o_idx)
            wd, h, wa, r = pairs[int(rng.integers(len(pairs)))]
            od, oa = o_idx[wd], o_idx[wa]
            target = rng.uniform(2.38, 2.60 if kind == "compressed_oo" else 2.55)
            voo = _mic(pos[oa] - pos[od], L)
            shift = voo / np.linalg.norm(voo) * (np.linalg.norm(voo) - target)
            idx = [od] + groups[wd]
            mol = _unwrap_molecule(pos, idx, L)
            new[idx] = mol + shift
            info.update(donor=wd, acceptor=wa, hydrogen=int(h), oo_before=float(r), oo_target=float(target))
            lim = dict(LIMITS, oo_min=2.30)
            if kind in ("proton_shared", "ion_pair"):
                od_pos = new[od]
                voo = _mic(pos[oa] - od_pos, L)
                if kind == "proton_shared":
                    frac = rng.uniform(0.42, 0.58)
                    new[h] = od_pos + frac * voo + rng.normal(scale=0.03, size=3)
                    info["shared_fraction"] = float(frac)
                    lim["oh_inter_min"] = 0.95
                else:
                    doh = rng.uniform(0.98, 1.05)
                    new[h] = pos[oa] - voo / np.linalg.norm(voo) * doh
                    info["oh_after_transfer"] = float(doh)
                    lim["oh_inter_min"] = 0.90
        elif kind == "oh_stretch":
            w = int(rng.integers(len(o_idx)))
            h = groups[w][int(rng.integers(2))]
            v = _mic(pos[h] - pos[o_idx[w]], L)
            r = rng.uniform(1.12, 1.45)
            new[h] = pos[o_idx[w]] + v / np.linalg.norm(v) * r
            info.update(water=w, hydrogen=int(h), oh_target=float(r))
            lim = dict(LIMITS, oh_inter_min=1.05)
        else:
            raise ValueError(kind)
        new %= L
        c = checks(numbers, new, L)
        allowed = ([2], parent["hydrogens_per_oxygen"])
        if kind not in ("thermal", "hbond_defect", "compressed_oo"):
            allowed = allowed + ([1, 2, 3],)
        if (c["oo_min"] >= min(lim["oo_min"], parent["oo_min"] - 0.02)
                and c["hh_inter_min"] >= min(lim["hh_inter_min"], parent["hh_inter_min"] - 0.02)
                and c["hydrogens_per_oxygen"] in allowed):
            info["checks"] = c
            info["parent_checks"] = parent
            return new, info
    raise RuntimeError(f"no acceptable {kind} perturbation")


def _raw_checks(numbers, pos, L, info):
    d = np.linalg.norm(_mic(pos[:, None] - pos[None], L), axis=-1)
    np.fill_diagonal(d, np.inf)
    o = numbers == 8
    h = numbers == 1
    oo = d[np.ix_(o, o)].min()
    # intermolecular H..H: exclude the two closest H of each H (its partner within 1.8 A)
    hh = d[np.ix_(h, h)]
    hh_inter = np.sort(hh, axis=1)[:, 1] if hh.shape[0] > 2 else hh.min(1)
    return {"oo_min": float(oo), "hh_inter_min": float(hh_inter.min())}


def _save(path: Path, numbers, pos, L, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    cell = np.eye(3) * L
    np.savez_compressed(path, atomic_numbers=numbers.astype(np.int32), positions_angstrom=pos,
                        cell_angstrom=cell, metadata_json=np.asarray(json.dumps(meta, sort_keys=True, default=float)))
    return hashlib.sha256(np.ascontiguousarray(pos).tobytes()).hexdigest()


def read_esmd(path: Path, L=CELL_W64, first_only=False):
    """Frames of a Zenodo 17714130 ESMD trajectory (193 lines/frame; last 'Cl' = electron centre)."""
    lines = path.read_text().splitlines()
    if first_only:
        lines = lines[: int(lines[0]) + 2] + [""]
    n = int(lines[0])
    frames = []
    for s in range(0, len(lines) - n - 1, n + 2):
        rows = [ln.split() for ln in lines[s + 2:s + 2 + n]]
        sym = [r[0] for r in rows]
        xyz = np.array([[float(v) for v in r[1:4]] for r in rows])
        keep = [i for i, z in enumerate(sym) if z in ("O", "H")]
        center = xyz[[i for i, z in enumerate(sym) if z == "Cl"]]
        frames.append((np.array([8 if sym[i] == "O" else 1 for i in keep]), xyz[keep] % L,
                       center[0] if len(center) else None))
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zenodo-geometry", type=Path,
                   default=Path(os.path.expandvars("zenodo17509496/train")))
    p.add_argument("--esmd-dir", type=Path, help="extracted 01_ESMDtrajectories of Zenodo 17714130")
    p.add_argument("--w16-xyz", type=Path, default=Path("data/manifests/hydrated_electron_w16_seed_frames.extxyz"))
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--n-bulk", type=int, default=160)
    p.add_argument("--n-per-class", type=int, nargs=6, default=[40, 30, 30, 30, 20, 20],
                   metavar=("THERMAL", "HBOND", "COMPRESSED", "SHARED", "IONPAIR", "OHSTRETCH"))
    p.add_argument("--n-esmd", type=int, default=40)
    p.add_argument("--n-density", type=int, default=40)
    p.add_argument("--n-w16-bulk", type=int, default=40)
    p.add_argument("--n-w16-defect", type=int, default=12)
    p.add_argument("--seed", type=int, default=20261010)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []

    def emit(gid, cls, numbers, pos, L, meta, bulk_parent=False):
        meta = {"id": gid, "class": cls, "cell_angstrom": L, **meta}
        sha = _save(args.out_root / gid.split("_")[0] / cls / f"{gid}.npz", numbers, pos, L, meta)
        rows.append({**meta, "path": f"{gid.split('_')[0]}/{cls}/{gid}.npz", "positions_sha256": sha})
        if bulk_parent:
            bulk.append((numbers, pos, gid))

    bulk = []
    # (1) The papers' own ground-state ensemble: t = 0 of the 100 ROKS trajectories (Zenodo 17714130),
    #     i.e. independent SCAN0-DeePMD NVT (330 K) configurations in the 12.42 A cell.
    trajs = []
    if args.esmd_dir is not None:
        trajs = sorted(glob.glob(str(args.esmd_dir / "trajectory_*.xyz")), key=lambda s: int(Path(s).stem.split("_")[1]))
        for k, t in enumerate(trajs):
            numbers, pos, _ = read_esmd(Path(t), first_only=True)[0]
            emit(f"w64_esmd_t0_{k:04d}", "esmd_t0", numbers, pos, CELL_W64,
                 {"source": f"zenodo17714130:{Path(t).name}", "step": 0, "checks": checks(numbers, pos, CELL_W64),
                  "label_plan": "s0_rks"}, bulk_parent=True)

    # (2) Zenodo 17509496 (Cheng et al. revPBE0-D3 water bank: many thermodynamic states, PIMD-like frames).
    src = sorted(glob.glob(str(args.zenodo_geometry / "frame_*.npz")))
    screen_rows, near, other = [], [], []
    for f in src:
        with np.load(f) as z:
            numbers = np.asarray(z["atomic_numbers"]).astype(np.int64)
            lat = np.asarray(z["cell_angstrom"])
            raw = np.asarray(z["positions_angstrom"])
            sfi = int(z["source_frame_index"])
        L0 = float(lat[0, 0])
        cubic = bool(np.allclose(lat, np.eye(3) * L0, atol=1e-6))
        c0 = checks(numbers, raw % L0, L0)
        screen_rows.append({"source_frame_index": sfi, "cell_angstrom": L0, "cubic": cubic, **c0})
        if not cubic or c0["hydrogens_per_oxygen"] != [2]:
            continue
        rec = (f, numbers, raw % L0, lat, L0, sfi, c0)
        (near if abs(L0 - CELL_W64) / CELL_W64 < 0.005 else other).append(rec)
    for k, (f, numbers, raw, lat, L0, sfi, c0) in enumerate(near):
        pos = rescale_to_cell(numbers, raw, lat, CELL_W64)
        emit(f"w64_zenodo_near1g_{k:04d}", "zenodo_near1g", numbers, pos, CELL_W64,
             {"source": str(f), "source_frame_index": sfi, "source_cell_angstrom": L0,
              "operation": f"COM rescale {L0:.4f}->12.42 A", "checks": checks(numbers, pos, CELL_W64),
              "label_plan": "s0_rks"}, bulk_parent=True)
    order = np.argsort([r[4] for r in other])
    pick = order[np.linspace(0, len(order) - 1, min(args.n_density, len(order))).round().astype(int)]
    for k, j in enumerate(pick):
        f, numbers, raw, lat, L0, sfi, c0 = other[j]
        emit(f"w64_zenodo_density_{k:04d}", "zenodo_density", numbers, raw, L0,
             {"source": str(f), "source_frame_index": sfi, "operation": "native cubic cell (no rescale)",
              "density_g_cm3": 64 * 18.01528 / 0.6022140857 / L0**3, "checks": c0, "label_plan": "s0_rks"})
    source_screen = {"frames": len(src), "cubic_two_h_per_o": len(near) + len(other), "near_1g_cm3": len(near),
                     "criteria": "near: cubic, |L-12.42|/12.42 < 0.5 %, 2 H per O"}
    (args.out_root / "source_screen_zenodo17509496.json").parent.mkdir(parents=True, exist_ok=True)
    (args.out_root / "source_screen_zenodo17509496.json").write_text(json.dumps(screen_rows, default=float))

    kinds = ["thermal", "hbond_defect", "compressed_oo", "proton_shared", "ion_pair", "oh_stretch"]
    for kind, count in zip(kinds, args.n_per_class):
        for k in range(count):
            numbers, pos, parent = bulk[int(rng.integers(len(bulk)))]
            new, info = perturb(kind, numbers, pos, CELL_W64, rng)
            gid = f"w64_{kind}_{k:04d}"
            meta = {"id": gid, "class": kind, "cell_angstrom": CELL_W64, "parent": parent, "operation": info,
                    "label_plan": "s0_rks"}
            sha = _save(args.out_root / "w64" / kind / f"{gid}.npz", numbers, new, CELL_W64, meta)
            rows.append({**meta, "path": f"w64/{kind}/{gid}.npz", "positions_sha256": sha})

    planned = []
    if trajs:
        picks = []
        for t in trajs:
            frames = read_esmd(Path(t))
            nfr = len(frames)
            for frac in (0.05, 0.25, 0.5, 1.0):
                picks.append((t, min(nfr - 1, int(frac * (nfr - 1))), nfr))
        sel = rng.choice(len(picks), size=min(args.n_esmd, len(picks)), replace=False)
        cache = {}
        for k, j in enumerate(sorted(sel)):
            t, step, nfr = picks[j]
            frames = cache.setdefault(t, read_esmd(Path(t)))
            numbers, pos, center = frames[step]
            gid = f"w64_esmd_s0_{k:04d}"
            meta = {"id": gid, "class": "esmd_s0", "cell_angstrom": CELL_W64, "source": f"zenodo17714130:{Path(t).name}",
                    "step": step, "time_fs": 0.5 * step, "n_steps": nfr,
                    "electron_center_angstrom": None if center is None else center.tolist(),
                    "checks": _raw_checks(numbers, pos, CELL_W64, {}), "label_plan": "s0_rks(+planned roks_s1, uks)"}
            sha = _save(args.out_root / "w64" / "esmd_s0" / f"{gid}.npz", numbers, pos, CELL_W64, meta)
            rows.append({**meta, "path": f"w64/esmd_s0/{gid}.npz", "positions_sha256": sha})
        for t in trajs:
            planned.append({"set": "w64_s1_roks_and_triplet", "source": f"zenodo17714130:{Path(t).name}",
                            "frames": "every 10 fs along the trajectory incl. crossing", "label_plan": "roks_s1+t1"})
    for k in range(0, len(bulk), 4):
        planned.append({"set": "w64_anion_doublet", "parent": bulk[k][2], "charge": -1, "spin": 1,
                        "label_plan": "uks_doublet (vertical attachment), then anion-surface MD frames"})

    from ase.io import read

    w16 = read(args.w16_xyz, index=":")
    order = [i for i, a in enumerate(w16) if a.info.get("configuration_class") == "core-liquid"]
    for k, i in enumerate(order[: args.n_w16_bulk]):
        a = w16[i]
        numbers = a.get_atomic_numbers().astype(np.int64)
        L = float(a.cell[0, 0])
        pos = a.get_positions() % L
        gid = f"w16_bulk_{k:04d}"
        meta = {"id": gid, "class": "bulk", "cell_angstrom": L, "source": a.info.get("source"),
                "checks": checks(numbers, pos, L), "label_plan": "s0_rks (pilot)"}
        sha = _save(args.out_root / "w16" / "bulk" / f"{gid}.npz", numbers, pos, L, meta)
        rows.append({**meta, "path": f"w16/bulk/{gid}.npz", "positions_sha256": sha})
    for k in range(args.n_w16_defect):
        a = w16[order[int(rng.integers(len(order)))]]
        numbers = a.get_atomic_numbers().astype(np.int64)
        L = float(a.cell[0, 0])
        kind = kinds[1 + k % 5]
        new, info = perturb(kind, numbers, a.get_positions() % L, L, rng)
        gid = f"w16_{kind}_{k:04d}"
        meta = {"id": gid, "class": kind, "cell_angstrom": L, "source": a.info.get("source"), "operation": info,
                "label_plan": "s0_rks (pilot)"}
        sha = _save(args.out_root / "w16" / kind / f"{gid}.npz", numbers, new, L, meta)
        rows.append({**meta, "path": f"w16/{kind}/{gid}.npz", "positions_sha256": sha})

    manifest = {"schema": "hydrated-electron-geometry-manifest-v1", "seed": args.seed, "root": str(args.out_root),
                "cell_w64_angstrom": CELL_W64, "limits": LIMITS, "source_screen": source_screen,
                "count": len(rows), "records": rows,
                "planned_not_labelled": planned}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=1, default=float))
    import collections

    print(json.dumps(collections.Counter(r["id"].rsplit("_", 1)[0] for r in rows), indent=1))


if __name__ == "__main__":
    main()
