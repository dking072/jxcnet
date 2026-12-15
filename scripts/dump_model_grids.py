#!/usr/bin/env python3
"""Export the quadrature points of an organic (M1) or transition-metal (M3) checkpoint for the grid figures.

Families per component, all generated with the molecule in one canonical orientation (centroid at the origin,
best-fit plane z = 0, principal axis along x; rotation R, x_new = (x - centroid) R^T), because the grids are
laboratory-fixed:
  b97: standard (PySCF Treutler-Ahlrichs radial x Lebedev, same shells per element and directions, Becke partition),
       untrained (the architecture with zero CDF heads), trained; with --element-mean N (organic model) also element:
       the trained heads on per-element mean trunk features of N training molecules (one static grid per element, as
       the element_mean family of scripts/controls_a1_grid_errors.py; needs the QM9 bank records, QM9_DATASETS);
  k:   untrained, trained (the THC exchange chart; weights = raw chart weights x Becke partition, not the duals);
  j:   untrained, trained (the learned J grid: M1 from the runtime's J-grid checkpoint, M3 from its own checkpoint).
One npz per family: coords_ang, weights, parent (owning atom), numbers, positions_ang, points_per_atom, family,
component, rotation, centroid_ang.  The checkpoint is loaded through scripts/runtime_model.py (either family).

Usage: dump_model_grids.py CKPT --geometry FILE --name NAME --output-dir DIR [--charge Q] [--key KEY]
  FILE: an npz with numbers + positions_ang (a TM record), or a JSON {KEY: {numbers, positions_ang}} / a JSON with
  numbers + model.s0_min.positions (the ESPT method results).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

BOHR = 0.529177210903


def canonical(x):
    import numpy as np
    centroid = x.mean(0)
    c = x - centroid
    _, _, vt = np.linalg.svd(c, full_matrices=False)       # rows: principal axes, largest variance first
    r = vt.copy()
    if np.linalg.det(r) < 0:
        r[2] *= -1
    return c @ r.T, r, centroid


def read_geometry(path, key):
    import numpy as np
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=True)
        return [int(v) for v in z["numbers"]], np.asarray(z["positions_ang"], dtype=float)
    d = json.loads(path.read_text())
    if key is not None:
        d = d[key]
    if "positions_ang" in d:
        return [int(v) for v in d["numbers"]], np.asarray(d["positions_ang"], dtype=float)
    return [int(v) for v in d["numbers"]], np.asarray(d["model"]["s0_min"]["positions"], dtype=float)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--key", default=None, help="entry of a JSON geometry file")
    p.add_argument("--name", required=True)
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--angular", type=int, default=146, help="directions of the standard grid")
    p.add_argument("--element-mean", type=int, default=0,
                   help="organic model: also the B97 grid on per-element mean features of this many training molecules")
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    from scripts.runtime_model import load_runtime_model, prepare_runtime
    settings = prepare_runtime(str(a.checkpoint))          # MLES_FUNCTIONAL etc. before the runtime imports
    import numpy as np
    import torch
    from scripts.train_qm9_j_grid import j_grid
    model, settings, _ = load_runtime_model(str(a.checkpoint))
    model.set_b97_execution("dense")                        # point order shared with the untrained model
    dev = torch.device("cuda")
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    tm = settings["family"] == "tm"
    if tm:
        from scripts.train_tm_cs import build_mol as tm_mol, build_model
        cold = build_model(SimpleNamespace(**{**dict(element_shells=None, k_identity=True), **state["args"]}), dev)
        for module in cold.modules().values():
            module.requires_grad_(False)
    else:
        from scripts.controls_a1_grid_errors import cold_boundary
        from model.integrals.one_electron import build_mol
        cold = cold_boundary(state["args"], dev)
    jck = torch.load(settings["j_grid"], map_location="cpu", weights_only=False)
    jargs = jck.get("j_grid") or jck.get("args", {})
    cold_j = cold.new_j_grid_master(jargs.get("template", "b97"), jargs.get("shell_plan"))

    numbers, x0 = read_geometry(a.geometry, a.key)
    x, rot, centroid = canonical(x0)
    row = dict(numbers=numbers, positions_ang=x.tolist())
    mol = tm_mol(numbers, x, a.charge) if tm else build_mol(tuple(numbers), x / BOHR, settings["basis"])
    r = torch.as_tensor(x / BOHR, device=dev, dtype=torch.float64)
    overlap = torch.as_tensor(mol.intor("int1e_ovlp"), device=dev, dtype=torch.float64)
    ip = torch.as_tensor(mol.intor("int1e_ipovlp", comp=3), device=dev, dtype=torch.float64)
    owner = np.concatenate([[k] * (e - s) for k, (_, _, s, e) in enumerate(mol.aoslice_by_atom())])

    def parents(sizes, n):
        if sizes is None:
            return None
        sizes = np.asarray(sizes.cpu() if torch.is_tensor(sizes) else sizes).reshape(-1).astype(int)
        return np.repeat(np.arange(len(sizes)), sizes) if sizes.sum() == n else None

    def k_chart(m, shared):
        from scripts.qm9_cs_boundary import becke_partition_weights_radius as becke
        ev = m.k_points(row, r, overlap, ip, owner, shared).evaluation
        template, _, _ = m.topology(row)
        coords = ev.coordinates.double()
        w = ev.raw_weights.double() * becke(coords, r, ev.point_owners, template.a_matrix.double(),
                                            cutoff_bohr=m.config["becke_cutoff_ang"] / BOHR)
        return coords, w, ev.point_owners

    outputs = []
    with torch.no_grad():
        shared, cold_shared = model.features(row, r), cold.features(row, r)
        for family, m, feats in (("trained", model, shared), ("untrained", cold, cold_shared)):
            grid = m.b97_grid(row, r, feats)
            coords = grid.coordinates[0].double()
            outputs.append(("b97", family, coords, grid.grid_weights[0].double(),
                            parents(grid.atomic_grid_sizes, coords.shape[0])))
            outputs.append(("k", family, *k_chart(m, feats)))
        if a.element_mean and not tm:
            from scripts.controls_a1_grid_errors import element_mean_features, override_features
            from scripts.train_qm9_cs import Records
            records = Records(use_extension=False)
            means = element_mean_features(model, [records.load(c)["row"]
                                                  for c in records.available("train")[:a.element_mean]], dev)
            grid = model.b97_grid(row, r, override_features(shared, means, numbers))
            coords = grid.coordinates[0].double()
            outputs.append(("b97", "element", coords, grid.grid_weights[0].double(),
                            parents(grid.atomic_grid_sizes, coords.shape[0])))
        for family, m, master, feats in (("trained", model, model.j_grid_master, shared),
                                         ("untrained", cold, cold_j, cold_shared)):
            prepared = j_grid(m, master, row, r, feats)
            coords = prepared.coordinates[0].double()
            outputs.append(("j", family, coords, prepared.grid_weights[0].double(),
                            parents(getattr(prepared, "atomic_grid_sizes", None), coords.shape[0])))
    # standard grid: the trained grid's shells per element (the B97 plan may thin an inner shell's directions)
    from pyscf import dft
    trained = outputs[0]
    par = trained[4] if trained[4] is not None else np.zeros(0, dtype=int)
    shells = {}
    for k, z in enumerate(numbers):
        if mol.atom_pure_symbol(k) not in shells and len(par):
            shells[mol.atom_pure_symbol(k)] = int(np.ceil((par == k).sum() / a.angular))
    std = dft.gen_grid.Grids(mol)
    std.atom_grid = {sym: (n, a.angular) for sym, n in shells.items()}
    std.prune = None
    std.build(with_non0tab=False)
    outputs.append(("b97", "standard", torch.as_tensor(std.coords), torch.as_tensor(std.weights), None))

    a.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "m3" if tm else "m1"
    for component, family, coords, w, parent in outputs:
        c = coords.cpu().numpy() * BOHR
        if parent is None:                                  # nearest atom
            parent = np.argmin(np.linalg.norm(c[:, None] - x[None], axis=-1), axis=1)
        parent = np.asarray(parent.cpu() if torch.is_tensor(parent) else parent).astype(int)
        path = a.output_dir / f"{stem}_grid_{a.name}_{component}_{family}.npz"
        np.savez_compressed(path, coords_ang=c.astype(np.float32), weights=w.cpu().numpy(), parent=parent,
                            numbers=np.asarray(numbers), positions_ang=x, points_per_atom=len(c) / len(numbers),
                            family=family, component=component, rotation=rot, centroid_ang=centroid,
                            shells=json.dumps(shells) if family == "standard" else "",
                            note="grids generated with the molecule in this orientation (laboratory-fixed grids)")
        print(json.dumps(dict(file=path.name, points=len(c), points_per_atom=round(len(c) / len(numbers), 1),
                              weight_sum_bohr3=float(w.sum()))), flush=True)


if __name__ == "__main__":
    main()
