#!/usr/bin/env python3
"""Assign the cached teacher TDA roots (scripts/benchmark_quest_fidelity.py) to QUEST states (CPU only).

For every molecule with a teacher cache (wB97X-D/def2-SVPD TDA: roots, amplitudes, MO coefficients, AO overlap):

1. Point group from PySCF (`symm.geom.detect_symm`); the symmetry operations are built in the QUEST file frame
   (all QUEST geometries have their symmetry elements on the coordinate axes; C3v/D3h/D6h/linear axes from PySCF),
   so that C2v B1/B2 and D2h B1/B2/B3 labels follow the frame in which QUEST reports them.
2. Characters of every root (degenerate clusters summed) from the MO representation of each operation,
   U_g = C^T M_g C with M_g[mu, nu] = int chi_mu(r) chi_nu(g^-1 r) dr on a Becke grid, and
   chi_X(g) = sum X_jb (U_o)_ji (U_v)_ba X_ia; the irreducible representation is the best-fitting row of the
   character table (degenerate E/Pi/Delta pairs as one state).
3. Character of each root: oscillator strength (length gauge), hole/particle spatial extents
   sqrt(<r^2> - <r>^2) from the TDA hole/particle density matrices (Rydberg indicator), dominant H-i -> L+a pair.
4. QUEST states (fluorescence [F] states and genuine doubles excluded) are assigned within each irrep by energy
   order (the teacher's lowest 10 roots are complete in every irrep up to its highest root, so the k-th QUEST state
   of an irrep is the k-th teacher root of that irrep; QUEST states beyond are "outside").  Flags: R/V character
   mismatch, bright/dark mismatch, near-degenerate QUEST states of the same irrep, |teacher - TBE| > 1 eV.
5. Model roots map to teacher roots through rows.jsonl's overlap matching.

Usage: assign_quest_states.py <manifest.json> <fidelity dir (teacher/ and rows.jsonl)> <output.json>
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
BOHR_ANG = 0.529177210903
ELEMENT = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}
PHI = 1.0   # rotation angle (rad) for the C_inf operation of linear molecules

# Character tables restricted to the operations evaluated (traces for degenerate irreps).
TABLES = {
    "C1": (("E",), {"A": (1,)}),
    "Cs": (("sigma",), {"A'": (1,), "A''": (-1,)}),
    "C2": (("C2",), {"A": (1,), "B": (-1,)}),
    "C2v": (("C2z", "sxz", "syz"), {"A1": (1, 1, 1), "A2": (1, -1, -1), "B1": (-1, 1, -1), "B2": (-1, -1, 1)}),
    "C2h": (("C2", "i", "sh"), {"Ag": (1, 1, 1), "Bg": (-1, 1, -1), "Au": (1, -1, -1), "Bu": (-1, -1, 1)}),
    "D2h": (("C2z", "C2y", "C2x", "i"), {"Ag": (1, 1, 1, 1), "B1g": (1, -1, -1, 1), "B2g": (-1, 1, -1, 1),
                                         "B3g": (-1, -1, 1, 1), "Au": (1, 1, 1, -1), "B1u": (1, -1, -1, -1),
                                         "B2u": (-1, 1, -1, -1), "B3u": (-1, -1, 1, -1)}),
    "C3v": (("C3", "sv"), {"A1": (1, 1), "A2": (1, -1), "E": (-1, 0)}),
    "D3h": (("C3", "C2", "sh"), {"A1'": (1, 1, 1), "A2'": (1, -1, 1), "E'": (-1, 0, 2),
                                 "A1''": (1, 1, -1), "A2''": (1, -1, -1), "E''": (-1, 0, -2)}),
    # D6h: C2' through atoms (Herzberg/benzene convention, B2u = Lb)
    "D6h": (("C2", "C3", "C2p", "i"), {
        "A1g": (1, 1, 1, 1), "A2g": (1, 1, -1, 1), "B1g": (-1, 1, 1, 1), "B2g": (-1, 1, -1, 1),
        "E1g": (-2, -1, 0, 2), "E2g": (2, -1, 0, 2), "A1u": (1, 1, 1, -1), "A2u": (1, 1, -1, -1),
        "B1u": (-1, 1, 1, -1), "B2u": (-1, 1, -1, -1), "E1u": (-2, -1, 0, -2), "E2u": (2, -1, 0, -2)}),
    "Coov": (("Cphi", "sv"), {"Sigma+": (1, 1), "Sigma-": (1, -1), "Pi": (2 * np.cos(PHI), 0),
                              "Delta": (2 * np.cos(2 * PHI), 0), "Phi": (2 * np.cos(3 * PHI), 0)}),
}
TABLES["Dooh"] = (("Cphi", "sv", "i"), {k + p: v + (s * (1 if len(v) and abs(v[0]) == 1 else 2),)
                                       for k, v in TABLES["Coov"][1].items() for p, s in (("g", 1), ("u", -1))})


def dimension(group, irrep):
    return 1 if group in ("C1", "Cs", "C2", "C2v", "C2h", "D2h") or irrep.startswith(("A", "B", "Sigma")) else 2


def parse_label(label, group):
    """QUEST state label -> irrep name of TABLES[group] (None for [F] states)."""
    s = label.strip()
    if "[F]" in s:
        return None
    s = re.sub(r"^\^\s*[13]\s*", "", s).replace("{", "").replace("}", "").replace(" ", "").replace("^", "")
    s = s.replace("\\", "")
    if group in ("Coov", "Dooh"):
        m = re.match(r"(Sigma|Pi|Delta|Phi)(_[gu])?([+-])?", s)
        name = m.group(1) + (m.group(3) or "")
        return name + (m.group(2)[1] if m.group(2) else "")
    s = s.replace("_", "")
    return s


def rotation(axis, angle):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def reflection(normal):
    n = normal / np.linalg.norm(normal)
    return np.eye(3) - 2 * np.outer(n, n)


def holds(R, q, z, tol=2e-3):
    t = q @ R.T
    for zi, ti in zip(z, t):
        d = np.linalg.norm(q - ti, axis=1)
        j = int(np.argmin(d))
        if d[j] > tol or z[j] != zi:
            return False
    return True


def operations(numbers, pos_ang):
    """(group, center (Angstrom), {op name: 3x3}) in the QUEST file frame."""
    from pyscf.symm import geom
    pos = np.asarray(pos_ang, float)
    z = np.asarray(numbers, float)
    group, _, axes = geom.detect_symm([(ELEMENT[int(n)], p) for n, p in zip(numbers, pos)])
    c = (z[:, None] * pos).sum(0) / z.sum()
    q = pos - c
    ex, ey, ez = np.eye(3)
    ops = {}
    if group == "Cs":
        ops["sigma"] = next(reflection(n) for n in (ez, ey, ex) if holds(reflection(n), q, z))
    elif group == "C2":
        ops["C2"] = next(rotation(a, np.pi) for a in (ez, ey, ex) if holds(rotation(a, np.pi), q, z))
    elif group == "C2v":
        ops.update(C2z=rotation(ez, np.pi), sxz=reflection(ey), syz=reflection(ex))
    elif group == "C2h":
        a = next(a for a in (ez, ey, ex) if holds(rotation(a, np.pi), q, z))
        ops.update(C2=rotation(a, np.pi), i=-np.eye(3), sh=reflection(a))
    elif group == "D2h":
        ops.update(C2z=rotation(ez, np.pi), C2y=rotation(ey, np.pi), C2x=rotation(ex, np.pi), i=-np.eye(3))
    elif group in ("C3v", "D3h", "D6h"):
        main = axes[2]
        n = 3 if group != "D6h" else 6
        ops["C3"] = rotation(main, 2 * np.pi / 3)
        perp = [v - (v @ main) * main for v in q]
        if group == "C3v":
            ops["sv"] = next(reflection(np.cross(main, v)) for v in perp
                             if np.linalg.norm(v) > 1e-3 and holds(reflection(np.cross(main, v)), q, z))
        else:
            ops["sh"] = reflection(main)
            c2 = next(rotation(v, np.pi) for v, zz in zip(perp, z)
                      if np.linalg.norm(v) > 1e-3 and zz > 1 and holds(rotation(v, np.pi), q, z))
            if group == "D3h":
                ops["C2"] = c2
            else:
                ops.update(C2=rotation(main, np.pi), C2p=c2, i=-np.eye(3))
        del n
    elif group in ("Coov", "Dooh"):
        main = axes[2]
        other = np.cross(main, ex if abs(main @ ex) < 0.9 else ey)
        ops.update(Cphi=rotation(main, PHI), sv=reflection(other))
        if group == "Dooh":
            ops["i"] = -np.eye(3)
    elif group != "C1":
        raise ValueError("unsupported point group " + group)
    for name, R in ops.items():
        if name != "Cphi" and not holds(R, q, z):
            raise ValueError(f"{name} is not a symmetry operation in the file frame ({group})")
    return group, c, ops


def ao_representations(mol, center_bohr, ops, level=3, block=20000):
    """M_g[mu, nu] = int chi_mu(r) chi_nu(g^-1 r) dr for every operation (and the overlap as a check)."""
    from pyscf.dft import gen_grid
    grids = gen_grid.Grids(mol)
    grids.level = level
    grids.build(with_non0tab=False)
    nao = mol.nao
    out = {k: np.zeros((nao, nao)) for k in ops}
    s = np.zeros((nao, nao))
    for p0 in range(0, len(grids.weights), block):
        r = grids.coords[p0:p0 + block]
        w = grids.weights[p0:p0 + block]
        ao = mol.eval_gto("GTOval_sph", r)
        wao = ao * w[:, None]
        s += wao.T @ ao
        for k, R in ops.items():
            back = center_bohr + (r - center_bohr) @ R       # g^-1 r = c + R^T (r - c)  (rows: (r-c) @ R)
            out[k] += wao.T @ mol.eval_gto("GTOval_sph", back)
    return out, s


BASE_BASIS = {"def2-svpd": "def2-svp", "def2-tzvpd": "def2-tzvp", "def2-qzvppd": "def2-qzvpp",
              "aug-cc-pvdz": "cc-pvdz", "aug-cc-pvtz": "cc-pvtz", "d-aug-cc-pvtz": "cc-pvtz"}


def diffuse_aos(mol, basis="def2-svpd"):
    """AOs of the diffuse augmentation (shells of ``basis`` absent from its parent basis, e.g. def2-SVP)."""
    from pyscf import gto
    svp = {}
    mask = np.zeros(mol.nao, bool)
    loc = mol.ao_loc_nr()
    for b in range(mol.nbas):
        el = mol.atom_pure_symbol(mol.bas_atom(b))
        if el not in svp:
            svp[el] = {(sh[0], round(p[0], 4)) for sh in gto.basis.load(BASE_BASIS[basis], el) for p in sh[1:]}
        exps = mol.bas_exp(b)
        if len(exps) == 1 and (int(mol.bas_angular(b)), round(float(exps[0]), 4)) not in svp[el]:
            mask[loc[b]:loc[b + 1]] = True
    return mask


def characterize(numbers, pos_ang, teacher, cluster_ev=2e-3, basis="def2-svpd"):
    from pyscf import gto
    group, center_ang, ops = operations(numbers, pos_ang)
    mol = gto.M(atom=[(int(zz), tuple(p / BOHR_ANG)) for zz, p in zip(numbers, np.asarray(pos_ang))], unit="Bohr",
                basis=basis, verbose=0)
    s_cache = np.asarray(teacher["overlap"])
    s_ref = mol.intor("int1e_ovlp")
    if not np.allclose(s_cache, s_ref, atol=1e-8):
        raise ValueError("AO basis differs from the teacher cache")
    co, cv = np.asarray(teacher["occupied"]), np.asarray(teacher["virtual"])
    c = np.hstack([co, cv])
    nocc = co.shape[1]
    center = center_ang / BOHR_ANG
    reps, s_grid = ao_representations(mol, center, ops)
    grid_error = float(np.abs(s_grid - s_ref).max())
    u = {k: c.T @ m @ c for k, m in reps.items()}
    leak = max([float(np.abs(v[:nocc, nocc:]).max()) for v in u.values()] + [0.0])
    x = np.asarray(teacher["amplitudes"], float)
    x = x / np.linalg.norm(x.reshape(len(x), -1), axis=1)[:, None, None]
    e = np.asarray(teacher["roots_ev"], float)
    names, table = TABLES[group]
    chars = np.array([[np.einsum("jb,ji,ba,ia->", xk, u[op][:nocc, :nocc], u[op][nocc:, nocc:], xk) for op in names]
                      for xk in x]) if group != "C1" else np.ones((len(x), 1))
    # degenerate clusters (consecutive roots within cluster_ev)
    clusters, cur = [], [0]
    for k in range(1, len(e)):
        if e[k] - e[cur[-1]] < cluster_ev:
            cur.append(k)
        else:
            clusters.append(cur); cur = [k]
    clusters.append(cur)
    with mol.with_common_orig(center):
        r1 = mol.intor("int1e_r")
        r2 = mol.intor("int1e_r2")
    diffuse = diffuse_aos(mol, basis)
    sd = s_ref[:, diffuse]
    pop_v = np.einsum("ma,mn,nb->ab", cv[diffuse], sd.T, cv)   # (C_v^T)_diff (S C_v)_diff, Mulliken on diffuse AOs
    pop_v = 0.5 * (pop_v + pop_v.T)
    pop_o = np.einsum("mi,mn,nj->ij", co[diffuse], sd.T, co)
    pop_o = 0.5 * (pop_o + pop_o.T)
    r1o, r1v, r1ov = (np.einsum("xpq,pi,qj->xij", r1, a, b) for a, b in ((co, co), (cv, cv), (co, cv)))
    r2o, r2v = (a.T @ r2 @ a for a in (co, cv))
    roots = []
    for cl in clusters:
        trace = chars[cl].sum(0)
        best = None
        irreps = list(table)
        candidates = [(i,) for i in irreps if dimension(group, i) == len(cl)]
        if len(cl) == 2:
            candidates += [(i, j) for a, i in enumerate(irreps) for j in irreps[a:]
                           if dimension(group, i) == dimension(group, j) == 1]
        if len(cl) > 2:   # rare accidental clusters: greedy per root
            candidates = []
        for cand in candidates:
            fit = float(np.abs(trace - np.sum([table[i] for i in cand], axis=0)).max())
            if best is None or fit < best[1]:
                best = (cand, fit)
        if best is None or len(best[0]) > 1 or len(cl) > 2:   # split into individual roots
            groups_ = [[k] for k in cl]
        else:
            groups_ = [cl]
        for g in groups_:
            tr = chars[g].sum(0)
            cands = [i for i in irreps if dimension(group, i) == len(g)]
            fits = {i: float(np.abs(tr - np.asarray(table[i])).max()) for i in cands}
            irrep = min(fits, key=fits.get) if fits else None
            if irrep is not None and fits[irrep] > 0.3:   # e.g. half of a degenerate pair cut off at the last root
                irrep = None
            info = dict(roots=[int(k) for k in g], energy_ev=float(np.mean(e[g])), irrep=irrep,
                        char_fit=min(fits.values()) if fits else float("nan"),
                        characters=[float(v) for v in tr])
            f, sh, sp, dom, ph, pp = 0.0, [], [], [], [], []
            for k in g:
                xk = x[k]
                mu = np.sqrt(2) * np.einsum("xia,ia->x", r1ov, xk)
                f += 2 / 3 * (e[k] / HA_EV) * float(mu @ mu)
                dh, dp = xk @ xk.T, xk.T @ xk
                for d, r1m, r2m, acc in ((dh, r1o, r2o, sh), (dp, r1v, r2v, sp)):
                    mean = np.einsum("ij,xij->x", d, r1m)
                    acc.append(float(np.sqrt(max(np.einsum("ij,ij->", d, r2m) - mean @ mean, 0))) * BOHR_ANG)
                ph.append(float(np.einsum("ij,ij->", dh, pop_o)))
                pp.append(float(np.einsum("ab,ab->", dp, pop_v)))
                i, a = np.unravel_index(np.argmax(np.abs(xk)), xk.shape)
                dom.append(dict(hole=f"H-{nocc - 1 - i}" if nocc - 1 - i else "H",
                                particle=f"L+{a}" if a else "L", weight=float(xk[i, a] ** 2)))
            info.update(f=f, hole_extent_ang=float(np.mean(sh)), particle_extent_ang=float(np.mean(sp)),
                        hole_diffuse=float(np.mean(ph)), particle_diffuse=float(np.mean(pp)),
                        dominant=dom[0])
            roots.append(info)
    # ground-state valence extent for the Rydberg indicator
    dm = 2 * co @ co.T
    with mol.with_common_orig(center):
        mean = np.einsum("ij,xji->x", dm, r1) / (2 * nocc)
        gs_extent = float(np.sqrt(np.einsum("ij,ji->", dm, r2) / (2 * nocc) - mean @ mean)) * BOHR_ANG
    return dict(group=group, grid_overlap_error=grid_error, occ_virt_leak=leak, ground_extent_ang=gs_extent,
                ground_diffuse=float(np.trace(pop_o) / nocc),
                nocc=nocc, nroots=len(e), roots=roots)


AXIS_B = {"z": "1", "y": "2", "x": "3"}


def relabelings(group):
    """Candidate maps file-frame irrep -> QUEST-label irrep (QUEST labels do not always follow the file axes)."""
    irreps = list(TABLES[group][1])
    if group == "C2v":
        return {"file axes": {i: i for i in irreps}, "x<->y": {"A1": "A1", "A2": "A2", "B1": "B2", "B2": "B1"}}
    if group == "D2h":
        import itertools
        out = {}
        for perm in itertools.permutations("xyz"):
            p = dict(zip("xyz", perm))
            name = "file axes" if perm == tuple("xyz") else "label (x,y,z) = file (%s)" % ",".join(
                next(f for f in "xyz" if p[f] == a) for a in "xyz")
            out[name] = {i: (i if i[0] == "A" else "B" + AXIS_B[p[{v: k for k, v in AXIS_B.items()}[i[1]]]] + i[2])
                         for i in irreps}
        return out
    return {"file axes": {i: i for i in irreps}}


def plane_character(group, file_irrep, plane):
    """Character of a file-frame irrep under the reflection through the molecular plane ('xy', 'xz' or 'yz')."""
    names, table = TABLES[group]
    ch = dict(zip(names, table[file_irrep]))
    if group == "C2v":
        return ch.get({"xz": "sxz", "yz": "syz"}.get(plane, ""), None)
    if group == "D2h":
        return ch["i"] * ch[{"xy": "C2z", "xz": "C2y", "yz": "C2x"}[plane]]
    return None


def molecular_plane(numbers, pos_ang):
    pos = np.asarray(pos_ang, float)
    z = np.asarray(numbers, float)
    q = pos - (z[:, None] * pos).sum(0) / z.sum()
    counts = {"yz": int(np.sum(np.abs(q[:, 0]) < 1e-3)), "xz": int(np.sum(np.abs(q[:, 1]) < 1e-3)),
              "xy": int(np.sum(np.abs(q[:, 2]) < 1e-3))}
    plane = max(counts, key=counts.get)
    ordered = sorted(counts.values(), reverse=True)
    if ordered[0] < len(z) and ordered[0] == ordered[1]:
        return None, False      # e.g. diazirine: C,N,N and C,H,H planes; the pi plane is not decided by counting
    return plane, counts[plane] == len(z)


F_TABLE = {}            # (molecule, TBE) -> oscillator strength from --f-table (e.g. Knysh 2024 LR-CCSD/AVTZ)


def normalize_name(name):
    name = re.sub(r"_\d+$", "", name.lower())
    name = re.sub(r"[^a-z]", "", name)
    return {"napthoquinone": "naphthoquinone"}.get(name, name)


def load_f_table(path):
    """Chromo-Summ (Knysh et al. 2024, tsv export): molecule, state, S/T, ..., f [LR-CCSD/AVTZ], TBE/AVTZ."""
    rows = [line.rstrip("\n").split("\t") for line in open(path)]
    header = next(r for r in rows if "Molecule" in r and "TBE/AVTZ" in r)
    im, i_f, it, isp = (header.index("Molecule"), next(i for i, h in enumerate(header) if h.startswith("f [")),
                        header.index("TBE/AVTZ"), header.index("S/T"))
    out, molecule = {}, None
    for r in rows[rows.index(header) + 1:]:
        if len(r) <= max(im, i_f, it):
            continue
        molecule = r[im].strip() or molecule
        try:
            if r[isp].strip() == "1" and r[i_f].strip():
                out[(normalize_name(molecule), round(float(r[it]), 2))] = float(r[i_f])
        except ValueError:
            pass
    return out


RYDBERG_DIFFUSE = 0.5   # particle population on the diffuse augmentation AOs (valence <~0.3, Rydberg >~0.7)


def rydberg_like(root):
    return root["particle_diffuse"] >= RYDBERG_DIFFUSE


def assign(entry, analysis, model_row, relabel=None, mode="character"):
    """mode: "order" (symmetry + energy order) or "character" (symmetry + V/R character, energy order within each)."""
    group = analysis["group"]
    relabel = relabel or {i: i for i in TABLES[group][1]}
    roots = [dict(r, irrep=relabel.get(r["irrep"]) if r["irrep"] else None) for r in analysis["roots"]]
    teacher_max = max(r["energy_ev"] for r in roots)
    model_of = {}
    if model_row and "matched" in model_row:
        model_roots = np.asarray(model_row["model_roots_ev"])
        for m in model_row["matched"]:
            model_of[m["teacher"]] = (float(model_roots[m["model"]]), m["overlap"])
    by_irrep = {}
    for r in sorted(roots, key=lambda r: r["energy_ev"]):
        by_irrep.setdefault(r["irrep"], []).append(r)
    states = []
    quest_by_irrep = {}
    for s in entry["states"]:
        label = parse_label(s["state"], group)
        if label is not None and label.startswith("3"):   # QUEST typo: tetrazine ^3B_{3u} entry with Spin = 1
            label = label[1:]
        f_cc3 = s["f"] if isinstance(s["f"], (int, float)) else None     # 'n.d.' -> None
        if f_cc3 is None and F_TABLE:
            f_cc3 = F_TABLE.get((normalize_name(entry["id"]), round(float(s["tbe"]), 2)))
        row = dict(state=s["state"].strip(), irrep=label, tbe=s["tbe"], nature=s["nature"], type=s["type"],
                   safe=s["safe"], special=s["special"], t1=s["t1"], f_cc3=f_cc3, subset=s["subset"],
                   tddft=s["tddft"])
        if label is None:
            row["status"] = "excluded: fluorescence ([F]) state at an excited-state geometry"
        elif s["special"] == "GD":
            row["status"] = "excluded: genuine double excitation"
        elif label not in TABLES[group][1]:
            row["status"] = f"excluded: label {label} not an irrep of {group}"
        else:
            quest_by_irrep.setdefault(label, []).append(row)
        states.append(row)
    for irrep, rows in quest_by_irrep.items():
        rows.sort(key=lambda r: r["tbe"])
        available = by_irrep.get(irrep, [])
        if mode == "order":          # k-th QUEST state of the irrep <-> k-th teacher root of the irrep
            pairs = {id(row): (available[k] if k < len(available) else None) for k, row in enumerate(rows)}
        else:                        # "character": V <-> valence-like, R <-> Rydberg-like roots, each in order
            pairs, used = {}, set()
            for nature, rydberg in (("V", False), ("R", True)):
                pool = [t for t in available if rydberg_like(t) == rydberg]
                for row, t in zip([r for r in rows if r["nature"] == nature], pool):
                    pairs[id(row)] = t; used.add(id(t))
            rest = [t for t in available if id(t) not in used]
            for row in rows:                            # mixed (M) states: lowest remaining roots, in order
                if id(row) not in pairs and row["nature"] not in ("V", "R") and rest:
                    t = rest.pop(0); pairs[id(row)] = t; used.add(id(t))
        for k, row in enumerate(rows):
            flags = []
            if (k + 1 < len(rows) and rows[k + 1]["tbe"] - row["tbe"] < 0.25) or (
                    k > 0 and row["tbe"] - rows[k - 1]["tbe"] < 0.25):
                flags.append("near-degenerate QUEST states of this irrep (<0.25 eV)")
            t = pairs.get(id(row))
            if t is None:
                row["status"] = "outside"
                pool, kind = available, ""
                if mode == "character" and row["nature"] in ("V", "R"):
                    kind = " Rydberg-like" if row["nature"] == "R" else " valence-like"
                    pool = [x for x in available if rydberg_like(x) == (row["nature"] == "R")]
                row["outside_note"] = f"teacher has {len(pool)}{kind} {irrep} root(s) up to {teacher_max:.2f} eV"
                row["flags"] = flags
                continue
            row.update(status="assigned", order_in_irrep=available.index(t), teacher_roots=t["roots"],
                       teacher_ev=t["energy_ev"], teacher_f=t["f"], hole_extent_ang=t["hole_extent_ang"],
                       particle_extent_ang=t["particle_extent_ang"], particle_diffuse=t["particle_diffuse"],
                       dominant=t["dominant"], char_fit=t["char_fit"])
            ryd = rydberg_like(t)
            row["teacher_rydberg_like"] = bool(ryd)
            if row["nature"] == "R" and not ryd:
                flags.append("QUEST Rydberg, teacher root valence-like")
            if row["nature"] == "V" and ryd:
                flags.append("QUEST valence, teacher root Rydberg-like")
            if row["f_cc3"] is not None and row["f_cc3"] > 0.05 and t["f"] < 0.1 * row["f_cc3"]:
                flags.append("QUEST bright, teacher root dark")
            if row["f_cc3"] is not None and row["f_cc3"] < 0.005 and t["f"] > 0.05:
                flags.append("QUEST dark, teacher root bright")
            if abs(t["energy_ev"] - row["tbe"]) > 1.0:
                flags.append("|teacher - TBE| > 1 eV")
            if t["char_fit"] > 0.2:
                flags.append("poor character fit")
            got = [model_of.get(j) for j in t["roots"]]
            if got and all(g is not None for g in got):
                row["model_ev"] = float(np.mean([g[0] for g in got]))
                row["model_overlap"] = float(min(g[1] for g in got))
                if row["model_overlap"] < 0.9:
                    flags.append("model-teacher overlap < 0.9")
            row["flags"] = sorted(set(flags))
    return states


FIXED_CONVENTION = {}    # molecule -> convention name (--convention-from: e.g. the singlet assignment for triplets)


def choose_convention(entry, analysis, model_row):
    """Pick the file->label irrep map: QUEST ppi (npi) states must be symmetric (antisymmetric) under the
    molecular plane; the remaining freedom (in-plane axes of D2h, non-planar C2v) by energy agreement."""
    group = analysis["group"]
    candidates = relabelings(group)
    if entry["id"] in FIXED_CONVENTION and FIXED_CONVENTION[entry["id"]] in candidates:
        name = FIXED_CONVENTION[entry["id"]]
        return candidates[name], dict(chosen=name, fixed=True)
    plane, planar = molecular_plane(entry["numbers"], entry["positions_ang"])
    scored = []
    for name, relabel in candidates.items():
        inverse = {v: k for k, v in relabel.items()}
        states = assign(entry, analysis, model_row, relabel, mode="order")
        violations = 0
        for st in states:
            if st["irrep"] in inverse and st["type"] in ("ppi", "npi") and group in ("C2v", "D2h") and plane:
                ch = plane_character(group, inverse[st["irrep"]], plane)
                if ch is not None and ch != (1 if st["type"] == "ppi" else -1):
                    violations += 1
        assigned = [st for st in states if st.get("status") == "assigned"]
        teacher_max = max(r["energy_ev"] for r in analysis["roots"])
        missing = sum(1 for st in states if st.get("status") == "outside" and st["tbe"] < teacher_max - 0.5)
        energy = float(np.mean([min(abs(st["teacher_ev"] - st["tbe"]), 2.0) for st in assigned])) if assigned else 2.0
        bright = [abs(np.log10((st["teacher_f"] + 0.01) / (st["f_cc3"] + 0.01))) for st in assigned
                  if st["f_cc3"] is not None]
        brightness = float(np.mean(bright)) if bright else 0.0
        scored.append(dict(name=name, violations=violations, energy=energy, missing=missing, brightness=brightness,
                           score=10 * violations + energy + 0.5 * brightness + 2.0 * missing / max(len(states), 1)))
    scored.sort(key=lambda d: d["score"])
    best = scored[0]
    return candidates[best["name"]], dict(chosen=best["name"], plane=plane, planar=planar, candidates=scored)


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("fidelity", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("molecules", nargs="?", default="", help="comma-separated ids (default: all cached teachers)")
    p.add_argument("--analysis", type=Path, action="append",
                   help="analysis caches (default <output>.analysis.json); the first one is written")
    p.add_argument("--no-compute", action="store_true", help="assign only the molecules already analysed")
    p.add_argument("--f-table", type=Path, help="oscillator strengths for QUEST states without f (Chromo-Summ tsv)")
    p.add_argument("--convention-from", type=Path, help="an assignment json whose per-molecule label conventions are "
                   "reused (triplets: the singlet assignment; triplet states carry no oscillator strengths)")
    a = p.parse_args()
    if a.convention_from:
        for m in json.loads(a.convention_from.read_text()):
            FIXED_CONVENTION[m["id"]] = m["convention"]["chosen"]
    if a.f_table:
        F_TABLE.update(load_f_table(a.f_table))
        print(len(F_TABLE), "oscillator strengths from", a.f_table)
    fidelity, output = a.fidelity, a.output
    manifest = json.loads(a.manifest.read_text())
    if a.molecules:
        manifest = [m for m in manifest if m["id"] in a.molecules.split(",")]
    model_rows = {}
    if (fidelity / "rows.jsonl").exists():
        for line in open(fidelity / "rows.jsonl"):
            r = json.loads(line)
            model_rows[r["id"]] = r
    caches = a.analysis or [output.with_suffix(".analysis.json")]
    cache_path = caches[0]
    analyses = {}
    for c in reversed(caches):
        if c.exists():
            analyses.update(json.loads(c.read_text()))
    out = []
    for entry in manifest:
        cache = fidelity / "teacher" / f"{entry['id']}.npz"
        if not cache.exists():
            continue
        if entry["id"] not in analyses and a.no_compute:
            continue
        if entry["id"] not in analyses:
            analyses[entry["id"]] = characterize(entry["numbers"], entry["positions_ang"], dict(np.load(cache)))
            cache_path.write_text(json.dumps(analyses))
            done = analyses[entry["id"]]      # (not `a`: that is the argument namespace)
            print(f"{entry['id']:30s} {done['group']:5s} grid {done['grid_overlap_error']:.1e} "
                  f"leak {done['occ_virt_leak']:.1e} "
                  + " ".join(f"{r['irrep']}:{r['energy_ev']:.2f}" for r in done["roots"]), flush=True)
        analysis = analyses[entry["id"]]
        relabel, convention = choose_convention(entry, analysis, model_rows.get(entry["id"]))
        states = assign(entry, analysis, model_rows.get(entry["id"]), relabel, mode="character")
        states_order = assign(entry, analysis, model_rows.get(entry["id"]), relabel, mode="order")
        out.append(dict(id=entry["id"], atoms=len(entry["numbers"]), heavy_atoms=sum(z > 1 for z in entry["numbers"]),
                        group=analysis["group"], convention=convention,
                        teacher_roots=[dict(r, label_irrep=relabel.get(r["irrep"]) if r["irrep"] else None)
                                       for r in analysis["roots"]],
                        ground_extent_ang=analysis["ground_extent_ang"],
                        has_model=entry["id"] in model_rows and "matched" in model_rows[entry["id"]], states=states,
                        states_order=states_order))
    output.write_text(json.dumps(out, indent=1))
    print(len(out), "molecules written to", output)


if __name__ == "__main__":
    main()
