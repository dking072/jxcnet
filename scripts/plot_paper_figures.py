#!/usr/bin/env python3
"""Figures of the paper (tex/paper/main.tex): four full-width composite figures in the main text and five
single-column figures in the Methods.

    1  the method: ground-state training, the energy model and its derivatives (SCF in any occupation, excited
       states from the Hessian); one water's grid untrained and trained, learned against PySCF grids, wall time of
       S1 frames on a B200 and an RTX 5090; the semilocal, Coulomb (Gaussian-cell) and exchange (hypercontraction) terms
    2  accuracy across chemistry: QM9, QUEST, GMTKN55 (M1) and tmQM (M3)
    3  the condensed phase: liquid water and the hydrated electron (M2: the W64 cell, g(r) and IR; one MD step against
       the exact functional; S1 hole and electron densities; the crossing mechanism and S1 survival against the
       deposited runs)
    4  nonadiabatic dynamics (M1): pyrazine surface hopping, keto* population of methyl salicylate after ESIPT
    8  (Methods, one column; Fig. 5 of the paper) learned against standard grids for the transition-metal and water
       models
    fig_mlip_cost  (Methods, one column; Fig. 6) one S0 energy + force on a B200 against the number of atoms: the
       organic model against an EquiformerV3 potential with its trunk's architecture and MACE-POLAR-1-L (the frames
       of Fig. 1c)
    fig_label_controls  (Methods, one column; Fig. 7) the organic panels of Fig. 2a-c for the organic model and two
       controls trained on the labels of the sum of the learned terms only (energy, force and Fock matrix; energy
       and force)
    6  (Methods, one column; Fig. 8) basis-set transfer: the organic model, unchanged, in other AO basis sets
    7  (Methods, one column; Fig. 9) S1-relaxed proton-transfer scan of methyl salicylate
The figure keys of the command line are fig1-fig4, fig6-fig8, fig_mlip_cost and fig_label_controls.

Every panel is drawn from committed data: the `expected/` files of test-suite/ and the small extracts in
tex/paper/figures/data/ (most of them written by the `extract*` subcommands from run directories outside the
repository).  No model is run.

Usage (repository root):
    python scripts/plot_paper_figures.py all [--preview DIR]
    python scripts/plot_paper_figures.py fig3 fig8
    python scripts/plot_paper_figures.py extract
    python scripts/plot_paper_figures.py extract-apps --esmd-dir DIR
"""
from __future__ import annotations

import argparse
import os
import csv
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patches as mpatches  # noqa: E402
from matplotlib import ticker as mticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import figure_helpers as R  # noqa: E402

SUITE = ROOT / "test-suite"
REV = SUITE / "controls"
OUT = ROOT / "tex" / "paper" / "figures"
PDATA = OUT / "data"

# ------------------------------------------------------------------------------------------------ style
W = 7.0                                   # revtex two-column text width (in)
W_COL = 3.37                              # revtex column width (in): Methods figures
MODEL, TEACHER, VARIANT, EXP = "#1f6fd1", "#e8692c", "#17a589", "#1a1a1a"
REFC, LIGHT, GRIDC, INK, MUTED = "#8a8a8a", "#bdbdbd", "#ececec", "#1a1a1a", "#555555"
GREEN, RED, VIOLET, YELLOW, PINK = "#2e9e44", "#d6402f", "#6a4bc4", "#e3a21a", "#d4629b"
# Engine names as drawn.  JXC: the learned evaluation.  EXACT: the reference code of the molecular JXCNets and the
# exact periodic reference, PBEh(40)-rVV10 on the GPU4PySCF multigrid with FFT truncated-Coulomb exchange (the keys in
# the data files stay "teacher" and "exact").  CP2K_REF: CP2K at the converged settings of the dynamics reference.
JXC, EXACT, CP2K_REF = "JXCNet", "GPU4PySCF", "CP2K 900 Ry"
COMP = dict(b97="#17a589", k="#6a4bc4", j="#e3a21a")
# Figure style: closed axes boxes
# with outward ticks on the left and bottom, black tick labels, bold panel titles inside the axes with a regular
# subtitle line, units in brackets, and ball-and-stick renders of the systems.
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7.8, "axes.titlesize": 7.8, "axes.labelsize": 7.8,
    "legend.fontsize": 6.7, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "axes.linewidth": 0.7,
    "axes.edgecolor": "#1a1a1a", "xtick.color": "#1a1a1a", "ytick.color": "#1a1a1a",
    "axes.spines.top": True, "axes.spines.right": True, "xtick.top": False, "ytick.right": False,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3.0,
    "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.direction": "out",
    "ytick.direction": "out", "legend.frameon": False, "legend.handlelength": 1.5, "lines.linewidth": 1.2,
    "lines.markersize": 3.4, "pdf.fonttype": 42, "figure.dpi": 150, "axes.titlepad": 3,
    "mathtext.default": "regular"}
plt.rcParams.update(STYLE)

FS2 = 9.0                                  # the caption's \small: no figure text is smaller
CAPTION_FIGS = ("fig3", "fig4", "fig6", "fig7", "fig8", "fig_mlip_cost", "fig_label_controls")
CAPTION_RC = FIG2_RC = {"font.size": FS2, "axes.labelsize": FS2, "xtick.labelsize": FS2, "ytick.labelsize": FS2,
           "legend.fontsize": FS2, "legend.title_fontsize": FS2, "axes.titlesize": FS2}
PREVIEW = None


def letter(ax, s, dx=-0.20, dy=1.04, fig_coords=None):
    """Bold panel letter at the top left of the axes (or at figure coordinates)."""
    if fig_coords is not None:
        ax.figure.text(*fig_coords, s, fontsize=10.5, fontweight="bold", va="bottom", ha="left")
    else:
        ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")


def label(ax, text, xy=(0.04, 0.95), ha="left", va="top", size=7.4, weight="bold", color=INK, **kw):
    """Bold panel title (the reference's 'Isotropic', 'IR' labels), first letter capitalized."""
    first = text.split(" ", 1)[0].rstrip(",:;")
    if weight == "bold" and first.replace("-", "").isalpha() and first.islower():
        text = text[0].upper() + text[1:]
    return ax.text(*xy, text, transform=ax.transAxes, ha=ha, va=va, fontsize=size, fontweight=weight, color=color,
                   zorder=8, **kw)


def title(ax, main, sub=None, loc="ul", size=7.2, sub_size=6.3, inset=(0.035, 0.955), box=False, color=INK,
          x_above=0.0):
    """Panel title in the reference style: bold `main` inside the axes at corner `loc` ('ul', 'ur', 'll', 'lr'),
    with an optional regular-weight `sub` line beneath it; loc='above' puts it above the axes, `sub` on the same
    line after the bold part."""
    bb = dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85) if box else None
    if loc == "above":
        t = ax.text(x_above, 1.03, main, transform=ax.transAxes, ha="left", va="bottom", fontsize=size,
                    fontweight="bold", color=color, zorder=8)
        if sub:
            ax.annotate(sub, xy=(1, 0), xycoords=t, xytext=(3.5, 0), textcoords="offset points", ha="left",
                        va="bottom", fontsize=sub_size, color=MUTED, zorder=8)
        return t
    left, top = loc[1] == "l", loc[0] == "u"
    x = inset[0] if left else 1 - inset[0]
    y = inset[1] if top else 1 - inset[1]
    ha = "left" if left else "right"
    if top:
        t = ax.text(x, y, main, transform=ax.transAxes, ha=ha, va="top", fontsize=size, fontweight="bold",
                    color=color, zorder=8, bbox=bb)
        if sub:
            ax.annotate(sub, xy=(0 if left else 1, 0), xycoords=t, xytext=(0, -1.2), textcoords="offset points",
                        ha=ha, va="top", fontsize=sub_size, color=INK, zorder=8, linespacing=1.15, bbox=bb)
        return t
    s = None
    if sub:
        s = ax.text(x, y, sub, transform=ax.transAxes, ha=ha, va="bottom", fontsize=sub_size, color=INK, zorder=8,
                    linespacing=1.15, bbox=bb)
    if s is None:
        return ax.text(x, y, main, transform=ax.transAxes, ha=ha, va="bottom", fontsize=size, fontweight="bold",
                       color=color, zorder=8, bbox=bb)
    return ax.annotate(main, xy=(0 if left else 1, 1), xycoords=s, xytext=(0, 1.2), textcoords="offset points",
                       ha=ha, va="bottom", fontsize=size, fontweight="bold", color=color, zorder=8, bbox=bb)


def note(ax, text, xy=(0.96, 0.05), ha="right", va="bottom", size=6.7, color=MUTED, box=True, **kw):
    if box:
        kw.setdefault("bbox", dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
    t = ax.text(*xy, R.minus(text), transform=ax.transAxes, ha=ha, va=va, fontsize=size, color=color, zorder=7,
                **kw)
    t.set_in_layout(False)
    return t


def log_axis(ax, which="x", ticks=None):
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    axis = ax.xaxis if which == "x" else ax.yaxis
    if ticks is not None:
        axis.set_major_locator(mticker.FixedLocator(ticks))
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(mticker.NullFormatter())


def identity(ax, lo, hi, **kw):
    ax.plot([lo, hi], [lo, hi], color=LIGHT, lw=0.7, zorder=0, **kw)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)


def zero(ax, axis="y", **kw):
    (ax.axhline if axis == "y" else ax.axvline)(0, color=LIGHT, lw=0.7, zorder=0, **kw)


UNIT = re.compile(r"( ?)\((a\.u\.|meV/Å|meV|eV|fs|ps|s|Å|GiB|mHa|mE\$_h\$/ps per cell|mE\$_h\$|cm\$\^\{-1\}\$|bohr\$\^3\$[^()]*|kcal/mol|°|"
                  r"K|%|e)\)(?=\s*$|\n)")


def axis_label_style(text):
    """The reference paper's axis labels: units in brackets, first word capitalized (symbols left alone)."""
    out = UNIT.sub(lambda m: f"{m.group(1)}[{m.group(2)}]", text)
    first = out.split(" ", 1)[0]
    if first.replace("-", "").isalpha() and first.islower() and len(first) > 1 and first not in ("vs",):
        out = out[0].upper() + out[1:]
    return out


def restyle(fig):
    for ax in fig.axes:
        for get, set_ in ((ax.get_xlabel, ax.set_xlabel), (ax.get_ylabel, ax.set_ylabel)):
            t = get()
            if t:
                set_(axis_label_style(t))


def text_overlaps(fig, tol=0.5):
    """Pairs of drawn, non-empty texts whose boxes overlap by more than `tol` points both ways: tick labels of the
    ticks inside the view, axis labels, titles, legends, annotations and free text (texts in hidden axes skipped)."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tick_labels, drawn = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                tick_labels.update((id(tick.label1), id(tick.label2)))
            if ax.axison and ax.get_visible() and axis.get_visible():
                for tick in axis._update_ticks():
                    drawn += [t for t in (tick.label1, tick.label2) if t.get_visible()]
    for t in fig.findobj(Text):
        if id(t) in tick_labels or not t.get_visible() or (t.axes is not None and not t.axes.get_visible()):
            continue
        drawn.append(t)
    boxes = []
    for t in drawn:
        if not t.get_text().strip() or t.get_alpha() == 0:
            continue
        bb = t.get_window_extent(r)
        if bb.width > 1 and bb.height > 1:
            boxes.append((t, bb))
    scale = 72.0 / fig.dpi
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ov = Bbox.intersection(boxes[i][1], boxes[j][1])
            if ov is not None and ov.width * scale > tol and ov.height * scale > tol:
                out.append((boxes[i][0].get_text(), boxes[j][0].get_text()))
    return out


def save(fig, name):
    restyle(fig)
    for a_, b_ in text_overlaps(fig):
        print(f"  overlapping text in {name}: {a_!r} / {b_!r}")
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None}, dpi=400)
    if PREVIEW is not None:
        PREVIEW.mkdir(parents=True, exist_ok=True)
        fig.savefig(PREVIEW / f"{name}.png", dpi=170)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc, ec=None, size=7.1, color=INK, weight="normal", ha="center", lw=0.8, r=0.6,
        alpha=1.0, z=2):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc,
                                         ec=ec or fc, lw=lw, alpha=alpha, zorder=z))
    tx = x + w / 2 if ha == "center" else x + 0.8
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=size, color=color, fontweight=weight, zorder=z + 1,
            linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.0, style="-|>", ms=7, z=1, ls="-"):
    ax.add_patch(mpatches.FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color,
                                          lw=lw, zorder=z, linestyle=ls, shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------------------------------------ extract
def extract():
    """Small paper extracts from run directories outside the repository (written to tex/paper/figures/data)."""
    PDATA.mkdir(parents=True, exist_ok=True)
    # one W64 configuration of the hydrated-electron set (deposited frame 0 of trajectory 0) for the snapshot
    z = np.load(ROOT / "runs/pbeh40_md_local/inputs/si_frames.npz")
    (PDATA / "w64_snapshot.json").write_text(json.dumps(dict(
        positions_ang=np.round(z["x0"][0], 5).tolist(), numbers=z["numbers"].tolist(),
        cell_ang=np.round(z["cell_angstrom"], 5).tolist(),
        note="Diaz Miron et al. deposited ESMD start, trajectory 0, frame 0 (si_frames.npz)")))
    print("wrote", PDATA / "w64_snapshot.json")
    extract_water_cluster()


WATER_CLUSTER = PDATA / "w64_water_cluster.json"      # geometry of the Fig. 1b inset (extract_water_cluster)


def extract_water_cluster(radius=6.0):
    """Geometry of the Fig. 1b inset: the waters of the W64 snapshot (w64_snapshot.json) whose oxygen lies within
    `radius` Å of the oxygen nearest the cell centre (minimum image), as an isolated cluster: that water first, the
    others by distance, each as O, H, H, with the first oxygen at the origin.  Input of scripts/dump_model_grids.py."""
    s = json.loads((PDATA / "w64_snapshot.json").read_text())
    numbers, pos, lengths = np.array(s["numbers"]), np.array(s["positions_ang"]), np.diag(np.array(s["cell_ang"]))
    image = lambda v: v - np.round(v / lengths) * lengths  # noqa: E731
    oxy, hyd = np.nonzero(numbers == 8)[0], np.nonzero(numbers == 1)[0]
    o = oxy[np.argmin(np.linalg.norm(image(pos[oxy] - lengths / 2), axis=1))]
    near = sorted((ox for ox in oxy if np.linalg.norm(image(pos[ox] - pos[o])) < radius),
                  key=lambda ox: np.linalg.norm(image(pos[ox] - pos[o])))
    z, x = [], []
    for ox in near:
        h1, h2 = hyd[np.argsort(np.linalg.norm(image(pos[hyd] - pos[ox]), axis=1))[:2]]
        xo = image(pos[ox] - pos[o])
        z += [8, 1, 1]
        x += [xo, xo + image(pos[h1] - pos[ox]), xo + image(pos[h2] - pos[ox])]
    WATER_CLUSTER.write_text(json.dumps(dict(
        numbers=z, positions_ang=np.array(x).tolist(),
        note=f"the {len(near)} waters with O within {radius} A of the water nearest the cell centre of "
             "w64_snapshot.json (minimum image); atoms 0-2: that water, its O at the origin")))
    print("wrote", WATER_CLUSTER, len(near), "waters")


def extract_water_motion(dumps, name="w64_cluster_R6"):
    """Fig. 1b inset: the semilocal-grid points of the organic model about the first water of the cluster of
    extract_water_cluster, untrained (zero CDF heads) and trained, point by point (the two b97 dumps of
    scripts/dump_model_grids.py list the same points in the same order), in the frame of that molecule (u: in plane,
    v: HOH bisector, w: normal), and the waters near it."""
    z0 = np.load(Path(dumps) / f"m1_grid_{name}_b97_untrained.npz")
    z1 = np.load(Path(dumps) / f"m1_grid_{name}_b97_trained.npz")
    if not np.array_equal(z0["parent"], z1["parent"]):
        raise ValueError("the untrained and trained dumps do not list the same points")
    numbers, pos = z1["numbers"], z1["positions_ang"]
    if list(numbers[:3]) != [8, 1, 1] or len(numbers) % 3:
        raise ValueError("the dump is not a cluster of waters listed as O, H, H")
    v1, v2 = pos[1] - pos[0], pos[2] - pos[0]
    e1 = (v1 + v2) / np.linalg.norm(v1 + v2)
    n = np.cross(v1, v2)
    n /= np.linalg.norm(n)
    axes = np.stack([np.cross(n, e1), e1, n])
    frame_ = lambda x: (x - pos[0]) @ axes.T  # noqa: E731
    own = np.isin(z1["parent"], [0, 1, 2])
    near = np.concatenate([[i, i + 1, i + 2] for i in range(0, len(numbers), 3)
                           if np.linalg.norm(pos[i] - pos[0]) < 4.6])       # whole waters near the first
    out = dict(untrained_uvw=frame_(z0["coords_ang"][own]).astype(np.float32),
               trained_uvw=frame_(z1["coords_ang"][own]).astype(np.float32),
               untrained_w=z0["weights"][own].astype(np.float32), trained_w=z1["weights"][own].astype(np.float32),
               parent_z=numbers[z1["parent"][own]], atoms_uvw=frame_(pos[near]), atoms_z=numbers[near],
               points_per_atom=float(z1["points_per_atom"]), waters=len(numbers) // 3,
               source=f"scripts/dump_model_grids.py b97 dumps m1_grid_{name}_b97_{{untrained,trained}} of "
                      f"{WATER_CLUSTER.name}")
    np.savez_compressed(PDATA / "water_cluster_grid_motion.npz", **out)
    print("wrote", PDATA / "water_cluster_grid_motion.npz", int(own.sum()), "points")


CPK = {1: "#f4f4f4", 6: "#62666e", 7: "#3d63d8", 8: "#e3322a", 9: "#8fd14f", 15: "#f08c1a", 16: "#efc327",
       17: "#41c241", 35: "#a33a2a", 21: "#d8d8d8", 22: "#bfc2c7", 23: "#a6a6ab", 24: "#8a99c7", 25: "#9c7ac7",
       26: "#e06633", 27: "#f090a0", 28: "#50d050", 29: "#c88033", 30: "#7d80b0"}
COV = {1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 21: 1.70,
       22: 1.60, 23: 1.53, 24: 1.39, 25: 1.39, 26: 1.32, 27: 1.26, 28: 1.24, 29: 1.32, 30: 1.22}
BALL = {1: 0.25, 6: 0.36, 7: 0.35, 8: 0.35, 9: 0.33, 15: 0.44, 16: 0.44, 17: 0.43, 35: 0.46}


def _mix(c, other, t):
    c, o = np.array(matplotlib.colors.to_rgb(c)), np.array(matplotlib.colors.to_rgb(other))
    return tuple((1 - t) * c + t * o)


def sphere(ax, x, y, r, color, z, alpha=1.0, edge="#1a1a1a", lw=0.35, layers=7):
    """A shaded ball: a dark rim and lighter discs shifted towards the light (upper left)."""
    ax.add_patch(mpatches.Circle((x, y), r, fc=_mix(color, "black", 0.38), ec=edge, lw=lw, zorder=z, alpha=alpha))
    for k in range(1, layers):
        f = k / layers
        col = _mix(color, "black", 0.38 * (1 - 2 * f)) if f < 0.5 else _mix(color, "white", 0.75 * (2 * f - 1) ** 1.6)
        rr = r * (1 - 0.9 * f)
        off = 0.36 * r * f
        ax.add_patch(mpatches.Circle((x - off, y + off), rr, fc=col, ec="none", lw=0, zorder=z, alpha=alpha))


def orient(pos, rot=(0.0, 0.0, 0.0), pca=True):
    """Centre on the centroid, put the two largest principal axes in the plane (x, y), then rotate by `rot` (degrees
    about x, y, z). Returns coordinates with z towards the viewer."""
    p = np.asarray(pos, float) - np.mean(pos, axis=0)
    if pca:
        _, vec = np.linalg.eigh(p.T @ p)
        vec = vec[:, ::-1]
        if np.linalg.det(vec) < 0:
            vec[:, 2] *= -1
        p = p @ vec
    for axis, deg in enumerate(rot):
        if deg:
            c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
            i, j = [k for k in range(3) if k != axis]
            m = np.eye(3)
            m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
            p = p @ m.T
    return p


def bonds_of(pos, Z, scale=1.18):
    pos = np.asarray(pos)
    out = []
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            if Z[i] == 1 and Z[j] == 1:
                continue
            if np.linalg.norm(pos[i] - pos[j]) < scale * (COV.get(int(Z[i]), 1.4) + COV.get(int(Z[j]), 1.4)):
                out.append((i, j))
    return out


def render(ax, pos, Z, center=(0.0, 0.0), scale=1.0, rot=(0.0, 0.0, 0.0), pca=True, ball=1.0, bond=0.15,
           alpha=1.0, fade=0.0, z0=10.0, bonds=None, colors=None, oriented=False, layers=7, lw=0.35):
    """Ball-and-stick render of a structure (Å) at `center` (data units per Å: `scale`). Returns the projected (x, y)
    of every atom. `fade` blends the far atoms towards white (depth cue); `colors` overrides per-atom colours."""
    Z = np.asarray(Z).astype(int)
    p = np.asarray(pos, float) if oriented else orient(pos, rot, pca)
    xy = np.asarray(center) + scale * p[:, :2]
    zz = p[:, 2]
    depth = (zz - zz.min()) / max(np.ptp(zz), 1e-9)
    col = [colors[i] if colors is not None and colors[i] is not None else CPK.get(int(z), "#b0b0b0")
           for i, z in enumerate(Z)]
    col = [_mix(c, "white", fade * (1 - d)) for c, d in zip(col, depth)]
    for i, j in (bonds_of(p, Z) if bonds is None else bonds):
        v = xy[j] - xy[i]
        n = np.array([-v[1], v[0]]) / max(np.linalg.norm(v), 1e-9) * scale * bond / 2
        mid = (xy[i] + xy[j]) / 2
        zb = z0 + (depth[i] + depth[j]) / 2 - 1e-3
        for a_, b_, c_ in ((xy[i], mid, col[i]), (mid, xy[j], col[j])):
            ax.add_patch(mpatches.Polygon([a_ + n, b_ + n, b_ - n, a_ - n], closed=True, fc=_mix(c_, "black", 0.12),
                                          ec="#1a1a1a", lw=lw * 0.8, zorder=zb, alpha=alpha))
            ax.add_patch(mpatches.Polygon([a_ + 0.55 * n, b_ + 0.55 * n, b_ + 0.05 * n, a_ + 0.05 * n], closed=True,
                                          fc=_mix(c_, "white", 0.45), ec="none", zorder=zb, alpha=alpha))
    for i in np.argsort(zz):
        r = scale * ball * BALL.get(int(Z[i]), 0.55 if 21 <= Z[i] <= 30 else 0.42)
        sphere(ax, xy[i, 0], xy[i, 1], r, col[i], z0 + depth[i], alpha=alpha, layers=layers, lw=lw)
    return xy


def structure_inset_scaled(ax, centre, pos, Z, scale, rot=(0.0, 0.0, 0.0), hbond=None, pad=0.3, **kw):
    """structure_inset about `centre` (axes fraction) at a fixed size, `scale` inches per Å, so that molecules in
    different panels are drawn alike."""
    p = orient(pos, rot)
    bb, (fw, fh) = ax.get_position(), ax.figure.get_size_inches()
    wi = (np.ptp(p[:, 0]) + 2 * pad) * scale / (bb.width * fw)
    hi = (np.ptp(p[:, 1]) + 2 * pad) * scale / (bb.height * fh)
    return structure_inset(ax, [centre[0] - wi / 2, centre[1] - hi / 2, wi, hi], pos, Z, rot=rot, hbond=hbond,
                           pad=pad, **kw)


def structure_inset(ax, bounds, pos, Z, rot=(0.0, 0.0, 0.0), hbond=None, pad=0.5, **kw):
    """A render in an inset (bounds in axes fraction); `hbond` = (i, j) draws a dotted hydrogen bond."""
    ins = ax.inset_axes(bounds)
    ins.axis("off")
    ins.set_aspect("equal", adjustable="datalim")
    p = orient(pos, rot)
    xy = render(ins, p, Z, oriented=True, **kw)
    if hbond is not None:
        i, j = hbond
        ins.plot(*xy[[i, j]].T, ls=(0, (1.2, 1.4)), color=INK, lw=0.8, zorder=30)
    ins.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ins.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    return ins, xy


def read_extxyz(path, ident):
    """Positions (Å) and atomic numbers of the frame with id=`ident` in an extended-XYZ file."""
    from ase.data import atomic_numbers
    lines = Path(path).read_text().splitlines()
    i = 0
    while i < len(lines):
        n = int(lines[i])
        if f"id={ident} " in lines[i + 1] + " ":
            rows = [ln.split() for ln in lines[i + 2:i + 2 + n]]
            return np.array([[float(v) for v in r[1:4]] for r in rows]), [atomic_numbers[r[0]] for r in rows]
        i += n + 2
    raise KeyError(ident)


def water_cluster(path, n=5):
    """The `n` whole waters nearest the centre of the W64 snapshot."""
    z = json.loads(Path(path).read_text())
    pos, num, cell = np.array(z["positions_ang"]), np.array(z["numbers"]), np.diag(np.array(z["cell_ang"]))
    oxy, hyd = np.nonzero(num == 8)[0], np.nonzero(num == 1)[0]
    c = pos[oxy[np.argmin(np.linalg.norm(pos[oxy] - cell / 2, axis=1))]]
    out = []
    for o in oxy:
        d = pos[o] - c
        d -= np.round(d / cell) * cell
        dh = pos[hyd] - pos[o]
        dh -= np.round(dh / cell) * cell
        near = np.argsort(np.linalg.norm(dh, axis=1))[:2]
        out.append((np.linalg.norm(d), [c + d, c + d + dh[near[0]], c + d + dh[near[1]]]))
    out.sort(key=lambda t: t[0])
    return np.array([p for _, w in out[:n] for p in w]), [8, 1, 1] * n


def draw_molecule(ax, pos, numbers, zmax=1.2):
    """A molecule already in the plane coordinates (u, v, w) of a grid slab: small balls, far atoms faded."""
    pos = np.asarray(pos)
    fade = np.clip(np.abs(pos[:, 2]) / zmax, 0, 0.75)
    cols = [_mix(CPK.get(int(z), "#b0b0b0"), "white", f) for z, f in zip(numbers, fade)]
    render(ax, pos, numbers, oriented=True, ball=0.75, bond=0.12, colors=cols, z0=4.0, layers=5, lw=0.3)


STEEL = "#2f5f8a"                         # flow arrows of the schematics
GDATA = ROOT / "tex" / "paper" / "figures" / "data"


def _cmap(color, dark=0.45):
    """White -> `color` -> darker `color`: the sequential map of one component."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("c", ["#ffffff", _mix(color, "white", 0.35), color,
                                                   _mix(color, "black", dark)])


def heat(ax, x, y, w, h, m, cmap, signed=False, text=None, size=7.5, color="white", z=4, lw=0.6):
    """Matrix `m` drawn as a heat map in the data rectangle (x, y, w, h) of a schematic canvas."""
    m = np.asarray(m, float)
    v = np.abs(m).max() or 1.0
    ax.imshow(m, extent=(x, x + w, y, y + h), cmap=cmap, vmin=-v if signed else 0, vmax=v, interpolation="nearest",
              zorder=z, aspect="auto")
    ax.add_patch(mpatches.Rectangle((x, y), w, h, fill=False, ec=INK, lw=lw, zorder=z + 0.1))
    if text:
        import matplotlib.patheffects as pe
        halo = cmap(0.97) if callable(cmap) else INK
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, fontweight="bold",
                zorder=z + 0.2, path_effects=[pe.withStroke(linewidth=2.4, foreground=halo)])


def canvas(fig, rect, width_units=100.0):
    """An axes without frame whose data units are equal in x and y (width `width_units`)."""
    ax = fig.add_axes(rect)
    w_in, h_in = rect[2] * fig.get_figwidth(), rect[3] * fig.get_figheight()
    ax.set_xlim(0, width_units)
    ax.set_ylim(0, width_units * h_in / w_in)
    ax.set_autoscale_on(False)
    ax.axis("off")
    return ax


def toy_operators(atoms=(-1.7, 0.0, 1.7), functions=((2.0, 0), (0.6, 0), (0.9, 1)), offsets=(0.15, 0.4, 0.75, 1.2),
                  seed=3):
    """A one-dimensional three-atom toy (s and p Gaussians, one electron pair per atom), used only to draw the
    schematics with matrices that are the actual products of the operations shown: density P (aufbau), free-atom
    reference P0 (each atom alone), deformation dP = P - P0, collocation X on a point chart, point-pair density
    rho = X dP X^T, Gaussian-cell kernel W, exchange operator dK = -1/2 X^T (W o rho) X, the semilocal and Coulomb
    operators on the same points, and a TDA matrix A = diag(e_a - e_i) + kernel."""
    from scipy.linalg import eigh
    from scipy.special import erf
    atoms = np.asarray(atoms)
    cen = np.array([a for a in atoms for _ in functions])
    alpha = np.array([e for _ in atoms for e, _ in functions])
    ang = np.array([ell for _ in atoms for _, ell in functions])
    owner = np.repeat(np.arange(len(atoms)), len(functions))
    xs = np.linspace(-6, 6, 4001)
    dx = xs[1] - xs[0]

    def basis(r):
        r = np.asarray(r)[None, :]
        return (r - cen[:, None]) ** ang[:, None] * np.exp(-alpha[:, None] * (r - cen[:, None]) ** 2)
    phi = basis(xs)
    norm_ = np.sqrt((phi ** 2).sum(1) * dx)
    phi /= norm_[:, None]
    s = phi @ phi.T * dx
    grad = np.gradient(phi, dx, axis=1)
    t = 0.5 * grad @ grad.T * dx

    def well(a):
        return -2.0 * np.exp(-0.8 * (xs - a) ** 2)
    h = t + (phi * sum(well(a) for a in atoms)) @ phi.T * dx
    eps, c = eigh(h, s)
    occ = len(atoms)
    p = 2 * c[:, :occ] @ c[:, :occ].T
    p0 = np.zeros_like(p)
    for k, a in enumerate(atoms):
        i = np.nonzero(owner == k)[0]
        _, v = eigh(t[np.ix_(i, i)] + (phi[i] * well(a)) @ phi[i].T * dx, s[np.ix_(i, i)])
        p0[np.ix_(i, i)] = 2 * v[:, :1] @ v[:, :1].T
    dp = p - p0
    pts = np.sort(np.array([a + sgn * o for a in atoms for o in offsets for sgn in (-1, 1)]))
    x = (basis(pts) / norm_[:, None]).T
    wts = np.full(len(pts), 0.35)
    d = np.abs(pts[:, None] - pts[None, :])
    sig = 0.3
    v = np.where(d > 1e-9, erf(d / (np.sqrt(2) * sig)) / np.maximum(d, 1e-9), np.sqrt(2 / np.pi) / sig)
    w = wts[:, None] * wts[None, :] * v
    rho = x @ dp @ x.T
    dk = -0.5 * x.T @ (w * rho) @ x
    dens = np.einsum("pm,mn,pn->p", x, p, x)
    vxc = x.T @ (wts[:, None] * (-np.cbrt(np.abs(dens)))[:, None] * x)
    q = wts * np.einsum("pm,mn,pn->p", x, dp, x)
    dj = x.T @ ((wts * (v @ q))[:, None] * x)
    ia = [(i, a) for i in range(occ) for a in range(occ, occ + 2)]
    rng = np.random.default_rng(seed)
    b = rng.normal(size=(len(ia), 2))
    a_mat = np.diag([eps[a] - eps[i] for i, a in ia]) + 0.3 * b @ b.T
    return dict(s=s, h=h, p=p, p0=p0, dp=dp, x=x, rho=rho, w=w, dk=dk, vxc=vxc, dj=dj, a=a_mat,
                omega=np.linalg.eigvalsh(a_mat), eps=eps, owner=owner, pts=pts)


def grid_dump(name, comp, family):
    return dict(np.load(GDATA / f"m1_grid_{name}_{comp}_{family}.npz"))


def gauss_cell(ax, x, y, r, color, z=4, peak=0.9, rings=9):
    """A Gaussian charge cloud: concentric discs whose summed opacity follows exp(-x^2 / 2), x = 2.5 radius / r."""
    prev = 0.0
    for rr in np.linspace(r, r / rings, rings):         # outermost first; each disc tops the opacity up to the target
        target = peak * np.exp(-0.5 * (2.5 * rr / r) ** 2)
        ax.add_patch(mpatches.Circle((x, y), rr, fc=color, ec="none", alpha=max(0.0, (target - prev) / (1 - prev)),
                                     zorder=z))
        prev = target


def grid_deformation(ax, x0, y0, color=None, radii=(0.7, 1.25, 1.9, 2.7, 3.6), bond=3.0, rays=16):
    """Schematic of the grid of one atom in a molecule (Fig. 1d).  Without `color`: the standard grid, the same
    spherical shells in every environment (grey).  With `color`: a learned grid, whose shells along each fixed
    direction are placed according to the chemical environment; here they reach towards the two bonded neighbours and
    draw in elsewhere, by more in the outer shells (the standard shells stay as faint dashed circles).  The points
    sit where the directions cross the shells."""
    grey = "#9aa2ab"
    nb = np.deg2rad([213.0, 327.0])                 # two bonded neighbours, a bent triatomic
    theta = np.linspace(0, 2 * np.pi, 361)
    dirs = np.deg2rad(np.arange(rays) * 360.0 / rays + 5.0)

    def stretch(th, k):
        """ln of the radial scale along `th` for shell k of n (zero for the standard grid)."""
        if color is None:
            return 0.0 * th
        lobes = sum(np.exp(6.0 * (np.cos(th - b_) - 1)) for b_ in nb)
        return (0.40 * lobes - 0.08) * ((k + 1) / len(radii)) ** 1.2

    for th in dirs:
        r_ = radii[-1] * np.exp(stretch(th, len(radii) - 1)) + 0.25
        ax.plot([x0, x0 + r_ * np.cos(th)], [y0, y0 + r_ * np.sin(th)], color="#dfe3e8", lw=0.45, zorder=2)
    for k, r0 in enumerate(radii):
        if color is not None:
            ax.add_patch(mpatches.Circle((x0, y0), r0, fill=False, ec="#c3c9d0", lw=0.5, ls=(0, (2.2, 1.6)), zorder=3))
        r_ = r0 * np.exp(stretch(theta, k))
        ax.plot(x0 + r_ * np.cos(theta), y0 + r_ * np.sin(theta), color=color or grey, lw=0.8, zorder=4)
        for th in dirs:
            rr = r0 * np.exp(stretch(th, k))
            ax.add_patch(mpatches.Circle((x0 + rr * np.cos(th), y0 + rr * np.sin(th)), 0.2, fc=color or grey,
                                         ec="white", lw=0.25, zorder=5))
    for b_ in nb:                                   # the neighbours and their bonds, over the grid
        xb, yb = x0 + bond * np.cos(b_), y0 + bond * np.sin(b_)
        ax.plot([x0, xb], [y0, yb], color="#6f757d", lw=1.6, solid_capstyle="round", zorder=6)
        sphere(ax, xb, yb, 0.5, CPK[1], 7, lw=0.3, layers=6)
    sphere(ax, x0, y0, 0.72, CPK[8], 8, lw=0.3, layers=6)


# Untrained exchange charts evaluated with the linear THC path, on which every QM9 test molecule fits (Fig. 1c).
# Optional: without it the panel uses the dense-path rows of m1_a1_summary.json that cover all 100 molecules.
COLD_K_LINEAR = REV / "grids_organic/expected/m1_a1_cold_k_linear.json"


FS = 9.0                                  # the caption's \small: no text in Fig. 1 is smaller
# Fig. 1b inset (axes fraction): untrained, trained; `line`: height of one line of its labels; `label`: their
# baseline above the top of the inset (negative: inside its empty upper margin, clear of the legend above the panel);
# `fs`: size of the labels (the caption size, as every other text of the figure)
FIG1_GRID_INSET = dict(x=(0.435, 0.705), y=0.42, w=0.28, h=0.41, line=0.105, label=-0.05, fs=9.0)
LARGE = REV / "timing_organic/inputs/s1_frames_large.json"     # cyclosporin A for the network sketch
QM9_TEST = SUITE / "00_qm9_test100/inputs/qm9_test100_geometries.json"
SPIN_UP, SPIN_DN, HOLE, ELECTRON = "#8e44ad", "#16a085", "#2471a3", "#e67e22"
STATE_NPZ = PDATA / "ms_state_densities.npz"     # scripts/fig1_state_densities.py


def gnn_sketch(ax, bounds, pos, Z, rot=(0.0, 0.0, 0.0), half=(3.4, 7.2), cutoff=3.2, fade_len=3.0):
    """The network's view of one atom in a molecule larger than the frame: ball-and-stick, the cutoff sphere about the
    atom nearest the centre (dashed circle, radius `cutoff` Å) and straight edges from every atom within it; atoms
    beyond the cutoff fade to white over `fade_len` Å."""
    g = ax.inset_axes(bounds, transform=ax.transData)
    g.axis("off")
    p = orient(pos, rot)
    p = np.c_[-p[:, 1], p[:, 0], p[:, 2]]                        # long axis vertical
    Z = np.asarray(Z)
    heavy = np.nonzero(Z > 1)[0]
    c = heavy[np.argmin(np.linalg.norm(p[heavy, :2], axis=1) + 0.3 * np.abs(p[heavy, 2]))]
    d3 = np.linalg.norm(p - p[c], axis=1)
    keep = (np.abs(p[:, 0] - p[c, 0]) < half[0] + 0.8) & (np.abs(p[:, 1] - p[c, 1]) < half[1] + 0.8)
    ell = np.hypot((p[:, 0] - p[c, 0]) / half[0], (p[:, 1] - p[c, 1]) / half[1])
    t = np.where(d3 <= cutoff, 0.0, 0.62 + 0.3 * np.clip((d3 - cutoff) / fade_len, 0, 1))
    t = np.maximum(t, np.clip((ell - 0.6) / 0.4, 0, 1))      # and a vignette towards the frame
    cols = [_mix(CPK.get(int(z), "#b0b0b0"), "white", 0.96 * f) for z, f in zip(Z, t)]
    sub = np.nonzero(keep)[0]
    xy = render(g, p[sub], Z[sub], oriented=True, ball=0.8, bond=0.13, colors=[cols[i] for i in sub], z0=4.0,
                layers=6, lw=0.25)
    ci = int(np.nonzero(sub == c)[0][0])
    for k, i in enumerate(sub):
        if i != c and d3[i] <= cutoff:
            g.plot(*np.c_[xy[ci], xy[k]], color=STEEL, lw=0.9, alpha=0.85, zorder=20, solid_capstyle="round")
    g.add_patch(mpatches.Circle(xy[ci], cutoff, fill=False, ec=STEEL, lw=0.9, ls=(0, (3, 2)), zorder=21))
    g.add_patch(mpatches.Circle(xy[ci], 0.32, fc=STEEL, ec="white", lw=0.6, zorder=22))
    g.set_xlim(xy[ci, 0] - half[0], xy[ci, 0] + half[0])
    g.set_ylim(xy[ci, 1] - half[1], xy[ci, 1] + half[1])
    g.set_aspect("equal", adjustable="datalim")
    return g


def gnn_molecule(ax, bounds, pos, Z, cutoff=3.1, pad=0.5):
    """The network's view of one atom (Fig. 1a): a whole molecule in its plane, the cutoff sphere about its most
    central heavy atom (dashed circle, radius `cutoff` Å) and straight edges from every atom within it."""
    g = ax.inset_axes(bounds, transform=ax.transData)
    g.axis("off")
    pos, Z = np.asarray(pos), np.asarray(Z)
    xy = render(g, pos, Z, oriented=True, ball=0.62, bond=0.12, z0=4.0, layers=6, lw=0.3)
    heavy = np.nonzero(Z > 1)[0]
    c = heavy[np.argmin(np.linalg.norm(xy[heavy] - xy[heavy].mean(0), axis=1))]
    d3 = np.linalg.norm(pos - pos[c], axis=1)
    for i in np.nonzero((d3 <= cutoff) & (d3 > 0))[0]:
        g.plot(*np.c_[xy[c], xy[i]], color=STEEL, lw=1.0, alpha=0.9, zorder=20, solid_capstyle="round")
    g.add_patch(mpatches.Circle(xy[c], cutoff, fill=False, ec=STEEL, lw=0.9, ls=(0, (3, 2)), zorder=21))
    g.add_patch(mpatches.Circle(xy[c], 0.3, fc=STEEL, ec="white", lw=0.6, zorder=22))
    lo, hi = np.minimum(xy.min(0), xy[c] - cutoff), np.maximum(xy.max(0), xy[c] + cutoff)
    g.set_xlim(lo[0] - pad, hi[0] + pad)
    g.set_ylim(lo[1] - pad, hi[1] + pad)
    g.set_aspect("equal", adjustable="datalim")
    return g


def state_render(ax, bounds, st, maps, pad=0.3):
    """Methyl salicylate over column densities of one state (Fig. 1a): each map (array, colour, scale) drawn where it
    is positive, opacity rising with its value up to `scale` (the 98th percentile of the map's positive values if
    None)."""
    g = ax.inset_axes(bounds, transform=ax.transData)
    g.axis("off")
    ext = (st["x"][0], st["x"][-1], st["y"][0], st["y"][-1])
    for arr, col, scale in maps:
        scale = scale or np.quantile(arr[arr > 0], 0.98)
        v = np.clip(arr / scale, 0, 1)
        rgba = np.zeros(arr.shape + (4,))
        rgba[..., :3] = matplotlib.colors.to_rgb(col)
        rgba[..., 3] = 0.85 * v ** 0.6
        g.imshow(rgba, extent=ext, origin="lower", interpolation="bilinear", zorder=2)
    xy = render(g, st["positions_ang"], st["numbers"], oriented=True, ball=0.42, bond=0.11, z0=4.0, layers=5,
                lw=0.25)
    g.set_xlim(xy[:, 0].min() - 1.0 - pad, xy[:, 0].max() + 1.0 + pad)
    g.set_ylim(xy[:, 1].min() - 1.0 - pad, xy[:, 1].max() + 1.0 + pad)
    g.set_aspect("equal", adjustable="datalim")
    return g


def icon(ax, bounds, pos, Z, rot=(0.0, 0.0, 0.0), transform=None, ball=1.0):
    """A small structure render overlaid on a plot (bounds in axes fraction unless `transform`)."""
    g = ax.inset_axes(bounds, transform=transform or ax.transAxes, zorder=6)
    g.axis("off")
    g.set_aspect("equal", adjustable="datalim")
    xy = render(g, orient(pos, rot), Z, oriented=True, ball=ball, lw=0.25, layers=5)
    g.set_xlim(xy[:, 0].min() - 0.6, xy[:, 0].max() + 0.6)
    g.set_ylim(xy[:, 1].min() - 0.6, xy[:, 1].max() + 0.6)
    return g


def fig1():
    HA, HM, HE = 2.75, 2.20, 1.78              # a; b, c; d (in)
    H = HA + HM + HE
    fig = plt.figure(figsize=(W, H))
    fr = lambda x, y, w, h: [x / W, y / H, w / W, h / H]  # noqa: E731  (inches -> figure fraction)
    LET = dict(fontsize=12, fontweight="bold", va="top", ha="left")
    TTL = dict(fontsize=FS, fontweight="bold", color=INK)
    toy = toy_operators()
    ms = grid_dump("methyl_salicylate", "k", "trained")
    st = dict(np.load(STATE_NPZ))
    out = {}
    rc = {"xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelsize": FS, "legend.fontsize": FS}
    plt.rcParams.update(rc)
    # ============================================================== (a) train on ground states -> E(P) -> other states
    unit = 0.07
    a = canvas(fig, fr(0.0, H - HA, W, HA), width_units=W / unit)
    ya = a.get_ylim()[1]
    a.text(0.0, ya - 0.3, "a", **LET)
    top = ya - 0.9                                 # top of the drawings
    # -- systems: the name of each model over one of its structures
    cards = [(ms["positions_ang"], ms["numbers"], "Organic molecules"),
             (*water_cluster(PDATA / "w64_snapshot.json", n=6), "Liquid water"),
             (*read_extxyz(SUITE / "07_tmqm/inputs/tm_groundstate50.extxyz", "XEVCEI"), "TM complexes")]
    tag_h = 3.1                                    # the tag over the training data, in the row of "EquiformerV3"
    tag_box = dict(boxstyle="round,pad=0.22,rounding_size=0.35", fc="#e4e4e4", ec="none")
    a.text(10.0, top - 0.9, "Ground States", ha="center", va="center", fontsize=FS, color=INK, bbox=tag_box)
    hc = (top - tag_h) / 3
    for i, (pos_, z_, name) in enumerate(cards):
        y0 = top - tag_h - (i + 1) * hc
        a.text(10.0, y0 + hc - 1.5, name, ha="center", va="center", fontsize=FS, fontweight="bold", color=INK)
        ins = a.inset_axes([2.5, y0 + 1.5, 15.0, hc - 4.8], transform=a.transData)
        ins.axis("off")
        ins.set_aspect("equal", adjustable="datalim")
        xy = render(ins, orient(pos_), z_, oriented=True, lw=0.3, layers=6)
        ins.set_xlim(xy[:, 0].min() - 0.6, xy[:, 0].max() + 0.6)
        ins.set_ylim(xy[:, 1].min() - 0.6, xy[:, 1].max() + 0.6)
    ymid = 24.2                                    # the row of K and F
    sm = 8.0                                       # every matrix has this side
    dP = "$\\partial/\\partial P$"
    # -- the input, one column: the network on the geometry (one atom of methyl salicylate, its cutoff sphere and
    # its edges) gives the learned grids (the tag on the middle row); the grids plus the density matrix P go out
    # along one bracket to the three energies
    xin = 27.2
    hnet = 8.7
    ynet = top - 2.2 - hnet / 2
    xp, yp = xin - sm / 2, ymid - 4.6 - sm
    arrow(a, 18.4, ynet, 20.9, ynet, color=STEEL, lw=1.2, ms=7)
    gnn_molecule(a, [xin - 6.8, ynet - hnet / 2, 13.6, hnet], st["positions_ang"], st["numbers"])
    a.text(xin, top - 0.9, "EquiformerV3", ha="center", va="center", fontsize=FS + 1, color=INK)
    arrow(a, xin, ynet - hnet / 2 + 0.3, xin, ymid + 1.6, color=STEEL, lw=1.1, ms=7)
    a.text(xin, ymid, "Learned Grids", ha="center", va="center", fontsize=FS, color=INK, bbox=tag_box)
    a.text(xin, ymid - 3.0, "+", ha="center", va="center", fontsize=FS + 5, color=INK, fontweight="bold")
    heat(a, xp, yp, sm, sm, np.abs(toy["p"]) ** 0.5, _cmap("#3d4f63"), text="$P$", size=11.0)
    xbr = 35.3
    a.plot([xin + 6.9, xbr, xbr, xp + sm + 0.3], [ymid, ymid, yp + sm / 2, yp + sm / 2], color=STEEL, lw=1.1,
           solid_joinstyle="miter", zorder=1)
    a.add_patch(mpatches.Circle((xbr, ymid), 0.5, fc=STEEL, ec="none", zorder=3))
    # -- three energies, their derivatives (the operators) and the Fock matrix
    rows = [("b97", "$E_\\mathrm{xc}$", "$V^\\mathrm{xc}$", toy["vxc"]),     # top to bottom in the order of (d)
            ("j", "$E_J$", "$J$", toy["dj"] + 0.6 * toy["h"] / np.abs(toy["h"]).max()),
            ("k", "$E_K$", "$K$", toy["dk"])]
    sp_ = 9.9
    ys = [ymid + sp_, ymid, ymid - sp_]
    xe, xm, xf = 40.2, 46.6, 56.2
    for (comp, energy, opname, mat), y in zip(rows, ys):
        arrow(a, xbr, ymid, xe - 2.2, y, color=STEEL, lw=1.0, ms=6)
        a.text(xe, y, energy, ha="center", va="center", fontsize=10.5, color=INK)
        arrow(a, xe + 2.0, y, xm - 0.3, y, color=STEEL, lw=1.0, ms=6)
        a.text((xe + 2.0 + xm) / 2 - 0.1, y + 0.5, dP, ha="center", va="bottom", fontsize=FS, color=INK)
        heat(a, xm, y - sm / 2, sm, sm, np.abs(mat), _cmap(COMP[comp]), text=opname, size=10.0)
        if y != ymid:
            a.plot([xm + sm + 0.3, xf + sm / 2, xf + sm / 2], [y, y, y], color=STEEL, lw=1.0, zorder=1)
            arrow(a, xf + sm / 2, y, xf + sm / 2, ymid + np.sign(y - ymid) * (sm / 2 + 0.3), color=STEEL, lw=1.0,
                  ms=6)
        else:
            arrow(a, xm + sm + 0.3, y, xf - 0.3, y, color=STEEL, lw=1.0, ms=6)
    fmat = np.abs(toy["h"]) / np.abs(toy["h"]).max() + sum(np.abs(m) / np.abs(m).max() for m in
                                                          (toy["vxc"], toy["dk"], toy["dj"])) * 0.3
    heat(a, xf, ymid - sm / 2, sm, sm, fmat, _cmap(MODEL), text="$F$", size=11.0)
    # the exact one-electron part enters F directly
    a.text(xf + 1.6, ymid + sm / 2 + 3.6, "$h$", ha="center", va="center", fontsize=10.5, color=INK)
    arrow(a, xf + 1.6, ymid + sm / 2 + 2.5, xf + 1.6, ymid + sm / 2 + 0.3, color=STEEL, lw=1.0, ms=6)
    # -- self-consistency: F returns the density matrix P (straight lines only); at convergence, energy and forces
    ylow, xfb = 5.0, xf + sm + 1.3
    a.plot([xf + sm + 0.3, xfb, xfb, xin], [ymid - 2.2, ymid - 2.2, ylow, ylow], color=STEEL, lw=1.1,
           solid_joinstyle="miter", zorder=1)
    arrow(a, xin, ylow, xin, yp - 0.3, color=STEEL, lw=1.1, ms=7)
    xsc = (xin + xfb) / 2
    a.text(xsc + 2.6, ylow + 1.9, "Self-Consistency:", ha="right", va="center", fontsize=FS, color=STEEL,
           fontweight="bold")
    a.text(xsc + 3.5, ylow + 1.9, "$FC=SC\\varepsilon$", ha="left", va="center", fontsize=FS + 1, color=INK)
    a.text(xsc - 2.0, ylow - 2.2, "Forces and Operators via Autodifferentiation", ha="center", va="center", fontsize=FS,
           color=INK, fontweight="bold")
    # -- right: the training loss, and the states the functional was never trained on (the same SCF with other
    # occupations; one more derivative, the response matrix A)
    xl0, xl1 = 68.0, 99.7
    lanes = [(31.9, top + 0.1), (17.4, 30.9), (0.3, 16.4)]
    for y0_, y1_ in lanes:
        a.add_patch(mpatches.FancyBboxPatch((xl0, y0_), xl1 - xl0, y1_ - y0_, boxstyle="round,pad=0,rounding_size=1.0",
                                            fc="#f4f5f7", ec="none", zorder=0))
    tag = lambda x, y, kind: a.text(x, y, EXTRAPOLATION[kind][0], ha="center", va="center", fontsize=FS, color=INK,  # noqa: E731
                                    bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.35",
                                              fc=EXTRAPOLATION[kind][1], ec="none"))
    xt = xl0 + 1.2
    a.text(xt, lanes[0][1] - 1.7, "Operator + Force Loss", ha="left", va="center", **TTL)
    a.text(xt, lanes[0][0] + 1.9, "$\\mathcal{L}_c=\\|F_c-F_c^\\mathrm{ref}\\|^2+\\|\\mathbf{f}_c-"
           "\\mathbf{f}_c^\\mathrm{ref}\\|^2$", ha="left", va="center", fontsize=FS + 0.5, color=INK)
    wr, hr = 11.6, 7.2
    a.text(xt, lanes[1][1] - 1.7, "ΔSCF: Redox and Triplets", ha="left", va="center", **TTL)
    for key, kind, xc_ in (("cation_spin", "redox", 76.0), ("triplet_spin", "spin", 91.6)):
        sc = np.quantile(st[key][st[key] > 0], 0.98)
        state_render(a, [xc_ - wr / 2, lanes[1][0] + 3.3, wr, hr], st, [(st[key], SPIN_UP, sc), (-st[key], SPIN_DN, sc)])
        tag(xc_, lanes[1][0] + 1.8, kind)
    arrow(a, xf + sm + 0.3, ymid + 2.2, xl0 - 0.2, ymid + 2.2, color=STEEL, lw=1.0, ms=6)
    # -- linear response
    xa, ya0 = xl0 + 6.2, 4.6
    # the Tamm-Dancoff matrix is the orbital-energy differences plus the second derivative of the energy,
    # A_ia,jb = delta_ij F_ab - delta_ab F_ij + d2E/dP_ai dP_bj: its definition under the matrix (it does not fit
    # beside the title), the eigenvalue problem beside the title
    t0 = a.text(xt, lanes[2][1] - 1.8, "Linear Response:", ha="left", va="center", **TTL)
    a.annotate("$A\\,X=\\omega X$", xy=(1, 0.5), xycoords=t0, xytext=(4, 0), textcoords="offset points",
               ha="left", va="center", fontsize=FS + 0.5, color=INK)
    xel, yam = xl0 - 1.3, ya0 + sm / 2
    a.plot([xf + sm + 0.3, xel, xel, xa - 1.2], [ymid, ymid, yam, yam], color=STEEL, lw=1.0, solid_joinstyle="miter",
           zorder=1)
    arrow(a, xa - 1.3, yam, xa - 0.3, yam, color=STEEL, lw=1.0, ms=6)
    a.text(xl0 + 2.9, yam + 0.5, dP, ha="center", va="bottom", fontsize=FS, color=INK)
    heat(a, xa, ya0, sm, sm, toy["a"], _cmap(MODEL), text="$A$", size=11.0)
    xs1 = 93.6
    wr, hr = 10.0, 7.6
    arrow(a, xa + sm + 0.3, yam, xs1 - wr / 2 - 0.1, yam, color=STEEL, lw=1.0, ms=6)
    a.text(xt, ya0 - 2.0, "$A=\\Delta\\varepsilon+\\partial^2E/\\partial P^2$", ha="left", va="center",
           fontsize=FS + 0.5, color=INK)
    state_render(a, [xs1 - wr / 2, yam - hr / 2 + 1.0, wr, hr], st,
                 [(st["s1_hole"], HOLE, None), (st["s1_electron"], ELECTRON, None)])
    tag(xs1 - 1.2, 2.4, "excited")
    # ============================================================== (b) learned against PySCF grids; inset: one water's
    # semilocal points before and after training
    yb0 = HE
    yc0, hc_ax = yb0 + 0.46, HM - 0.46 - 0.40      # two lines over the axes of (c): its header and their labels
    c = fig.add_axes(fr(0.62, yc0, 2.40, hc_ax))
    groups = R.load_json(REV / "grids_organic/expected/m1_a1_summary.json")["groups"]
    standard = {"b97": ("treutler_lebedev", "nwchem_pruned", "sg1"),
                "j": ("treutler_lebedev_fixed_points", "nwchem_pruned_fixed_points"), "k": ("cold",)}
    cold_j_path = REV / "grids_organic/expected/m1_a1_cold_j_plan.json"
    cold_j = json.loads(cold_j_path.read_text()) if cold_j_path.exists() else None
    cold_k = json.loads(COLD_K_LINEAR.read_text())["rows"] if COLD_K_LINEAR.exists() else None
    pick = lambda comp, fam, grid: [g_ for g_ in groups if g_["component"] == comp and g_["family"] == fam  # noqa: E731
                                    and g_["grid"] == grid][0]
    grids = {}
    hand = {"b97": ("$V^\\mathrm{xc}$", 1.25, "left"), "j": ("$J$", 0.80, "right"), "k": ("$K$", 1.22, "left")}
    for comp in ("b97", "k", "j"):
        if comp == "k" and cold_k is not None:
            pts = sorted((r_["points_per_atom"], r_["force_rmse_mev_per_ang"]) for r_ in cold_k)
        else:
            rows_ = [g_ for g_ in groups if g_["component"] == comp and g_["family"] in standard[comp]
                     and g_.get("molecules", 100) == 100]
            pts = sorted((g_["points_per_atom"], g_["force_rmse_mev_per_ang"]) for g_ in rows_)
        x, y = np.array(pts).T
        best = np.minimum.accumulate(y)
        keep = np.r_[True, best[1:] < best[:-1]]
        keep &= (x >= 250) & (x <= 16000)         # one untrained reference at the learned size on the left; nothing past
        #                                           the frame on the right (the line would run into it)
        c.plot(x[keep], best[keep], color=COMP[comp], lw=1.0, alpha=0.9, zorder=2)
        c.scatter(x[keep], y[keep], s=8, facecolor="white", edgecolor=COMP[comp], linewidths=0.8, zorder=3)
        tr = pick(comp, "trained", "trained")
        x1, y1 = tr["points_per_atom"], tr["force_rmse_mev_per_ang"]
        c.scatter([x1], [y1], s=80, marker="*", color=COMP[comp], edgecolor="white", linewidths=0.4, zorder=6)
        text_, fx, ha_l = hand[comp]
        c.text(x1 * fx, y1, text_, ha=ha_l, va="center", fontsize=FS + 1, color=COMP[comp], fontweight="bold")
        u = (pick("b97", "cold", "12/5x146+plan") if comp == "b97" else pick("k", "cold", "6x50") if comp == "k"
             else cold_j)
        if u is not None:           # the untrained architecture at the same size (numbers only; Table a1)
            grids[comp] = dict(untrained=(u["points_per_atom"], u["force_rmse_mev_per_ang"]), trained=(x1, y1),
                               factor=u["force_rmse_mev_per_ang"] / y1)
    out["learned_vs_untrained"] = {k: dict(untrained=v["untrained"], trained=v["trained"], factor=float(v["factor"]))
                                   for k, v in grids.items()}
    log_axis(c, "x", [300, 1000, 3000, 10000])
    log_axis(c, "y", [3, 10, 30, 100, 300, 1000])
    c.set_xlim(245, 16000)
    c.set_ylim(2.5, 1500)                         # head room for the inset and its two lines of labels
    c.set_xlabel("points per atom", labelpad=1.5)
    c.set_ylabel("force error (meV/Å)", labelpad=1.5)
    c.legend(handles=[Line2D([], [], ls="", marker="*", ms=9, color=INK, label="learned grids"),
                      Line2D([], [], ls="-", marker="o", ms=3.2, mfc="white", color=INK, label="standard grids")],
             loc="lower left", bbox_to_anchor=(-0.02, 0.99), ncol=2, handletextpad=0.3, borderaxespad=0.0,
             columnspacing=0.9, handlelength=1.3, prop=dict(size=FS, weight="bold"))
    fig.text(0.0, (yb0 + HM) / H, "b", **LET)
    m = dict(np.load(PDATA / "water_cluster_grid_motion.npz"))    # the organic model on a water cluster
    half = 3.4                                     # half-width of the views (Å)
    at, az = m["atoms_uvw"], m["atoms_z"]
    first = [i for i in range(0, len(at), 3) if 0.1 < np.linalg.norm(at[i]) < 3.6 and abs(at[i, 2]) < 1.5
             and np.abs(at[i:i + 3, :2]).max() < half - 0.2 and np.hypot(*at[i, :2]) < half - 0.4]
    centre = [i for i in range(0, len(at), 3) if np.linalg.norm(at[i]) < 0.1]
    views = [(m["untrained_uvw"], m["untrained_w"], "#8d959e", "Untrained"),
             (m["trained_uvw"], m["trained_w"], COMP["b97"], "Trained")]
    gi = FIG1_GRID_INSET
    for (pts, wts, col, name), x0_ in zip(views, gi["x"]):
        b = c.inset_axes([x0_, gi["y"], gi["w"], gi["h"]], zorder=6)
        b.axis("off")
        sel = (np.abs(pts[:, 2]) < 0.45) & (wts > 1e-4) & (np.hypot(pts[:, 0], pts[:, 1]) < half)
        rr_ = np.hypot(pts[sel, 0], pts[sel, 1]) / half
        lw_ = np.clip((np.log10(wts[sel]) + 4) / 4.0, 0.0, 1.0)
        rgba = np.array([matplotlib.colors.to_rgba(col)] * sel.sum())
        rgba[:, 3] = np.clip((1 - rr_) / 0.25, 0, 1)
        b.scatter(pts[sel, 0], pts[sel, 1], s=0.5 + 2.4 * lw_, c=rgba, edgecolors="none", zorder=3, rasterized=True)
        for group, z0_, fade_ in ((first, 1.0, 0.55), (centre, 6.0, 0.0)):    # neighbours under the points
            idx = np.array([i + j for i in group for j in range(3)])
            cols = [_mix(CPK.get(int(z), "#b0b0b0"), "white", fade_) for z in az[idx]]
            bnd = [(3 * q, 3 * q + j) for q in range(len(group)) for j in (1, 2)]
            render(b, at[idx], az[idx], oriented=True, ball=0.72, bond=0.12, colors=cols, z0=z0_, layers=5, lw=0.3,
                   bonds=bnd)
        b.set_xlim(-half, half)
        b.set_ylim(-half, half)
        b.set_aspect("equal")
        c.text(x0_ + gi["w"] / 2, gi["y"] + gi["h"] + gi["label"], name, transform=c.transAxes, ha="center", va="bottom",
               fontsize=gi["fs"], color=col, zorder=8)
    # the functional of the two grids, once over both
    c.text((gi["x"][0] + gi["x"][1] + gi["w"]) / 2, gi["y"] + gi["h"] + gi["label"] + gi["line"], "ωB97X-D grid",
           transform=c.transAxes, ha="center", va="bottom", fontsize=gi["fs"], color=INK, zorder=8)
    c.annotate("", xy=(gi["x"][1] + 0.045, gi["y"] + gi["h"] / 2), xytext=(gi["x"][0] + gi["w"] - 0.045,
               gi["y"] + gi["h"] / 2), xycoords="axes fraction",
               arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=1.6, mutation_scale=10, shrinkA=0, shrinkB=0),
               zorder=9)
    # ============================================================== (c) cold-start cost against GPU4PySCF: the
    # ground-state SCF and the whole S1 force (SCF, TDA roots, analytic force) on a B200; the model also on a 32 GB
    # RTX 5090.  Beyond the frames GPU4PySCF ran, the model alone (open circles): the 162-196-atom frames and
    # 3-hydroxyflavone in water droplets of 4,000 / 7,000 / 10,511 functions.  Every point is m1_joint_6k with the
    # runtime's smooth near-null metric, on one B200 node (controls/timing_organic, f4_smooth_b200_*)
    plt.rcParams.update(R.TIMING_RC)
    plt.rcParams.update(STYLE)
    plt.rcParams.update(rc)
    timing = ROOT / "test-suite/controls/timing_organic/expected"

    def model_parts(spec):
        """{tag: (atoms, fastest ground-state part (context + SCF), fastest whole call)} of the model's files."""
        rows_ = {}
        for name in spec["model"] + ([spec["large"]] if spec["large"] else []):
            if not (timing / name).exists():
                continue
            for row in json.loads((timing / name).read_text())["rows"]:
                g_ = [c_["timing"]["context_s"] + c_["timing"]["scf_s"] for c_ in row["calls"] if "timing" in c_]
                old = rows_.get(row["tag"], (int(row["atoms"]), np.inf, np.inf))
                rows_[row["tag"]] = (int(row["atoms"]), min([old[1]] + g_),
                                     min([old[2]] + [c_["seconds"] for c_ in row["calls"]]))
        return rows_

    def teacher_parts(spec):
        """{(tag, engine): (atoms, fastest SCF, fastest whole call or None if every run failed)}."""
        rows_ = {}
        for name in spec["teacher"] + list(spec["errors"]):
            if not (timing / name).exists():
                continue
            for line in (timing / name).read_text().splitlines():
                row = json.loads(line)
                if row["engine"] not in ("teacher", "teacher_df"):
                    continue
                key = (row["tag"], row["engine"])
                old = rows_.get(key, (int(row["atoms"]), np.inf, np.inf))
                if "error" in row:
                    rows_[key] = old
                    continue
                rows_[key] = (old[0], min(old[1], row.get("timing", {}).get("scf_s", np.inf)),
                              min([old[2]] + list(row.get("seconds_all") or [row["seconds"]])))
        return rows_
    def basis_functions():
        """{tag: def2-SVPD basis functions} of the timed frames (the cost scales with these, not with the atom count:
        erythromycin, 118 atoms, has fewer than paclitaxel, 113)."""
        from pyscf import gto
        nao_ = {}
        for name in ("s1_frames_upto76.json", "s1_frames_large.json", "s1_frames_droplets.json"):
            for f_ in json.loads((timing.parent / "inputs" / name).read_text()):
                mol_ = gto.M(atom=[(int(z_), tuple(r_)) for z_, r_ in zip(f_["numbers"], f_["positions_ang"])],
                             basis="def2-svpd", spin=None, verbose=0)
                nao_[f_["tag"]] = int(mol_.nao)
        return nao_
    b200 = R.TIMING_B200
    mod, tea = model_parts(b200), teacher_parts(b200)
    alone = model_parts(dict(model=["f4_smooth_b200_large.json", "f4_smooth_b200_droplets.json"], large=None))
    nao = basis_functions()
    out["s1_frame_b200"] = dict(model={t: [v[0], v[2]] for t, v in mod.items()},
                                teacher={f"{t}:{e}": [v[0], v[2] if np.isfinite(v[2]) else None]
                                         for (t, e), v in tea.items()})
    out["cold_start_parts"] = dict(b200={t: list(v) for t, v in mod.items()})
    both = {t for (t, e), v in tea.items() if e == "teacher" and np.isfinite(v[2])}   # like for like: only systems the teacher also ran
    alone = {t: v for t, v in alone.items() if t not in both}
    out["model_alone_b200"] = {t: dict(atoms=v[0], basis_functions=nao[t], ground_s=v[1], s1_force_s=v[2])
                               for t, v in sorted(alone.items(), key=lambda kv: nao[kv[0]])}
    XC, WC = (3.82, 5.40), 1.52                    # left edges and width of the two axes of (c)
    # (left edge, column of the timings, key in numbers.json, label over the axes)
    for n_, (x0_, k_, name, part) in enumerate(((XC[0], 1, "S$_0$ SCF", "Ground-State SCF"),
                                                (XC[1], 2, "S$_1$ force", "S$_1$ Energy and Force"))):
        d = fig.add_axes(fr(x0_, yc0, WC, hc_ax))
        pts_ = sorted((nao[t], v[k_]) for t, v in mod.items() if t in both and np.isfinite(v[k_]))
        d.plot(*zip(*pts_), marker="o", ms=3.0, color=MODEL, lw=1.2)
        ext_ = [pts_[-1]] + sorted((nao[t], v[k_]) for t, v in alone.items() if np.isfinite(v[k_]))
        d.plot(*zip(*ext_), color=MODEL, lw=1.2, zorder=2)
        d.plot(*zip(*ext_[1:]), ls="none", marker="o", ms=3.0, mfc="white", mec=MODEL, mew=1.0, zorder=3)
        for eng, col, mk in (("teacher", TEACHER, "s"), ("teacher_df", REFC, "^")):
            pts_ = sorted((nao[t], v[k_]) for (t, e), v in tea.items() if e == eng and np.isfinite(v[k_]))
            if pts_:
                d.plot(*zip(*pts_), marker=mk, ms=3.0, color=col, lw=1.2)
            failed = sorted(nao[t] for (t, e), v in tea.items() if e == eng and not np.isfinite(v[2]))[:1]
            if failed and len(pts_) >= 3:   # the first out-of-memory frame, on the power law through the last three
                lx, ly = np.log(np.array(pts_[-3:], float)).T
                slope, icpt = np.polyfit(lx, ly, 1)
                yf = np.exp(icpt + slope * np.log(failed))
                d.plot([pts_[-1][0], failed[-1]], [pts_[-1][1], yf[-1]], color=col, lw=1.0, ls=":", zorder=2)
                d.scatter(failed, yf, marker="x", s=20, color=col, linewidths=1.2, zorder=4)
                d.text(failed[-1] * 1.12, yf[-1] * 1.15, "OOM", color=col, fontsize=FS - 1.5, ha="left", va="bottom")
                out.setdefault("cold_start_df_oom", {})[name] = dict(
                    basis_functions=failed, extrapolated_s=[float(v_) for v_ in yf], exponent=float(slope))
        log_axis(d, "x", [1000, 10000])
        d.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"$10^{{{np.log10(v):.0f}}}$"))
        log_axis(d, "y", [0.1, 10, 1000])
        d.set_xlim(120, 14000)
        d.set_ylim(0.05, 20000)                     # room over the curves of the left axes for their names
        d.set_xlabel("basis functions", labelpad=1.5)
        # what each axes times, over it; the header of the panel over both, one line higher
        d.annotate(part, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 3.0), textcoords="offset points",
                   ha="center", va="bottom", fontsize=FS, color=INK, fontweight="bold")
        if n_ == 0:
            d.set_ylabel("wall time (s)", labelpad=1.5)
            d.annotate("Cold start, ωB97X-D/def2-SVPD, B200", xy=((XC[1] + WC - XC[0]) / 2 / WC, 1.0),
                       xycoords="axes fraction", xytext=(0, 15.0), textcoords="offset points", ha="center",
                       va="bottom", **TTL)
            # the curves, named once in the free corner over them (top to bottom, as drawn)
            names = ((f"{EXACT}, direct", TEACHER), (f"{EXACT}, DF", REFC), (JXC, MODEL))
            for j_, (lab_, col_) in enumerate(names):
                d.annotate(lab_, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(5.0, -4.5 - 10.6 * j_),
                           textcoords="offset points", ha="left", va="top", fontsize=FS, color=col_)
        else:
            d.set_yticklabels([])
    # water MD steps (drawn in Fig. 3c): the numbers stay under this figure's key, as when its second axes drew them
    ex = REV / "water_md_step_timing" / "expected"
    bench = {t: R.load_json(ex / f"md_step_bench_{t}.json")["engines"] for t in ("w64", "w128")}
    out["m2_step"] = {}
    for tag_ in ("w64", "w128"):
        for s_ in ("s0", "s1"):
            m2s, ext = bench[tag_][f"fast_{s_}_warm"]["median_s"], bench[tag_][f"exact_{s_}_warm"]["median_s"]
            out["m2_step"][f"{tag_}_{s_}"] = dict(model=m2s, exact=ext, ratio=ext / m2s)
    fig.text(3.38 / W, (yb0 + HM) / H, "c", **LET)      # over the y label of its axes, clear of the legend of (b)
    # ============================================================== (d) the three learned terms
    e_ = canvas(fig, fr(0.0, 0.0, W, HE - 0.04))
    ye = e_.get_ylim()[1]
    e_.text(0.0, ye + 0.3, "d", **LET)
    # titles: the term in bold, how it is learned in regular weight (all bold, the three do not fit the width at FS)
    X1, X2, X3 = 2.6, 35.2, 67.6                   # left edge of the three blocks (equal thirds)
    blocks = [(X1, "b97", "Semilocal XC:", "ML Quadrature"), (X2, "j", "Coulomb:", "ML Gaussians"),
              (X3, "k", "Exchange:", "ML Hypercontraction")]
    for xb_, comp, term, how in blocks:
        t_ = e_.text(xb_, ye - 1.0, term, ha="left", va="center", fontsize=FS, color=COMP[comp], fontweight="bold")
        e_.annotate(how, xy=(1, 0.5), xycoords=t_, xytext=(3.5, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=FS, color=COMP[comp])
    for xs_ in (X2 - 0.9, X3 - 0.8):
        e_.plot([xs_, xs_], [0.4, ye - 0.4], color="#d5d5d5", lw=0.7)
    # rows, top to bottom: titles (ye - 1.0), labels of the drawings (ylab), drawings (about yi), two equation lines
    ylab = ye - 4.3
    yi = ye - 10.0                                 # centre line of the drawings
    L = [7.2, 2.8]                                 # two equation lines per term (sums carry their index below)
    # -- semilocal: the standard shells of an atom and the learned ones, deformed along each direction
    xg0, xg1, yg = 8.6, 24.0, yi + 0.5
    grid_deformation(e_, xg0, yg)
    grid_deformation(e_, xg1, yg, COMP["b97"])
    arrow(e_, xg0 + 5.0, yg - 0.4, xg1 - 5.9, yg - 0.4, color=STEEL, lw=1.6, ms=10, z=9)
    e_.text(xg0, ylab, "Standard Grid", ha="center", va="center", fontsize=FS, color="#7d858e")
    e_.text(xg1, ylab, "Learned Grid", ha="center", va="center", fontsize=FS, color=COMP["b97"])
    e_.text(X1, L[0], "$E_\\mathrm{xc}=\\sum_g\\,w_g\\,e_\\mathrm{xc}(\\rho,\\nabla\\rho)|_{\\mathbf{r}_g}$", ha="left",
            va="center", fontsize=FS + 0.5, color=INK)
    # the radius of shell k along the direction s_g: a function of the equivariant atom features h_A^lm of the network
    # contracted with the spherical harmonics of the direction (Methods, the radial map and its scores)
    e_.text(X1, L[1], "$\\mathbf{r}_g=\\mathbf{R}_A+f_k\\left(\\sum_{lm}\\,h_A^{lm}\\,Y_{lm}(\\hat{\\mathbf{s}}_g)\\right)\\,"
            "\\hat{\\mathbf{s}}_g$", ha="left", va="center", fontsize=FS, color=INK)
    from scipy.special import erf as _erf

    def kernel_inset(x0, comp, curve, label_xy, label):
        kin = e_.inset_axes([x0, yi - 3.6, 13.0, 5.6], transform=e_.transData)
        rr = np.linspace(0.02, 4.0, 300)
        kin.plot(rr, 1 / rr, color=MUTED, lw=0.8, ls="--")
        kin.plot(rr, curve(rr), color=COMP[comp], lw=1.3)
        kin.set_xlim(0, 4.0)
        kin.set_ylim(0, 2.6)
        kin.set_xticks([])
        kin.set_yticks([])
        for sp in ("top", "right"):
            kin.spines[sp].set_visible(False)
        kin.set_xlabel("$r$", fontsize=FS, labelpad=0.5, color=MUTED)
        kin.text(0.62, 2.55, "$1/r$", ha="left", va="top", fontsize=FS, color=MUTED)
        e_.text(x0 + label_xy, ylab, label, ha="left", va="center", fontsize=FS, color=COMP[comp])
    cell_sig = 2 * 0.35 ** 2                     # kappa^-2 of the sketch, in its distance units
    # -- Coulomb: Gaussian charge cells and their interaction
    jx, jy = X2 + 3.8, yi + 0.6
    gauss_cell(e_, jx, jy, 2.4, "#d6402f", peak=0.85)
    gauss_cell(e_, jx + 7.4, jy - 1.1, 2.1, "#2b6cb0", peak=0.85)
    e_.text(jx, jy, "$+$", ha="center", va="center", fontsize=FS, color="white", fontweight="bold", zorder=6)
    e_.text(jx + 7.4, jy - 1.1, "$-$", ha="center", va="center", fontsize=FS, color="white", fontweight="bold",
            zorder=6)
    e_.plot([jx + 1.2, jx + 6.2], [jy - 0.18, jy - 0.92], color=INK, lw=0.7, ls=(0, (2, 1.4)), zorder=5)
    e_.text(jx, jy - 3.4, "$q_g$", ha="center", va="center", fontsize=FS, color=INK)
    e_.text(jx + 7.4, jy - 4.1, "$q_h$", ha="center", va="center", fontsize=FS, color=INK)
    e_.text(jx + 3.7, jy + 1.4, "$v_{gh}$", ha="center", va="center", fontsize=FS, color=INK)
    kernel_inset(X2 + 15.8, "j", lambda r: _erf(r / np.sqrt(2 * cell_sig)) / r, -1.0,
                 "$v_{gh}=\\mathrm{erf}(\\kappa_{gh}\\,r)/r$")
    e_.text(X2, L[0], "$E_J=E_{J_0}+\\frac{1}{2}\\sum_{gh}\\,q_g\\,v_{gh}\\,q_h$", ha="left", va="center",
            fontsize=FS + 0.5, color=INK)
    e_.text(X2, L[1], "$q_g=w_g\\,\\delta\\rho(\\mathbf{r}_g)$", ha="left", va="center", fontsize=FS, color=INK)
    # -- exchange: the density matrix between two points, through the same cells with a range-separated kernel
    kx, ky = X3 + 3.8, yi + 0.2
    for (px, py), lab_ in (((kx, ky), "p"), ((kx + 8.6, ky - 0.7), "q")):
        gauss_cell(e_, px, py, 2.0, COMP["k"], peak=0.75)
        e_.add_patch(mpatches.Circle((px, py), 0.34, fc=COMP["k"], ec="white", lw=0.3, zorder=6))
        e_.text(px, py - 3.0, f"$\\mathbf{{r}}_{lab_}$", ha="center", va="center", fontsize=FS, color=INK)
    e_.add_patch(mpatches.FancyArrowPatch((kx + 0.3, ky + 0.9), (kx + 8.3, ky + 0.2), connectionstyle="arc3,rad=-0.5",
                                          arrowstyle="-", color=COMP["k"], lw=1.1, zorder=5))
    e_.text(kx + 4.3, ky + 4.0, "$\\rho_{pq}$", ha="center", va="center", fontsize=FS, color=COMP["k"])
    e_.plot([kx + 0.5, kx + 8.1], [ky - 0.05, ky - 0.65], color=INK, lw=0.7, ls=(0, (2, 1.4)), zorder=5)
    e_.text(kx + 4.3, ky - 1.7, "$v_{pq}$", ha="center", va="center", fontsize=FS, color=INK)
    cx_, om_ = 0.222036, 1.0                     # omega of the sketch, in its distance units
    kernel_inset(X3 + 16.6, "k", lambda r: (cx_ * _erf(r / np.sqrt(2 * cell_sig))
                                       + (1 - cx_) * _erf(r / np.sqrt(2 * cell_sig + om_ ** -2))) / r,
                 -0.8, "$v_{pq}=\\tilde w_p\\,\\tilde w_q\\,v_\\omega(r)$")
    e_.text(X3, L[0], "$E_K=E_{K_0}-\\frac{1}{4}\\sum_{pq}\\,\\rho_{pq}\\,v_{pq}\\,\\rho_{pq}$", ha="left",
            va="center", fontsize=FS + 0.5, color=INK)
    e_.text(X3, L[1], "$\\rho_{pq}=\\sum_{\\mu\\nu}\\,\\phi_\\mu(\\mathbf{r}_p)\\,\\delta P_{\\mu\\nu}\\,"
            "\\phi_\\nu(\\mathbf{r}_q)$", ha="left", va="center", fontsize=FS, color=INK)
    plt.rcParams.update(STYLE)
    save(fig, "fig1_method")
    return out


# ------------------------------------------------------------------------------------------------ figure 2
# QUEST categories of Fig. 2c, from the benchmark's own labels (nature V / R / M, transition type, special: wCT / sCT
# charge transfer); the double-excitation and fluorescence states are already excluded by status != assigned.
QUEST_CATEGORIES = (("ppi", "π→π*"), ("npi", "n→π*"), ("ryd", "Rydberg"), ("ct", "charge\ntransfer"), ("other", "other"))
QUEST_SHORT = {"ppi": "ππ*", "npi": "nπ*", "ryd": "Ryd.", "ct": "CT", "other": "other"}   # Fig. 2c tick labels
# Optional comparison data, read only when the files exist (neither is in the repository): rows of another
# transition-metal model in the format of the "tda" rows of m3_tmqm_final.json.
TM_VARIANT = PDATA / "tmqm_tda_variant.json"     # a list of rows: a further series of the orbital errors of Fig. 2c
TM_VARIANT_LABEL = "retrained J"
TM_NEW = PDATA / "tmqm_tda_new.json"           # {"tda": rows}: a second set of bars beside the model's in Fig. 2e


def quest_category(r):
    if r["special"] in ("wCT", "sCT"):
        return "ct"
    if r["nature"] == "R":
        return "ryd"
    if r["nature"] == "V" and r["type"].strip() in ("ppi", "npi"):
        return r["type"].strip()
    return "other"


def quest_states(path, more_roots=True):
    """The assigned QUEST states, each with its category and the model root matched to
    its teacher root with transition-density overlap >= 0.5.  For a state whose model root lies outside the model's
    ten lowest roots, the root of a run with more roots is used (<stem>.more_roots.csv next to `path`,
    scripts/summarize_quest_more_roots.py), so that every assigned state is counted; with more_roots=False such a
    state has no model root (model=None)."""
    path = Path(path)
    more_path = path.with_name(path.name.replace(".states.csv", ".more_roots.csv"))
    more = {(r["molecule"], r["state"], r["teacher_ev"]): r for r in csv.DictReader(open(more_path))} \
        if more_roots and more_path.exists() else {}
    rows = []
    for r in csv.DictReader(open(path)):
        if r["status"] != "assigned":
            continue
        mev = float(r["model_ev"]) if r["model_ev"] else None
        ok = mev is not None and float(r["model_overlap"] or 0.0) >= 0.5
        extra = more.get((r["molecule"], r["state"], r["teacher_ev"]))
        if not ok and extra is not None and float(extra["model_overlap"]) >= 0.5:
            mev, ok = float(extra["model_ev"]), True
        rows.append(dict(tbe=float(r["tbe"]), teacher=float(r["teacher_ev"]), model=mev if ok else None,
                         category=quest_category(r), molecule=r["molecule"], state=r["state"]))
    return rows


# UV/Vis spectra and oscillator strengths (Fig. 2g-j): singlet TDA roots with length-gauge oscillator strengths of the
# organic and transition-metal models and their teachers (scripts/uvvis_oscillators.py), written to
# tex/paper/figures/data/uvvis_spectra.json by the `extract-uvvis` subcommand.  The tmQM teacher roots are those of the
# transfer labels (10 singlets with oscillator strengths, B3LYP5/def2-TZVP, GPU4PySCF).
UVVIS = PDATA / "uvvis_spectra.json"
UVVIS_SHOW = ("pna", "porphine", "BAHYEO")        # the stacked spectra of Fig. 2d: small organic, dye, 3d complex
UVVIS_WINDOW = {"pna": (3.6, 8.1), "porphine": (1.6, 6.3), "BAHYEO": (1.0, 4.02)}   # eV, below the highest roots
UVVIS_XLIM = (1.0, 8.1)                                                             # shared energy axis of Fig. 2d
UVVIS_INSET = {"pna": (0.29, 0.22, 0.33, 0.78), "porphine": (0.0, 0.24, 0.40, 0.76),
               "BAHYEO": (0.0, 0.0, 0.27, 0.68)}           # structure insets (axes fraction) clear of the bands
FIG2_QM9 = "qm9_120482"                                     # structure inset of Fig. 2b
FIG2_GMTKN = ("G21IP/26",)                                  # structure inset of Fig. 2a: ethylene, the neutral of the
#                                                             G21IP reaction "G21IP/IP_72,26" (one of the IP bar's ten)
FIG2_TM = ("HUKGIG", "LIRQIM")
FIG2_TM_FORCES = "VENWAN"                                    # tmQM inset of Fig. 2b (a Delta-SCF force complex)
FIG2_FORCE_INSET = {"qm9": (0.045, 0.53, 0.30, 0.29), "tm": (0.69, 0.47, 0.27, 0.38)}  # axes fractions, above bars
ORBITAL_GREYS = ("#a3a3a3", "#5e5e5e")                      # Fig. 2c frontier orbitals: organic, transition metal
FIG2_FORCE_YMAX = 90.0                                      # meV/A: room for the structures above the bars
FIG2_TOP_WIDTHS = (1.0, 1.0)                                # Fig. 2a (Delta-SCF energies) : 2b (forces)
EV_KCAL = 23.060548                                         # kcal/mol per eV
# Fig. 2b: analytic UKS forces of the vertical Delta-SCF states against the teachers' analytic gradients
# (scripts/dscf_forces.py summarize: qm9_dscf_forces.json, tmqm_forces.json)
FORCES_QM9, FORCES_TM = (PDATA / f"dscf_forces_{k}.json" for k in ("qm9", "tmqm"))
UVVIS_SIGMA = 0.10                                 # Gaussian broadening (eV) of the spectra
UVVIS_ISOLATED = 0.10                              # a matched root has no other root of either engine within this (eV)


def _jsonl_rows(path):
    return {r["id"]: r for r in map(json.loads, Path(path).read_text().splitlines()) if r.get("id") and "error" not in r}


def _broadened(e, f, grid, sigma=UVVIS_SIGMA):
    """Sum of Gaussians of peak height f: an isolated band reads as its oscillator strength."""
    e, f = np.asarray(e)[:, None], np.asarray(f)[:, None]
    return (f * np.exp(-0.5 * ((grid[None] - e) / sigma) ** 2)).sum(0)


def _matched_roots(em, fm, et, ft, isolated=UVVIS_ISOLATED):
    """Root pairs in energy order (the highest root of each engine left out) whose two roots agree within `isolated`
    and have no other root of either engine within `isolated`: (e_teacher, f_teacher, e_model, f_model)."""
    em, fm, et, ft = (np.asarray(v, float) for v in (em, fm, et, ft))
    n = min(len(em), len(et)) - 1
    out = []
    for k in range(n):
        if abs(em[k] - et[k]) >= isolated:
            continue
        near_t = np.abs(np.delete(et, k) - et[k]).min() if len(et) > 1 else np.inf
        near_m = np.abs(np.delete(em, k) - em[k]).min() if len(em) > 1 else np.inf
        if min(near_t, near_m) >= isolated:
            out.append((float(et[k]), float(ft[k]), float(em[k]), float(fm[k])))
    return out


def _spectral_similarity(em, fm, et, ft, sigma=0.2):
    """Cosine similarity of the two broadened spectra below the lower of the two highest roots."""
    top = min(max(em), max(et)) - 2 * sigma
    grid = np.linspace(min(min(em), min(et)) - 3 * sigma, top, 600)
    a, b = _broadened(em, fm, grid, sigma), _broadened(et, ft, grid, sigma)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def extract_uvvis(uvvis_dir, tm_labels):
    """uvvis_spectra.json from the runs of scripts/uvvis_oscillators.py in `uvvis_dir` (showcase_{model,teacher},
    qm9_{model,teacher}, tm_model, tm_showcase_teacher .jsonl) and the tmQM transfer labels (`tm_labels`, the teacher's
    10 singlets of each held-out complex)."""
    d = Path(uvvis_dir)
    geo = json.loads((d / "geoms" / "showcase_organic.json").read_text())
    tm_geo = {g[0]: g for g in _read_extxyz_ids(SUITE / "07_tmqm" / "inputs" / "tm_tda80.extxyz")}
    sm, st = _jsonl_rows(d / "showcase_model.jsonl"), _jsonl_rows(d / "showcase_teacher.jsonl")
    tmm = _jsonl_rows(d / "tm_model.jsonl")
    tms = _jsonl_rows(d / "tm_showcase_teacher.jsonl") if (d / "tm_showcase_teacher.jsonl").exists() else {}
    show = {}
    for k in sm:
        if k in st:
            show[k] = dict(numbers=geo[k]["numbers"], positions_ang=geo[k]["positions_ang"], source=geo[k]["source"],
                           model=dict(e_ev=sm[k]["e_ev"], f=sm[k]["f"]), teacher=dict(e_ev=st[k]["e_ev"], f=st[k]["f"]))
    for k in tms:
        if k in tmm:
            show[k] = dict(numbers=tm_geo[k][1], positions_ang=np.asarray(tm_geo[k][2]).round(5).tolist(),
                           charge=tm_geo[k][3], source="test-suite/07_tmqm/inputs/tm_tda80.extxyz",
                           model=dict(e_ev=tmm[k]["e_ev"], f=tmm[k]["f"]),
                           teacher=dict(e_ev=tms[k]["e_ev"], f=tms[k]["f"]))
    sets = {}
    qm, qt = _jsonl_rows(d / "qm9_model.jsonl"), _jsonl_rows(d / "qm9_teacher.jsonl")
    orbitals = {"qm9": [[k, qt[k]["homo_ev"], qt[k]["lumo_ev"], qm[k]["homo_ev"], qm[k]["lumo_ev"]] for k in qm if k in qt]}
    if (d / "quest_model.jsonl").exists() and (d / "quest_teacher.jsonl").exists():     # roots 0: orbitals only
        um, ut = _jsonl_rows(d / "quest_model.jsonl"), _jsonl_rows(d / "quest_teacher.jsonl")
        orbitals["quest"] = [[k, ut[k]["homo_ev"], ut[k]["lumo_ev"], um[k]["homo_ev"], um[k]["lumo_ev"]]
                             for k in um if k in ut]
    pairs = {"qm9": [(k, qm[k]["e_ev"], qm[k]["f"], qt[k]["e_ev"], qt[k]["f"]) for k in qm if k in qt]}
    rows = []
    for k, r in tmm.items():
        meta = json.loads(str(np.load(Path(tm_labels) / f"{k}:tda.npz")["meta"]))
        n = len(meta["tda_singlet_ev"])
        rows.append((k, r["e_ev"][:n], r["f"][:n], meta["tda_singlet_ev"], meta["tda_singlet_oscillator"]))
    pairs["tmqm"] = rows
    for name, rr in pairs.items():
        matched, sim = [], []
        for k, em, fm, et, ft in rr:
            matched += [(k, *m) for m in _matched_roots(em, fm, et, ft)]
            sim.append(_spectral_similarity(em, fm, et, ft))
        sets[name] = dict(structures=len(rr), roots=[list(m) for m in matched], similarity=sim,
                          note="matched roots: id, e_teacher, f_teacher, e_model, f_model (eV, a.u.)")
    PDATA.mkdir(parents=True, exist_ok=True)
    UVVIS.write_text(json.dumps(dict(showcase=show, sets=sets, orbitals=orbitals, sigma_ev=UVVIS_SIGMA,
                                     isolated_ev=UVVIS_ISOLATED, orbitals_note="id, homo_teacher, lumo_teacher, "
                                     "homo_model, lumo_model (eV): QM9 test-100 (the TDA runs), QUEST molecules "
                                     "(quest_{model,teacher}.jsonl, --roots 0)",
                                     note="singlet TDA, length gauge; model: scripts/uvvis_oscillators.py model "
                                          "(m1_joint_6k, m3_joint_jlevel_w3); reference: GPU4PySCF wB97X-D/"
                                          "def2-SVPD or B3LYP5/def2-TZVP, grid level 4")))
    print("wrote", UVVIS, {k: (v["structures"], len(v["roots"])) for k, v in sets.items()})


def update_uvvis_tm(tm_model, tm_labels):
    """Replace only the tmQM parts of uvvis_spectra.json (sets.tmqm and the model spectra of the tmQM showcase
    complexes) by a new transition-metal model run (`tm_model`: scripts/uvvis_oscillators.py model .jsonl), built as
    extract_uvvis builds them; the organic parts are kept."""
    tmm = _jsonl_rows(Path(tm_model))
    d = json.loads(UVVIS.read_text())
    rows = []
    for k, r in tmm.items():
        meta = json.loads(str(np.load(Path(tm_labels) / f"{k}:tda.npz")["meta"]))
        n = len(meta["tda_singlet_ev"])
        rows.append((k, r["e_ev"][:n], r["f"][:n], meta["tda_singlet_ev"], meta["tda_singlet_oscillator"]))
    matched, sim = [], []
    for k, em, fm, et, ft in rows:
        matched += [(k, *m) for m in _matched_roots(em, fm, et, ft)]
        sim.append(_spectral_similarity(em, fm, et, ft))
    d["sets"]["tmqm"] = dict(structures=len(rows), roots=[list(m) for m in matched], similarity=sim,
                             note="matched roots: id, e_teacher, f_teacher, e_model, f_model (eV, a.u.)")
    for k, rec in d["showcase"].items():
        if k in tmm and "tm_tda80" in str(rec.get("source", "")):
            rec["model"] = dict(e_ev=tmm[k]["e_ev"], f=tmm[k]["f"])
    UVVIS.write_text(json.dumps(d))
    print("wrote", UVVIS, "tmqm:", len(rows), "structures,", len(matched), "matched roots")


def _read_extxyz_ids(path):
    from uvvis_oscillators import read_geometries     # scripts/ is on sys.path
    return read_geometries(path)


def _f_stats(roots, bright=0.01):
    r = np.array([x[1:] for x in roots], float)
    ft, fm = r[:, 1], r[:, 3]
    b = ft >= bright
    return dict(n=int(len(r)), n_bright=int(b.sum()), mae=float(np.abs(fm - ft).mean()),
                bright_median_rel=float(np.median(np.abs(fm[b] - ft[b]) / ft[b])),
                bright_r_log=float(np.corrcoef(np.log10(ft[b]), np.log10(np.maximum(fm[b], 1e-6)))[0, 1]))


def _uvvis_strip(ax, rec, window, xlim):
    """One stacked spectrum of Fig. 2d: teacher (filled curve) and model (dashed curve), broadened, inside the
    computed window `window` (below the highest roots), on the shared energy axis `xlim`."""
    em, fm = np.array(rec["model"]["e_ev"]), np.array(rec["model"]["f"])
    et, ft = np.array(rec["teacher"]["e_ev"]), np.array(rec["teacher"]["f"])
    lo, top = window
    grid = np.linspace(lo, top, 900)
    yt, ym = _broadened(et, ft, grid), _broadened(em, fm, grid)
    ax.fill_between(grid, 0, yt, color=TEACHER, alpha=0.16, lw=0, zorder=1)
    ax.plot(grid, yt, color=TEACHER, lw=1.3, zorder=2)
    ax.plot(grid, ym, color=MODEL, lw=1.0, ls="--", zorder=3)
    keep_t, keep_m = (et >= lo) & (et <= top), (em >= lo) & (em <= top)
    ymax = max(yt.max(), ym.max())                # broadened spectra only (no sticks or dots for the roots)
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 1.18 * ymax)
    step = {0: 0.1, 1: 0.5, 2: 1.0}[int(ymax > 0.6) + int(ymax > 1.5)]
    ax.set_yticks(np.arange(0, ymax + 1e-9, step) if ymax / step < 3.5 else np.arange(0, ymax + 1e-9, 2 * step))
    ax.tick_params(axis="y", labelsize=FS2)
    return dict(natoms=len(rec["numbers"]), n_model=int(keep_m.sum()), n_teacher=int(keep_t.sum()),
                window_ev=(float(lo), float(top)), similarity=_spectral_similarity(em, fm, et, ft))


def _f_stats_out(sets, out):
    """Oscillator-strength statistics of the matched isolated roots (text and caption numbers)."""
    for name in ("qm9", "tmqm"):
        out[f"uvvis_{name}"] = dict(_f_stats(sets[name]["roots"]), structures=sets[name]["structures"],
                                    similarity_median=float(np.median(sets[name]["similarity"])),
                                    similarity_p10=float(np.percentile(sets[name]["similarity"], 10)),
                                    similarity_min=float(np.min(sets[name]["similarity"])))


def _uvvis_stack(fig, spec, out):
    """Fig. 2d: the UVVIS_SHOW spectra stacked on one energy axis, each with its structure."""
    d = json.loads(UVVIS.read_text())
    sub = spec.subgridspec(len(UVVIS_SHOW), 1, hspace=0.42)
    axes = []
    for j, key in enumerate(UVVIS_SHOW):
        ax = fig.add_subplot(sub[j])
        rec = d["showcase"][key]
        out[f"uvvis_{key}"] = _uvvis_strip(ax, rec, UVVIS_WINDOW[key], UVVIS_WINDOW[key])
        structure_inset(ax, UVVIS_INSET[key], rec["positions_ang"], rec["numbers"], ball=1.0, bond=0.17, layers=5,
                        lw=0.25, pad=0.4)
        ax.tick_params(axis="x", labelsize=FS2, pad=1.5)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(1.0))
        axes.append(ax)
    axes[-1].set_xlabel("excitation energy (eV)")
    axes[len(axes) // 2].set_ylabel("oscillator strength", labelpad=9)
    lo_, hi_ = axes[-1].get_ylim()
    axes[-1].set_ylim(lo_, 1.5 * hi_)                                  # room for a one-line legend above the bands
    # short handles and no border padding: at caption size the two names fill the width of the strip
    leg = axes[-1].legend(handles=[Line2D([], [], color=TEACHER, lw=1.3, label=EXACT),
                                   Line2D([], [], color=MODEL, lw=1.0, ls="--", label=JXC)],
                          loc="upper center", ncol=2, fontsize=FS2, borderaxespad=0.25, borderpad=0.0,
                          handlelength=1.1, columnspacing=0.8, handletextpad=0.35, frameon=False)
    fig.canvas.draw()
    lb, ab = leg.get_window_extent(), axes[-1].get_window_extent()
    if lb.x0 < ab.x0 or lb.x1 > ab.x1 or lb.y1 > ab.y1:
        print("  Fig. 2d: the legend leaves its strip")
    _f_stats_out(d["sets"], out)
    return axes


ORBITAL_SET_LABEL = {"quest": "QUEST", "qm9": "QM9 test"}


def _orbital_errors(out):
    """Frontier-orbital errors (eV, model − teacher): organic model on the QM9 test-100 (uvvis_spectra.json
    'orbitals') and transition-metal model on the 80 tmQM test complexes (m3_tmqm_final.json 'tda')."""
    rows = {}
    if UVVIS.exists():
        sets_ = json.loads(UVVIS.read_text()).get("orbitals", {})
        for key in ("quest", "qm9"):                         # the QUEST molecules when they have been run
            if sets_.get(key):
                a = np.array([r[1:] for r in sets_[key]], float)          # homo_t, lumo_t, homo_m, lumo_m
                h, l_ = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
                rows["organic"], rows["set"] = dict(HOMO=h, LUMO=l_, gap=l_ - h), key
                break
    return rows


# Fig. 2: what each panel extrapolates to beyond the closed-shell ground-state training data
# One colour code in all of Fig. 2: the kind of state.  Bars, dots and series take the strong colour, the tags and the
# banner its tint; grey = closed-shell ground state (trained).  Organic vs transition metal is told by the group labels
# (GMTKN55 / QM9 / QUEST vs tmQM), never by colour; orange stays the teacher (2d).
STATE_COLOUR = {"trained": REFC, "excited": MODEL, "redox": GREEN, "spin": VIOLET}
EXTRAPOLATION = {"excited": ("Excited States", "#d6e6fb"), "redox": ("Oxidation States", "#d5ecda"),
                 "spin": ("Spin States", "#e3d9f6")}


def _badges(ax, kinds, y=1.035, size=FS2):
    """Coloured extrapolation tags at the top right above an axes (Fig. 2), right to left."""
    prev = None
    for kind in reversed(kinds):
        text, fc = EXTRAPOLATION[kind]
        bb = dict(boxstyle="round,pad=0.22,rounding_size=0.35", fc=fc, ec="none")
        if prev is None:
            prev = ax.text(1.0, y, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=size, color=INK,
                           bbox=bb, zorder=9)
        else:
            prev = ax.annotate(text, xy=(0, 0), xycoords=prev, xytext=(-5.5, 0), textcoords="offset points",
                               ha="right", va="bottom", fontsize=size, color=INK, bbox=bb, zorder=9)


def _panel_title(ax, text, x=0.0, y=1.035, size=FS2):
    return ax.text(x, y, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=size, fontweight="bold",
                   color=INK, zorder=9)


def _fig2_banner(fig, rect):
    """The message of Fig. 2: closed-shell ground states (the training data) -> the kinds of state tested, which the
    models never saw, separated by slashes."""
    ax = fig.add_axes(rect)
    ax.axis("off")
    kw = dict(va="center", fontsize=FS2, fontweight="bold", color=INK, zorder=3)
    prev = ax.text(0.003, 0.5, "Closed-Shell Ground States", ha="left", transform=ax.transAxes,
                   bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.5", fc="#e4e4e4", ec="none"), **kw)
    prev = ax.annotate("\u2192", xy=(1, 0.5), xycoords=prev, xytext=(7, 0), textcoords="offset points", ha="left",
                       va="center", fontsize=FS2 + 4, color=INK)
    for k, kind in enumerate(("excited", "redox", "spin")):
        text, fc = EXTRAPOLATION[kind]
        if k:
            prev = ax.annotate("/", xy=(1, 0.5), xycoords=prev, xytext=(7, 0), textcoords="offset points", ha="left",
                               **kw)
        prev = ax.annotate(text, xy=(1, 0.5), xycoords=prev, xytext=(7, 0), textcoords="offset points",
                           ha="left", bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.5", fc=fc, ec="none"), **kw)


def fig2():
    plt.rcParams.update(FIG2_RC)
    try:
        return _fig2()
    finally:
        plt.rcParams.update(STYLE)


def _fig2():
    fig = plt.figure(figsize=(W, 8.0))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.12, 1.2, 0.8], wspace=0.85, hspace=0.45, left=0.085, right=0.985,
                          top=0.905, bottom=0.055)
    _fig2_banner(fig, [0.012, 0.952, 0.976, 0.04])
    out = {}
    # (b) forces, model against teacher, bar = pooled RMSE over Cartesian components (value under the state label).
    # QM9 test-100: S0, S1, S2 (a state within 0.2 eV of another root counts with its cluster average) and the
    # vertical Delta-SCF states at the neutral geometry (cation, anion, triplet; analytic UKS forces from the
    # teacher's state); tmQM: S0 of the 50 ground-state test complexes and the Delta-SCF states of the 46 complexes
    # of (a).  Bars in STATE_COLOUR (grey: ground state, trained).
    tm = R.load_json(PDATA / "m3_tmqm_final.json")
    top = gs[0, :].subgridspec(1, 2, width_ratios=FIG2_TOP_WIDTHS, wspace=0.33)
    a = fig.add_subplot(top[1])
    base = SUITE / "00_qm9_test100" / "expected"
    ground = R.load_json(base / "m1_qm9_test100_ground.json")
    clus = R.load_json(base / "m1_qm9_test100_state_clusters.json")["clusters"]
    s0 = np.array([r["linear"]["force_rmse_mev_per_ang"] for r in ground])
    s0_pool = R.pooled([r["linear"]["force_sq_sum"] for r in ground], [r["linear"]["force_count"] for r in ground])
    cols = [("S$_0$", s0, s0_pool, "qm9", "trained")]
    for st in (1, 2):
        rows = [e for e in clus["rows"] if e["complete"] and e["state"] == st]
        iso = [len(e["cluster"]) == 1 for e in rows]
        f = np.array([e["state_rmse"] if i else e["average_rmse"] for e, i in zip(rows, iso)])
        pool = R.pooled([e["sq_state"] if i else e["sq_average"] for e, i in zip(rows, iso)], [e["count"] for e in rows])
        cols.append((f"S$_{st}$", f, pool, "qm9", "excited"))
        out[f"qm9_S{st}_molecules"] = len(rows)
    dscf_kinds = (("D$_0^+$", "redox"), ("D$_0^-$", "redox"), ("T$_1$", "spin"))   # cation, anion, triplet
    if FORCES_QM9.exists():
        dq = R.load_json(FORCES_QM9)
        for kind, (lab_, shade) in zip(("cation", "anion", "triplet"), dscf_kinds):
            f = np.array([r["rmse_mev_ang"] for r in dq["rows"] if r["kind"] == kind])
            cols.append((lab_, f, dq["summary"][kind]["pooled_rmse_mev_ang"], "qm9", shade))
            out[f"qm9_{kind}_force"] = dict(pooled=dq["summary"][kind]["pooled_rmse_mev_ang"], n=int(f.size))
    tg = tm["ground"]
    f = np.array([r["force_rmse_mev_per_ang"] for r in tg])
    n3 = np.array([3 * r["natoms"] for r in tg])
    cols.append(("S$_0$", f, float(np.sqrt((f ** 2 * n3).sum() / n3.sum())), "tm", "trained"))
    out["tm_S0_force"] = dict(pooled=cols[-1][2], n=int(f.size))
    if FORCES_TM.exists():
        dt = R.load_json(FORCES_TM)
        good = [s_ for s_ in dt["states"] if s_["converged"] or s_["residual"] < 3e-5]   # dscf_forces.ACCEPT_RESIDUAL
        for kind, (lab_, shade) in zip(("ox", "red", "triplet"), dscf_kinds):
            f = np.array([s_["rmse_mev_ang"] for s_ in good if s_["kind"] == kind])
            cols.append((lab_, f, dt["summary"][kind]["pooled_rmse_mev_ang"], "tm", shade))
            out[f"tm_{kind}_force"] = dict(pooled=dt["summary"][kind]["pooled_rmse_mev_ang"], n=int(f.size))
    xs = [j if c_[3] == "qm9" else j + 0.6 for j, c_ in enumerate(cols)]
    for x, (lab_, f, pool, grp, shade) in zip(xs, cols):
        col = STATE_COLOUR[shade]
        a.bar(x, pool, 0.62, color=col, lw=0, zorder=2)
    a.axvline(0.5 * (max(x for x, c_ in zip(xs, cols) if c_[3] == "qm9")
                     + min(x for x, c_ in zip(xs, cols) if c_[3] == "tm")), color=LIGHT, lw=0.7, ls=(0, (2, 2)),
              zorder=0)
    for grp, lab_ in (("qm9", "QM9 test"), ("tm", "tmQM test")):
        xg = [x for x, c_ in zip(xs, cols) if c_[3] == grp]
        a.text(0.5 * (xg[0] + xg[-1]), 0.97, lab_, ha="center", va="top", fontsize=FS2, color=INK, zorder=5,
               transform=a.get_xaxis_transform())
    a.set_ylim(0, FIG2_FORCE_YMAX)
    # labelled as (a) and (c): value above each bar, number of structures under the state label (no room for
    # parentheses at 9 pt with ten columns, so (a) has none either)
    a.set_xticks(xs, [c_[0] for c_ in cols], fontsize=FS2)
    a.tick_params(axis="x", length=0, pad=2.5)
    for x, c_ in zip(xs, cols):
        a.text(x, c_[2] + 1.2, f"{c_[2]:.0f}", ha="center", va="bottom", fontsize=FS2, color=INK, zorder=4)
        a.annotate(f"{len(c_[1])}", xy=(x, 0), xycoords=("data", "axes fraction"), xytext=(0, -16.5),
                   textcoords="offset points", ha="center", va="top", fontsize=FS2, color=INK)
    a.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    a.set_ylabel("force RMSE (meV/Å)")
    qg = json.loads((SUITE / "00_qm9_test100" / "inputs" / "qm9_test100_geometries.json").read_text())[FIG2_QM9]
    structure_inset(a, FIG2_FORCE_INSET["qm9"], qg["positions_ang"], qg["numbers"], ball=1.0, bond=0.17, layers=5,
                    lw=0.25, pad=0.3)
    fg = read_extxyz(SUITE / "07_tmqm" / "inputs" / "tm_dscf42.extxyz", FIG2_TM_FORCES)
    structure_inset(a, FIG2_FORCE_INSET["tm"], fg[0], fg[1], ball=1.0, bond=0.17, layers=5, lw=0.22, pad=0.3)
    _panel_title(a, "Forces", x=-0.235)           # title over the y-label gap, so the three tags fit beside it
    _badges(a, ["excited", "redox", "spin"])
    letter(a, "b", dx=-0.29, dy=1.03)
    out["forces"] = {f"{c_[3]}:{c_[0]}": float(c_[2]) for c_ in cols}
    # ---- transition-metal results shared by a, c, e
    tda = [r for r in tm["tda"] if "error" not in r]
    var = {r["code"]: r for r in R.load_json(TM_VARIANT) if "error" not in r} if TM_VARIANT.exists() else {}
    # (c) mean absolute model − teacher errors: QUEST excitation energies by category (organic model), frontier
    # orbital energies of the QM9 test molecules (organic) and the tmQM test complexes (transition metal)
    b = fig.add_subplot(gs[1, 0:4])
    qb = SUITE / "01_quest" / "expected"
    spin = {"singlets": quest_states(qb / "singlet_k12.states.csv"),
            "triplets": quest_states(qb / "triplet_k12.states.csv")}
    width, counts = 0.34, {}

    def bar(x, m, col, hatch=False, w=width):
        b.bar(x, m, w * 0.92, color="white" if hatch else col, edgecolor=col, lw=0.7,
              hatch="//////" if hatch else None, zorder=3)
        b.text(x, m + 0.0015, f"{m:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=FS2, color=INK,
               rotation=90, zorder=4)

    for k, (cat, _) in enumerate(QUEST_CATEGORIES):
        for sp, off in (("singlets", -0.5), ("triplets", 0.5)):
            rows = [r for r in spin[sp] if r["category"] == cat]
            v = [r["model"] - r["teacher"] for r in rows if r["model"] is not None]
            counts[(cat, sp)] = len(rows)
            if v:
                m = R.mae(v)
                bar(k + off * width, m, STATE_COLOUR["excited" if sp == "singlets" else "spin"])
                out[f"quest_{cat}_{sp}_model_mae"] = m
            out[f"quest_{cat}_{sp}_teacher_mae"] = R.mae([r["teacher"] - r["tbe"] for r in rows]) if rows else None
    for sp, rows in spin.items():
        mt = [r["model"] - r["teacher"] for r in rows if r["model"] is not None]
        tt = [r["teacher"] - r["tbe"] for r in rows]
        out[f"quest_{sp}"] = dict(model_teacher_mae=R.mae(mt), model_teacher_rmse=R.rms(mt), n=len(mt),
                                  teacher_tbe_mae=R.mae(tt), teacher_tbe_rmse=R.rms(tt), n_teacher=len(tt))
    orb = _orbital_errors(out)
    n_quest = len({r["molecule"] for sp in spin.values() for r in sp})
    tm_orb = {lab_: np.array([r[key] for r in tda if r.get(key) is not None])
              for key, lab_ in (("homo_error_ev", "HOMO"), ("lumo_error_ev", "LUMO"), ("gap_error_ev", "gap"))}
    series = ([("organic", orb["organic"], ORBITAL_GREYS[0])] if "organic" in orb else []) + [("tm", tm_orb,
                                                                                          ORBITAL_GREYS[1])]
    if var:
        series.append(("variant", {lab_: np.array([r[key] for r in var.values() if r.get(key) is not None])
                                   for key, lab_ in (("homo_error_ev", "HOMO"), ("lumo_error_ev", "LUMO"),
                                                     ("gap_error_ev", "gap"))}, VARIANT))
    x0 = len(QUEST_CATEGORIES) + 0.3
    w_o = width if len(series) == 2 else 0.24
    offs = np.linspace(-0.5, 0.5, len(series)) * (w_o if len(series) == 2 else 2 * w_o)
    for j, lab_ in enumerate(("HOMO", "LUMO", "gap")):
        for (tag, vals, col), dx in zip(series, offs):
            m = R.mae(vals[lab_])
            bar(x0 + j + dx, m, col, w=w_o)
            out[{"organic": f"{orb.get('set', 'qm9')}_{lab_}_mae", "tm": f"tm_{lab_}_mae",
                 "variant": f"tm_{lab_}_mae_variant"}[tag]] = m
    b.axvline(x0 - 0.65, color=LIGHT, lw=0.7, ls=(0, (2, 2)), zorder=0)
    b.set_ylim(0, 0.115)
    b.set_xlim(-0.55, x0 + 2.5)
    n_org = len(orb["organic"]["HOMO"]) if "organic" in orb else 0
    b.set_xticks(list(range(len(QUEST_CATEGORIES))) + [x0, x0 + 1, x0 + 2],
                 [QUEST_SHORT[cat] for cat, _ in QUEST_CATEGORIES] + ["HOMO", "LUMO", "gap"], fontsize=FS2)
    b.set_ylabel("mean absolute error (eV)")
    b.text((len(QUEST_CATEGORIES) - 1) / 2, 0.111, "excitation energies, QUEST", ha="center", va="top",
           fontsize=FS2, color=INK)
    b.text(x0 + 1, 0.111, "frontier orbitals", ha="center", va="top", fontsize=FS2, color=INK)
    span = x0 + 2.5 + 0.55
    leg = b.legend(handles=[mpatches.Patch(color=STATE_COLOUR["excited"],
                                           label=f"singlets ({out['quest_singlets']['n']})"),
                            mpatches.Patch(color=STATE_COLOUR["spin"], label=f"triplets ({out['quest_triplets']['n']})")],
                   loc="upper left", bbox_to_anchor=(0.0, 0.92), ncol=2, fontsize=FS2, handlelength=1.4,
                   columnspacing=1.0, borderaxespad=0.3, frameon=False)
    b.add_artist(leg)
    handles = [mpatches.Patch(color=ORBITAL_GREYS[0],
                              label=f"{ORBITAL_SET_LABEL.get(orb.get('set'), 'QM9 test')} ({n_org})"),
               mpatches.Patch(color=ORBITAL_GREYS[1], label=f"tmQM test ({tm_orb['HOMO'].size})")]
    if var:
        handles.append(mpatches.Patch(color=VARIANT, label=TM_VARIANT_LABEL))
    b.legend(handles=handles, loc="upper left", bbox_to_anchor=((x0 - 0.55 + 0.55) / span, 0.92), ncol=1,
             fontsize=FS2, handlelength=1.4, borderaxespad=0.3, frameon=False)
    out["quest_molecules"] = n_quest
    _panel_title(b, "Excitation and orbital energies")
    _badges(b, ["excited", "spin"])
    letter(b, "c", dx=-0.13, dy=1.03)
    # (a) dSCF energies, model against teacher: GMTKN55 ionization energies and electron affinities of molecules
    # (organic model, open-shell runtime) and the vertical ionization potential E(N-1) - E(N), electron affinity E(N) - E(N+1) and
    # singlet-triplet gap E(T) - E(S) of the held-out tmQM complexes from the teacher's converged state
    c = fig.add_subplot(top[0])
    groups = []
    for sub_, lab_ in (("G21IP", "IP"), ("G21EA", "EA")):       # the molecular reactions; the atoms are in fig9
        v = np.array([r["error_ev"] for r in gmtkn_reactions() if r["subset"] == sub_ and not r["atomic"]])
        groups.append((lab_, v, STATE_COLOUR["redox"]))
        out[f"gmtkn_{sub_}_mad"] = R.mae(v * EV_KCAL)
        out[f"gmtkn_{sub_}_n"] = int(v.size)
    for kind, lab_, sign in (("ox", "IP", 1.0), ("red", "EA", -1.0), ("triplet", "$\\Delta E_\\mathrm{ST}$", 1.0)):
        states = [r["states"][kind] for r in tm["dscf_teacher"] if "error" not in r and kind in r.get("states", {})]
        good = R.dscf_good([dict(s_) for s_ in states], kind)
        v = sign * np.array([s_["delta_error_ev"] for s_ in good])
        groups.append((lab_, v, STATE_COLOUR["spin" if kind == "triplet" else "redox"]))
        out[f"tm_dscf_{kind}_mae"] = R.mae(v)
        out[f"tm_dscf_{kind}_n"] = int(v.size)
    xs = [0, 1, 2.45, 3.45, 4.45]
    for x, (lab_, v, col) in zip(xs, groups):
        m = R.mae(v)
        c.bar(x, m, 0.62, color=col, lw=0, zorder=2)
        c.text(x, m + 0.002, f"{m:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=FS2, color=INK, zorder=4,
               bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    c.axvline(1.725, color=LIGHT, lw=0.7, ls=(0, (2, 2)), zorder=0)
    c.set_xticks(xs, [f"{g_[0]}\n{g_[1].size}" for g_ in groups], fontsize=FS2)
    c.set_xlim(-0.6, 5.05)
    c.set_ylim(0, 0.16)                           # small bars under large structures, as in (b)
    c.set_yticks([0.0, 0.05, 0.10, 0.15], ["0.00", "0.05", "0.10", "0.15"])
    c.set_ylabel("mean absolute error (eV)")
    # the subsets of the two bars on a second line (on one line the label is wider than its two bars)
    c.text(0.5, 0.97, "Molecular\nG21IP/G21EA", ha="center", va="top", fontsize=FS2, color=INK, linespacing=1.15,
           transform=c.get_xaxis_transform())
    c.text(3.45, 0.97, "tmQM test", ha="center", va="top", fontsize=FS2, color=INK, transform=c.get_xaxis_transform())
    gm = json.loads((SUITE / "02_gmtkn55_ipea" / "inputs" / "gmtkn55_ipea_hcnof_20261010.json").read_text())
    sp_ = gm["species"][FIG2_GMTKN[0]]
    structure_inset(c, [0.115, 0.485, 0.16, 0.29], sp_["positions_ang"], sp_["numbers"], ball=1.0, bond=0.17,
                    layers=5, lw=0.25, pad=0.3)
    dg = read_extxyz(SUITE / "07_tmqm" / "inputs" / "tm_dscf42.extxyz", FIG2_TM[1])
    structure_inset(c, [0.41, 0.47, 0.48, 0.35], dg[0], dg[1], ball=1.0, bond=0.17, layers=5, lw=0.22, pad=0.3)
    _panel_title(c, "ΔSCF energies", x=-0.11)
    _badges(c, ["redox", "spin"])
    letter(c, "a", dx=-0.2, dy=1.03)
    # (d) UV/Vis spectra, stacked
    if UVVIS.exists():
        axes = _uvvis_stack(fig, gs[1, 4:6], out)
        _panel_title(axes[0], "UV/Vis", y=1.06)
        _badges(axes[0], ["excited"], y=1.06)
        letter(axes[0], "d", dx=-0.13, dy=1.06)
    # (e) TDA singlets and triplets per metal as bars; when TM_NEW exists, the model's bars are pale and the rows of
    # TM_NEW are drawn beside them in full colour
    e = fig.add_subplot(gs[2, 0:6])
    present = [mm for mm in R.METALS if any(r["metal"] == mm for r in tda)]
    new = {r["code"]: r for r in R.load_json(TM_NEW)["tda"] if "error" not in r} if TM_NEW.exists() else {}

    def errors(rows, kind):
        return np.concatenate([np.array(r[f"model_{kind}_ev"]) - np.array(r[f"teacher_{kind}_ev"]) for r in rows])
    series = [("singlets", STATE_COLOUR["excited"], False), ("triplets", STATE_COLOUR["spin"], False)]
    if new:
        series = [(k_, _mix(c_, "white", 0.55), False) for k_, c_, _ in series] + [(k_, c_, True) for k_, c_, _ in series]
        series = [series[0], series[2], series[1], series[3]]          # S model, S TM_NEW, T model, T TM_NEW
    wb = 0.8 / len(series)
    top_ = 0.0
    for i, metal in enumerate(present):
        rr_ = [r for r in tda if r["metal"] == metal]
        for k, (kind, col, is_new) in enumerate(series):
            v = R.mae(errors([new[r["code"]] for r in rr_ if r["code"] in new] if is_new else rr_, kind))
            x_ = i + (k - (len(series) - 1) / 2) * wb
            e.bar(x_, v, width=wb * 0.94, color=col, lw=0)
            e.text(x_, v + 0.003, f"{v:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=FS2, color=INK,
                   rotation=90)
            top_ = max(top_, v)
    e.set_xticks(range(len(present)),
                 [f"{mm} ({sum(r['metal'] == mm for r in tda)})" for mm in present], fontsize=FS2)
    e.set_xlim(-0.6, len(present) - 0.4)
    e.set_ylim(0, top_ * (1.62 if new else 1.9))
    e.set_ylabel("MAE (eV)")
    e.set_yticks([0, 0.05, 0.10])
    sall, tall = errors(tda, "singlets"), errors(tda, "triplets")
    out["tm_singlets_mae"], out["tm_triplets_mae"] = R.mae(sall), R.mae(tall)
    if new:
        snew, tnew = errors(list(new.values()), "singlets"), errors(list(new.values()), "triplets")
        out["tm_singlets_new_mae"], out["tm_triplets_new_mae"] = R.mae(snew), R.mae(tnew)
        labels = [f"S$_1$–S$_{{10}}$ old: {R.mae(sall):.3f}", f"new: {R.mae(snew):.3f} eV",
                  f"T$_1$–T$_5$ old: {R.mae(tall):.3f}", f"new: {R.mae(tnew):.3f} eV"]
    else:
        labels = [f"S$_1$–S$_{{10}}$: MAE {R.mae(sall):.3f} eV ({sall.size} roots)",
                  f"T$_1$–T$_5$: MAE {R.mae(tall):.3f} eV ({tall.size} roots)"]
    e.legend(handles=[mpatches.Patch(color=c_, label=l_) for (_, c_, _), l_ in zip(series, labels)],
             loc="upper right", fontsize=FS2, handletextpad=0.3, ncol=len(series), borderaxespad=0.3,
             columnspacing=0.9, handlelength=1.0)
    tg = read_extxyz(SUITE / "07_tmqm" / "inputs" / "tm_tda80.extxyz", FIG2_TM[0])
    structure_inset(e, [0.03, 0.52, 0.13, 0.42], tg[0], tg[1], rot=(0, 40, 0), ball=1.0, bond=0.17, layers=5,
                    lw=0.22, pad=0.3)
    _panel_title(e, f"TDA excitation energies by metal, tmQM test ({len(tda)} complexes)")
    _badges(e, ["excited", "spin"])
    letter(e, "e", dx=-0.065, dy=1.03)
    save(fig, "fig2_accuracy")
    return out


# ------------------------------------------------------------------------------------------------ figure 5 (Methods)
# M2 cost per MD step: the matched-policy H200 benches (controls/water_md_step_timing/expected/md_step_bench_*.json; model
# and exact functional in one job on one H200, the same ASPC warm start on both sides, setup included) and CP2K 8.1 on
# one 48-core Xeon 6342 node at the teacher settings with in-core integrals (W64: S0 42 s, S1 128 s per MD step).
CP2K_STEP_W64 = {"s0": 42.0, "s1": 128.0}
GPU_STYLE = {"B200": ("o", "#1f6fd1"), "H200": ("s", "#6a4bc4"), "RTX 5090": ("D", "#17a589")}




BASIS_TRANSFER = PDATA / "basis_transfer_m1.json"      # scripts/controls_m1_basis_transfer.py summary
BASIS_TICKS = (("def2-svp", "SVP"), ("def2-svpd", "SVPD"), ("def2-tzvp", "TZVP"), ("def2-tzvpd", "TZVPD"))
BASIS_TERMS = (("xc", "semilocal", COMP["b97"], "o"), ("j", "Coulomb", COMP["j"], "s"), ("k", "exchange", COMP["k"], "D"))


def fig6():
    """Methods figure (Fig. 8 of the paper), one column: the organic JXCNet, unchanged, in AO basis sets other than its
    training basis (def2-SVPD), against the reference functional in each basis.  a: the operator error of each learned
    term at the reference density and of the self-consistent Fock matrix (occupied-virtual block); b: orbital and
    excitation energies; c: ground-state forces.  Ground-state quantities are grey and excited states blue, as in
    Fig. 2."""
    plt.rcParams.update(STYLE)
    plt.rcParams.update(CAPTION_RC)
    d = json.loads(BASIS_TRANSFER.read_text())
    runs, terms = d["runs"], d.get("terms", {})
    bases = [(b, t) for b, t in BASIS_TICKS if b in runs]
    x = np.arange(len(bases))
    trained = [b for b, _ in bases].index(d["training_basis"])
    fig = plt.figure(figsize=(W_COL, 5.0))
    gs = fig.add_gridspec(3, 1, left=0.185, right=0.97, top=0.95, bottom=0.135, hspace=0.36)
    a, b, c = (fig.add_subplot(gs[i, 0]) for i in range(3))
    mark = dict(ms=4.6, lw=1.2, mew=0.7, zorder=3, clip_on=False)

    def column(key, source=runs):
        return np.array([_dig(source.get(name, {}), key) for name, _ in bases], dtype=float)

    # a: occupied-virtual operator error, per term (teacher density) and of the self-consistent Fock matrix
    for key, name, color, marker in BASIS_TERMS:
        a.plot(x, column((key, "ov_mha"), terms), color=color, marker=marker, mec="white", label=name, **mark)
    a.plot(x, column(("ov_mha",)), color=INK, marker="^", mec="white", label="Fock matrix", **mark)
    a.set_ylabel("OV error (mHa)")
    a.legend(loc="upper left", fontsize=FS2, labelspacing=0.15, borderaxespad=0.25, ncol=2, columnspacing=0.8,
             handlelength=1.3, handletextpad=0.4)
    title(a, "Operators", "QM9, per term and total", loc="above", size=FS2, sub_size=FS2)
    # b: orbital energies and the lowest singlet excitation energies
    ground, excited = STATE_COLOUR["trained"], STATE_COLOUR["excited"]      # the colour code of Fig. 2
    b.plot(x, column(("homo_error_rms_ev",)), color=ground, marker="o", mec="white", label="HOMO", **mark)
    b.plot(x, column(("lumo_error_rms_ev",)), color=ground, marker="o", mfc="white", mec=ground, ls="--", label="LUMO",
           **mark)
    b.plot(x, column(("roots_nondegenerate", "root_rms_ev")), color=excited, marker="^", mec="white",
           label="S$_1$–S$_5$", **mark)
    b.set_ylabel("RMS error (eV)")
    b.legend(loc="upper left", fontsize=FS2, labelspacing=0.15, borderaxespad=0.25, ncol=3, columnspacing=0.8,
             handlelength=1.9, handletextpad=0.4)
    title(b, "Energies", "QM9, orbitals and excitations", loc="above", size=FS2, sub_size=FS2)
    # c: ground-state forces
    force = column(("s0_force_rmse_mev_per_ang",))
    c.plot(x, force, color=ground, marker="o", mec="white", **mark)
    for xi, v in zip(x, force):                                              # the values, as in the bars of Fig. 2
        c.annotate(f"{v:.0f}", (xi, v), xytext=(0, 5.5), textcoords="offset points", ha="center", va="bottom",
                   fontsize=FS2, color=INK)
    c.set_ylabel("RMSE (meV/Å)")
    title(c, "Forces", "QM9, ground state", loc="above", size=FS2, sub_size=FS2)
    for ax, s_ in zip((a, b, c), "abc"):
        ax.axvspan(trained - 0.36, trained + 0.36, color=GRIDC, lw=0, zorder=0)
        ax.set_xlim(-0.45, len(bases) - 0.55)
        ax.set_ylim(0, ax.get_ylim()[1] * (1.42 if ax is not c else 1.24))
        ax.set_xticks(x, [""] * len(x) if ax is not c else
                      [t + ("\n(training)" if i == trained else "") for i, (_, t) in enumerate(bases)])
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
        letter(ax, s_, dx=-0.225, dy=1.03)
    c.set_xlabel("AO basis set (def2)")
    out = {name: dict(molecules=runs[name]["molecules"],
                      **{k: runs[name][k] for k in ("s0_force_rmse_mev_per_ang", "ov_mha", "oo_mha", "low_vv_mha",
                                                    "homo_error_rms_ev", "lumo_error_rms_ev", "homo_error_mean_ev",
                                                    "lumo_error_mean_ev", "gap_error_rms_ev", "s1_root_rms_ev")},
                      roots_rms_ev=runs[name]["roots_nondegenerate"]["root_rms_ev"],
                      roots=runs[name]["roots_nondegenerate"]["states"],
                      terms_ov_mha={k: terms[name][k]["ov_mha"] for k in ("xc", "j", "k")} if name in terms else None,
                      terms_molecules=terms[name]["molecules"] if name in terms else None,
                      chart_overlap_relative_error=_dig(terms, (name, "chart", "overlap_relative_error")))
           for name, _ in bases}
    save(fig, "fig6_basis")
    return out


def _dig(data, keys):
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return np.nan
        data = data[key]
    return data


# ------------------------------------------------------------------------------------------------ figures 3 and 4: data
# Run directory of the application extract (`extract-apps`): the periodic model's hydrated-electron trajectories
# (test 06: trajectory.xyz every step, md.jsonl with the electron centre and
# radius of gyration every 10 steps).
# Two trajectories whose mechanism is the same in the model and the deposited run: 44 (HAT, cavity; 14.5 and 15 fs)
# and 0 (PCET; 220 and 301.5 fs). Steps: the start, 10 fs, and the crossing mark (gap below 0.2 eV).
HE_SNAPSHOTS = ((44, "HAT", (0, 20, 29)), (0, "PCET", (0, 20, 440)))
HATC, PCC = "#3182bd", "#fd8d3c"          # mechanism colours (HAT, PCET)


def _xyz_frames(path, steps):
    """Positions (Å) of the requested steps of an extended-XYZ trajectory (`step=` in the comment line)."""
    lines, out, i = Path(path).read_text().splitlines(), {}, 0
    while i < len(lines):
        n = int(lines[i])
        step = int(re.search(r"step=(\d+)", lines[i + 1]).group(1))
        if step in steps:
            rows = [ln.split() for ln in lines[i + 2:i + 2 + n]]
            out[step] = ([r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]))
        i += n + 2
    return out


def extract_applications(esmd_dir):
    """Extract of Fig. 3 (written to tex/paper/figures/data): two hydrated-electron trajectories of the periodic
    model at three times each, with the excited electron's radius of gyration at the start and at every crossing
    (numbers of the text)."""
    PDATA.mkdir(parents=True, exist_ok=True)
    sym = {"H": 1, "C": 6, "N": 7, "O": 8}
    strips = []
    for tid, mech, steps in HE_SNAPSHOTS:
        run = Path(esmd_dir) / f"traj_{tid}"
        md = {r["step"]: r for r in map(json.loads, (run / "md.jsonl").read_text().splitlines())}
        fr = _xyz_frames(run / "trajectory.xyz", set(steps))
        strips.append(dict(
            trajectory=tid, mechanism=mech, numbers=[sym[x] for x in fr[steps[0]][0]], cell_ang=12.42,
            crossing_mark=json.loads((run / "CROSSED_MARK").read_text()),
            frames=[dict(step=s, time_fs=md[s]["time_fs"], positions_ang=np.round(fr[s][1], 3).tolist(),
                         electron_centre_ang=md[s]["electron_centre_angstrom"],
                         electron_rg_ang=md[s]["electron_rg_angstrom"], radical_oxygen=md[s]["radical_oxygen"])
                    for s in steps]))
    # the excited electron's radius of gyration at the start and at the crossing mark, by the model's mechanism
    rows = R.load_json(SUITE / "06_hydrated_electron" / "final_mechanism_c2oo_20261027.json")["paired"]["rows"]
    rg = dict(start=[], HAT=[], PCET=[])
    for q in rows:
        run = Path(esmd_dir) / f"traj_{q['id']}"
        md = {r["step"]: r for r in map(json.loads, (run / "md.jsonl").read_text().splitlines())}
        rg["start"].append(md[0]["electron_rg_angstrom"])
        if q["model"][0] is not None:
            mark = md[json.loads((run / "CROSSED_MARK").read_text())["step"]]
            assert abs(mark["time_fs"] - q["model"][2]) < 1e-6
            rg[q["model"][0]].append(mark["electron_rg_angstrom"])
    summary = {k: dict(n=len(v), median=float(np.median(v)), q25=float(np.percentile(v, 25)),
                       q75=float(np.percentile(v, 75)), min=float(np.min(v)), max=float(np.max(v)))
               for k, v in rg.items()}
    (PDATA / "he_snapshots.json").write_text(json.dumps(dict(
        strips=strips, electron_rg_summary_ang=summary,
        note="water model, trajectories of test 06 (traj_<id>): positions, and the electron "
             "centre and radius of gyration of the excited (upper) SOMO; electron_rg_summary_ang: over the 101 starts "
             "(start) and at the crossing mark of the model's HAT and PCET crossings")))
    print("wrote", PDATA / "he_snapshots.json")


# ------------------------------------------------------------------------------------------------ figure 4 (molecular)
PT, PT_LABEL = "m1pt", f"PT {JXC}"       # the proton-transfer model: its file key in tests 3 and 4, and its legend label
DYN_STYLE = [("teacher", TEACHER, "-", "o", EXACT), (PT, MODEL, "-", "s", PT_LABEL),
             ("m1", VARIANT, "--", "^", f"base {JXC}")]
DYN_STYLE_FIG4 = [(k, c, ls, mk, {PT: f"{JXC} + fine-tune", "m1": JXC}.get(k, lab))
                  for k, c, ls, mk, lab in DYN_STYLE]              # main-text legends: no code names
FIG4_MOL_SCALE = 0.118                    # inches per Å of the structure insets of Fig. 4a-c
NB = SUITE / "04_nonadiabatic" / "expected"
# Methyl salicylate: paired trajectories behind Fig. 4b.  Both models and the teacher have 192 (the 64 starts of
# ms_conditions.json and the 128 of ms_conditions_reserved.json).
MS_PAIRS = {PT: 192, "m1": 192}


def _ms_summary(key):
    return R.load_json(NB / f"ms_{key}_ktsh_summary_{MS_PAIRS[key]}.json")


def _esipt_scan(ax, key, out):
    """S1-relaxed scan of methyl salicylate: the reference, the fine-tuned model (PT) and the organic model."""
    base = SUITE / "03_espt" / "expected"
    lim = (-0.85, 0.85) if key == "ms" else (-0.85, 1.05)
    runs = {k: R.load_json(base / f"{key}_{k}_vs_teacher.json") for k in (PT, "m1")}
    t = runs[PT]["teacher"]
    dd, yy = np.array(t["scan_d"]), np.array(t["scan_s1_rel_ev"])
    sel = (dd >= lim[0]) & (dd <= lim[1])
    ax.plot(dd[sel], yy[sel], color=TEACHER, lw=1.5, marker="o", ms=2.6, zorder=3)
    for k, col, ls, mk in ((PT, MODEL, "-", "s"), ("m1", VARIANT, "--", "^")):
        mdl = runs[k]["model"]
        dm, ym = np.array(mdl["scan_d"]), np.array(mdl["scan_s1_rel_ev"])
        sm = (dm >= lim[0]) & (dm <= lim[1])
        ax.plot(dm[sm], ym[sm], color=col, ls=ls, lw=1.0, marker=mk, ms=2.4, zorder=4)
        out[f"{key}_{k}_barrier"] = mdl["scan_barrier_ev"]
    out[f"{key}_teacher_barrier"] = t["scan_barrier_ev"]
    zero(ax)
    geo = R.load_json(SUITE / "03_espt" / "inputs" / "espt_methyl_salicylate_enol.json")
    hb = (geo["roles"]["h"], geo["roles"]["o_carbonyl"])
    if key == "ms":
        ax.set_ylim(-0.012, 0.262)
        ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
        structure_inset_scaled(ax, (0.79, 0.82), geo["positions_ang"], geo["numbers"], FIG4_MOL_SCALE, hbond=hb,
                               rot=(0, 0, 0))
    else:
        ax.set_ylim(-0.42, 0.33)
        structure_inset(ax, [0.61, 0.60, 0.38, 0.30], geo["positions_ang"], geo["numbers"], hbond=hb)
    ax.set_xlabel(r"$d = r_\mathrm{OH} - r_\mathrm{H\cdots O}$ (Å)")
    ax.set_ylabel("S$_1$ energy (eV)")
    b_ = runs[PT]["model"]["scan_barrier_ev"]
    out[f"{key}_barrier_pt"] = b_
    if key == "ms":
        ax.legend(handles=[Line2D([], [], color=c_, ls=ls_, marker=m_, ms=2.6, lw=1.0, label=l_)
                           for _, c_, ls_, m_, l_ in DYN_STYLE], loc="upper left", fontsize=FS2, labelspacing=0.15,
                  borderaxespad=0.3, handlelength=1.6)


def _pyrazine(d):
    """Active-state populations of pyrazine in κTSH (64 trajectories per engine from the same Wigner samples): the
    teacher and the organic model, with binomial 95% intervals at 20, 40, 60 and 80 fs; states labelled inside the
    axes."""
    pyr = R.load_json(NB / "pyrazine_ktsh_summary.json")
    states = [((3, 4), "S$_3$+S$_4$", RED), ((2,), "S$_2$", GREEN), ((1,), "S$_1$", VIOLET)]
    engines = [(pyr["teacher"], "-", 1.5, -1.3), (pyr["model"], "--", 1.2, 1.3)]
    for blk, ls, lw, off in engines:
        time = np.array(blk["time_fs"])
        act = np.array(blk["active_fraction"])
        n = blk["trajectories"]
        for idx, lab, col in states:
            frac = act[:, list(idx)].sum(1)
            d.plot(time, frac, color=col, ls=ls, lw=lw)
            for tt in (20, 40, 60, 80):
                k = int(np.argmin(np.abs(time - tt)))
                se = np.sqrt(frac[k] * (1 - frac[k]) / n)
                d.errorbar(tt + off, frac[k], yerr=1.96 * se, color=col, lw=0.8, capsize=1.5, fmt="none")
    # state labels inside the axes, in the free band under the curves
    for y_, (idx, lab, col) in zip((0.012, 0.375, 0.69), states):
        d.text(99.0, y_, lab, color=col, fontsize=FS2, va="bottom", ha="right", fontweight="bold")
    d.legend(handles=[Line2D([], [], color=MUTED, ls="-", lw=1.5, label=EXACT),
                      Line2D([], [], color=MUTED, ls="--", lw=1.2, label=JXC)],
             loc="upper right", fontsize=FS2, handlelength=1.8, labelspacing=0.2, borderaxespad=0.2, frameon=False)
    d.set_xlim(0, 100)
    d.set_xticks([0, 25, 50, 75, 100])
    d.set_ylim(0, 1.08)
    d.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    pz = R.load_json(SUITE / "04_nonadiabatic" / "inputs" / "pyrazine_conditions.json")
    structure_inset_scaled(d, (0.275, 0.84), pz["x0_ang"], pz["numbers"], FIG4_MOL_SCALE, ball=1.0, bond=0.17,
                           layers=5, lw=0.25, pad=0.45)      # the nitrogen atoms at the top and bottom need the room
    d.set_xlabel("time (fs)")
    d.set_ylabel("population")
    half = lambda blk: float(np.array(blk["time_fs"])[np.argmax(np.array(blk["active_fraction"])[:, [3, 4]].sum(1) < 0.5)])  # noqa: E731
    return dict(bright_half_fs=dict(teacher=half(pyr["teacher"]), model=half(pyr["model"])))


def _ms_keto(e, out):
    """Methyl salicylate, paired trajectories (MS_PAIRS): keto* population (bars: bootstrap 95% intervals) of the
    teacher and the proton-transfer model, and of the base model on its starts."""
    ms = {k: _ms_summary(k) for k in (PT, "m1")}
    teacher = ms[PT]["teacher"]
    for key, col, ls, mk, lab in DYN_STYLE:
        blk = teacher if key == "teacher" else ms[key]["model"]
        e.plot(blk["time_fs"], blk["keto_fraction"], color=col, ls=ls, lw=1.2, label=lab)
        # bars for all three engines, side by side; the base model's a little lighter
        off, alpha = {"teacher": (-3, 1.0), PT: (0, 1.0), "m1": (3, 0.6)}[key]
        for tt in (50, 100, 150, 200):
            lo, hi = blk["ci95"][f"keto{tt}"]
            k = int(np.argmin(np.abs(np.array(blk["time_fs"]) - tt)))
            e.errorbar(tt + off, blk["keto_fraction"][k],
                       yerr=[[blk["keto_fraction"][k] - lo], [hi - blk["keto_fraction"][k]]], color=col,
                       lw=0.8, capsize=1.5, fmt="none", alpha=alpha)
        out[f"ms_{key}_esipt_fraction"] = float(np.isfinite(R.esipt_times(blk)).mean())
    e.set_xlim(0, 206)
    e.set_ylim(0, 1.0)
    e.set_xlabel("time (fs)")
    e.set_ylabel("keto* population")
    e.legend(loc="upper left", fontsize=FS2, labelspacing=0.2, borderaxespad=0.2, frameon=False)
    ms_ = R.load_json(SUITE / "04_nonadiabatic" / "inputs" / "ms_start_geometry.json")
    structure_inset_scaled(e, (0.76, 0.80), ms_["positions_ang"], ms_["numbers"], FIG4_MOL_SCALE, ball=1.0, bond=0.17,
                           layers=5, lw=0.25)


def _wilson(k, n, z=1.96):
    """Wilson 95% interval of a binomial proportion k/n (arrays)."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def _ms_paired_stats(out):
    """Methyl salicylate: first-ESIPT times of the proton-transfer model against the teacher on the starts where both
    transfer (numbers of the text)."""
    blk = _ms_summary(PT)
    tm, tt_ = R.esipt_times(blk["model"]), R.esipt_times(blk["teacher"])
    both = np.isfinite(tm) & np.isfinite(tt_)
    out["ms_both"], out["ms_median_diff"] = int(both.sum()), float(np.median(tm[both] - tt_[both]))


def _ms_first_esipt_stats(out):
    """Methyl salicylate, paired trajectories (MS_PAIRS): median time of the first ESIPT and the fraction
    transferred within 200 fs for the teacher, the fine-tuned model and the organic model, and the organic model
    against the teacher on its own starts (numbers of the text)."""
    ms = {k: _ms_summary(k) for k in (PT, "m1")}
    for key in ("teacher", PT, "m1"):
        blk = ms[PT]["teacher"] if key == "teacher" else ms[key]["model"]
        out[f"ms_{key}_esipt_median_fs"] = float(np.nanmedian(R.esipt_times(blk)))
    out["ms_pairs"] = dict(MS_PAIRS)
    out["ms_paired_ci"] = ms[PT]["paired"]["ci95"]["esipt"]
    out["ms_paired_keto_ci"] = {t: ms[PT]["paired"]["ci95"][f"keto{t}"] for t in (50, 100, 150, 200)}
    base, ref = ms["m1"]["model"], ms["m1"]["teacher"]
    out["ms_m1_paired_ci"] = ms["m1"]["paired"]["ci95"]["esipt"]
    out["ms_m1_teacher_esipt_fraction"] = float(np.isfinite(R.esipt_times(ref)).mean())
    out["ms_m1_teacher_esipt_median_fs"] = float(np.nanmedian(R.esipt_times(ref)))
    out["ms_m1_max_keto_difference"] = float(np.max(np.abs(np.array(base["keto_fraction"]) - np.array(ref["keto_fraction"]))))


def fig4():
    """Nonadiabatic dynamics with the organic model: surface hopping of pyrazine (a; teacher and organic model) and
    the keto* population of methyl salicylate (b; teacher, organic model and its proton-transfer fine-tune).  The
    S1-relaxed scan of methyl salicylate is the Methods figure fig7."""
    global DYN_STYLE
    saved = DYN_STYLE
    DYN_STYLE = DYN_STYLE_FIG4
    fig = plt.figure(figsize=(W, 3.22))
    H = fig.get_size_inches()[1]
    gs = fig.add_gridspec(1, 2, wspace=0.26, left=0.085, right=0.985, top=1 - 0.66 / H, bottom=0.47 / H)
    _trained_banner(fig, [0.012, 1 - 0.33 / H, 0.976, 0.26 / H], "Ground States",
                    ["Excited-State Dynamics"])
    out = {}
    a = fig.add_subplot(gs[0, 0])
    out["pyrazine"] = _pyrazine(a)
    _panel_title(a, "Pyrazine")
    letter(a, "a", dx=-0.17, dy=1.03)
    b = fig.add_subplot(gs[0, 1])
    _ms_keto(b, out)
    _panel_title(b, "Methyl salicylate, keto*")
    letter(b, "b", dx=-0.15, dy=1.03)
    _ms_first_esipt_stats(out)
    _ms_paired_stats(out)
    DYN_STYLE = saved
    save(fig, "fig4_molecular")
    return out


def fig7():
    """Methods figure (Fig. 9 of the paper), one column: S1-relaxed scan of methyl salicylate along the
    proton-transfer coordinate for the reference, the organic model and its proton-transfer fine-tune; the barriers go
    to numbers.json."""
    global DYN_STYLE
    saved = DYN_STYLE
    DYN_STYLE = DYN_STYLE_FIG4
    plt.rcParams.update(STYLE)
    plt.rcParams.update(CAPTION_RC)
    fig = plt.figure(figsize=(W_COL, 2.75))
    gs = fig.add_gridspec(1, 1, left=0.185, right=0.97, top=0.905, bottom=0.175)
    out = {}
    a = fig.add_subplot(gs[0, 0])
    _esipt_scan(a, "ms", out)
    _panel_title(a, "Methyl salicylate, S$_1$ barrier")
    DYN_STYLE = saved
    save(fig, "fig7_esipt")
    return out


def fig8():
    """Methods figure, one column: learned grids against standard grids for the transition-metal model (a; 50 tmQM
    validation complexes, controls/grids_transition_metal) and the water model (b; 11 W64 frames,
    tex/paper/figures/data/m2_a1.json), drawn as Fig. 1b: force RMSE of each learned term at the teacher density
    against points per atom, the trained grid as a star and the standard grids as the lowest error reached up to each
    size (transition metals: PySCF Treutler-Becke and NWChem-pruned grids, with fixed points for J, and untrained
    n_r x n_Omega charts for K; water: the best standard grid of any radial rule, pruning and inner-shell removal)."""
    plt.rcParams.update(STYLE)
    plt.rcParams.update(CAPTION_RC)
    fig = plt.figure(figsize=(W_COL, 4.35))
    gs = fig.add_gridspec(2, 1, left=0.185, right=0.97, top=0.925, bottom=0.115, hspace=0.42)
    out = {}

    def envelope(pts):
        """(points per atom, error) of the grids that lower the error reached so far, by increasing size."""
        x, y = np.array(sorted(pts)).T
        best = np.minimum.accumulate(y)
        keep = np.r_[True, best[1:] < best[:-1]]
        return x[keep], y[keep]

    def draw(ax, series, labels, ylim, yticks):
        for comp, pts, (x1, y1) in series:
            x, y = envelope(pts)
            ax.plot(x, y, color=COMP[comp], lw=1.0, alpha=0.9, zorder=2)
            ax.scatter(x, y, s=8, facecolor="white", edgecolor=COMP[comp], linewidths=0.8, zorder=3)
            ax.scatter([x1], [y1], s=62, marker="*", color=COMP[comp], edgecolor="white", linewidths=0.5, zorder=6)
            text_, fx, fy, ha_ = labels[comp]
            ax.text(x1 * fx, y1 * fy, text_, ha=ha_, va="center", fontsize=FS2 + 1, color=COMP[comp],
                    fontweight="bold")
        log_axis(ax, "x", [100, 300, 1000, 3000, 10000])
        log_axis(ax, "y", yticks)
        ax.set_xlim(70, 16000)
        ax.set_ylim(*ylim)
        ax.set_ylabel("force error (meV/Å)", labelpad=1.5)

    # a: transition metals
    tm = R.load_json(REV / "grids_transition_metal/expected/m3_a1_summary.json")
    standard = {"b97": ("treutler_lebedev", "nwchem_pruned"),
                "j": ("treutler_lebedev_fixed_points", "nwchem_pruned_fixed_points"), "k": ("cold",)}
    series = []
    for comp in ("b97", "k", "j"):
        pts = [(g["points_per_atom"], g["force_rmse_mev_per_ang"]) for g in tm
               if g["component"] == comp and g["family"] in standard[comp] and g["force_rmse_mev_per_ang"] > 0]
        tr = [g for g in tm if g["component"] == comp and g["family"] == "trained"][0]
        series.append((comp, pts, (tr["points_per_atom"], tr["force_rmse_mev_per_ang"])))
        out[f"tm_{comp}"] = dict(points_per_atom=tr["points_per_atom"], force=tr["force_rmse_mev_per_ang"])
    a = fig.add_subplot(gs[0, 0])
    draw(a, series, {"b97": ("$V^\\mathrm{xc}$", 0.82, 0.8, "right"), "j": ("$J$", 1.0, 0.5, "center"),
                     "k": ("$K$", 1.3, 1.0, "left")}, (1.2, 1500), [3, 10, 30, 100, 300, 1000])
    _panel_title(a, "Transition metals, 50 tmQM complexes")
    letter(a, "a", dx=-0.225, dy=1.03)
    a.legend(handles=[Line2D([], [], ls="", marker="*", ms=9, color=INK, label="learned grids"),
                      Line2D([], [], ls="-", marker="o", ms=3.2, mfc="white", color=INK, label="standard grids")],
             loc="upper right", borderaxespad=0.3, handletextpad=0.3, handlelength=1.4, labelspacing=0.2,
             fontsize=FS2)
    # b: water
    m2 = R.load_json(PDATA / "m2_a1.json")
    best = "best standard (any radial scheme, pruning, inner-shell removal)"
    series = []
    for comp, key, spec in (("b97", "semilocal", "trained_o12h5a146d31"), ("k", "exchange", "xchart_o8h4a50")):
        pts = [(r_["points_per_atom"], r_["value"]) for r_ in m2[key]["pareto_force"][best]]
        tr = [s_ for s_ in m2[key]["specs"] if s_["spec"] == spec][0]
        series.append((comp, pts, (tr["points_per_atom"], tr["force_rmse_mev_per_ang"])))
        out[f"water_{comp}"] = dict(points_per_atom=tr["points_per_atom"], force=tr["force_rmse_mev_per_ang"])
    b = fig.add_subplot(gs[1, 0])
    draw(b, series, {"b97": ("$V^\\mathrm{xc}$", 1.0, 0.36, "center"), "k": ("$K$", 1.0, 0.36, "center")},
         (0.6, 6000), [1, 10, 100, 1000])
    _panel_title(b, "Water, 11 W64 configurations")
    letter(b, "b", dx=-0.225, dy=1.03)
    b.set_xlabel("points per atom", labelpad=1.5)
    save(fig, "fig8_grids")
    return out






def gmtkn_reactions(summary=None):
    """The G21IP and G21EA reactions of test 2 (species of H, C, N, O and F): the model's dSCF reaction energy minus
    that of its reference functional (eV), and whether the reaction is that of a single atom.  `summary`: the summary
    of another model's run (default: the organic model, 02_gmtkn55_ipea/expected/summary_dscf_v1.json)."""
    suite = SUITE / "02_gmtkn55_ipea"
    manifest = json.loads((suite / "inputs" / "gmtkn55_ipea_hcnof_20261010.json").read_text())
    species = {r["id"]: [manifest["species"][s] for s in r["species"]] for r in manifest["reactions"]}
    rows = []
    for r in R.load_json(summary or suite / "expected" / "summary_dscf_v1.json")["reactions"]:
        if r["subset"] in ("G21IP", "G21EA") and "model" in r:
            sp = species[r["id"]]
            atomic = all(len(s["numbers"]) == 1 for s in sp)
            rows.append(dict(id=r["id"], subset=r["subset"], atomic=atomic, symbol=sp[0]["symbols"][0] if atomic else "",
                             error_ev=(r["model"] - r["teacher"]) / EV_KCAL))
    return rows


# One S0 energy + force against machine-learned interatomic potentials (scripts/time_s0_mlip_cost.py):
# (key, file in timing_organic/expected, label, colour, marker)
MLIP_COST = REV / "timing_organic" / "expected"
MLIP_COST_ENGINES = (("jxcnet", "f4_s0_jxcnet_b200.json", JXC, MODEL, "o"),
                     ("equiformer", "f4_s0_equiformer_v3_b200.json", "EquiformerV3", VIOLET, "s"),
                     ("mace", "f4_s0_mace_polar_1_l_b200.json", "MACE-POLAR-1-L", GREEN, "^"))
MLIP_COST_WARM = False        # also draw JXCNet with the SCF started from the converged density (dashed)


def fig_mlip_cost():
    """Methods cost figure, one column: wall time of one ground-state (S0) energy + force on one B200 against the number
    of atoms, on the frames of Fig. 1c (controls/timing_organic/inputs: 10-196-atom organic molecules and
    3-hydroxyflavone in 91 / 168 / 258 waters).  JXCNet (the organic model, m1_joint_6k): SCF from the free-atom guess
    and the analytic force; EquiformerV3: an interatomic potential with the architecture and execution settings of the
    JXCNet trunk (random weights, the official energy head summed over atoms, autograd forces); MACE-POLAR-1-L through
    mace-torch's calculator.  Each point is the fastest of the timed calls after an untimed warm-up call."""
    plt.rcParams.update(STYLE)
    plt.rcParams.update(CAPTION_RC)
    data = {}
    for key, name, *_ in MLIP_COST_ENGINES:
        path = MLIP_COST / name
        if path.exists():
            data[key] = json.loads(path.read_text())
    missing = [name for key, name, *_ in MLIP_COST_ENGINES if key not in data]
    if missing:
        print("  fig_mlip_cost: no data yet,", ", ".join(missing))
        return dict(missing=missing)
    out = dict(gpu={k: d.get("gpu") for k, d in data.items()}, git={k: d.get("git") for k, d in data.items()})
    fig = plt.figure(figsize=(W_COL, 3.1))
    ax = fig.add_gridspec(1, 1, left=0.185, right=0.965, top=0.83, bottom=0.155).subplots()
    times = {}
    for key, _, lab, col, mk in MLIP_COST_ENGINES:
        rows = [r for r in data[key]["rows"] if "seconds_min" in r]
        pts = sorted((r["atoms"], r["seconds_min"]) for r in rows)
        times[key] = {r["tag"]: (r["atoms"], r["seconds_min"]) for r in rows}
        ax.plot(*zip(*pts), marker=mk, ms=3.2, lw=1.2, color=col, label=lab, zorder=3)
        failed = sorted(r["atoms"] for r in data[key]["rows"] if "seconds_min" not in r)
        out[key] = dict(seconds_min={r["tag"]: r["seconds_min"] for r in rows}, failed=failed,
                        peak_gib={r["tag"]: max((c["peak_gib"] or 0) for c in r["calls"]) for r in rows})
        if key == "jxcnet":
            warm = sorted((r["atoms"], r["warm_seconds_min"]) for r in rows if "warm_seconds_min" in r)
            out[key]["warm_seconds_min"] = {r["tag"]: r["warm_seconds_min"] for r in rows if "warm_seconds_min" in r}
            if MLIP_COST_WARM and warm:
                ax.plot(*zip(*warm), marker=mk, ms=3.0, lw=1.0, ls="--", color=col, mfc="white", mec=col, zorder=3,
                        label=f"{JXC}, warm start")
        else:
            out[key]["info"] = data[key].get("engine_info")
    for key in ("equiformer", "mace"):           # JXCNet time over the potential's time, frame by frame
        ratio = {t: times["jxcnet"][t][1] / v[1] for t, v in times[key].items() if t in times["jxcnet"]}
        out[f"jxcnet_over_{key}"] = dict(min=float(min(ratio.values())), max=float(max(ratio.values())), frames=ratio)
    log_axis(ax, "x", [10, 30, 100, 300, 1000])
    log_axis(ax, "y", [0.01, 0.1, 1, 10, 100])
    ax.set_xlim(7.5, 1250)
    ax.set_xlabel("atoms")
    ax.set_ylabel("wall time (s)")
    ax.legend(loc="upper left", fontsize=FS2, handlelength=1.6, labelspacing=0.25, borderaxespad=0.3)
    # header: what is timed and the GPU (bold), the frames (those of Fig. 1c) underneath
    ax.text(0.0, 1.115, "S$_0$ Energy + Force, One B200", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=FS2, fontweight="bold", color=INK)
    ax.text(0.0, 1.03, "Organic Molecules and Water Droplets", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=FS2, color=MUTED)
    save(fig, "fig_mlip_cost")
    return out


# Label controls of the organic model (controls/label_sets): the recipe of the organic model with a loss on the sum
# of the three learned terms only.  (key, directory under expected/ or None for the organic model itself, legend, colour)
LABEL_SETS = REV / "label_sets" / "expected"
LABEL_SERIES = (("jxcnet", None, JXC, MODEL), ("total_efo", "total_efo", "energy, force, Fock", VARIANT),
                ("total_ef", "total_ef", "energy, force", YELLOW))


def _label_set_files(folder):
    if folder is None:                  # the organic model: the files of Fig. 2
        b, q = SUITE / "00_qm9_test100" / "expected", SUITE / "01_quest" / "expected"
        return dict(ground=b / "m1_qm9_test100_ground.json", clusters=b / "m1_qm9_test100_state_clusters.json",
                    dscf=FORCES_QM9, gmtkn=None, singlets=q / "singlet_k12.states.csv",
                    triplets=q / "triplet_k12.states.csv", orbitals=None)
    d = LABEL_SETS / folder
    return dict(ground=d / "qm9_test100_ground.json", clusters=d / "qm9_test100_state_clusters.json",
                dscf=d / "dscf_forces_qm9.json", gmtkn=d / "gmtkn55_summary.json",
                singlets=d / "quest_singlet_k12.states.csv", triplets=d / "quest_triplet_k12.states.csv",
                orbitals=d / "quest_orbitals.jsonl")


def label_set_stats():
    """The statistics of Fig. 2a-c for the organic model and the two label controls, each (value, n), every one over
    the same structures and states for the three models: an open-shell state enters where the SCF of all three
    converged, and a QUEST state where all three have a matching root among their computed roots (no run with more
    roots exists for the controls)."""
    files = {key: _label_set_files(folder) for key, folder, *_ in LABEL_SERIES}
    out = {key: {} for key in files}
    for key, f in files.items():
        ground = [r["linear"] for r in R.load_json(f["ground"])]
        out[key]["S0"] = (R.pooled([r["force_sq_sum"] for r in ground], [r["force_count"] for r in ground]), len(ground))
        clus = R.load_json(f["clusters"])["clusters"]
        for st in (1, 2):               # as Fig. 2b: a state within 0.2 eV of another root counts with its group average
            rows = [e for e in clus["rows"] if e["complete"] and e["state"] == st]
            sq = [e["sq_state"] if len(e["cluster"]) == 1 else e["sq_average"] for e in rows]
            out[key][f"S{st}"] = (R.pooled(sq, [e["count"] for e in rows]), len(rows))
        for sub, lab_ in (("G21IP", "IP"), ("G21EA", "EA")):
            v = [r["error_ev"] for r in gmtkn_reactions(f["gmtkn"]) if r["subset"] == sub and not r["atomic"]]
            out[key][lab_] = (R.mae(v), len(v))
    forces = {key: {r["id"]: r for r in R.load_json(f["dscf"])["rows"]} for key, f in files.items()}
    for kind, lab_ in (("cation", "D0+"), ("anion", "D0-"), ("triplet", "T1")):
        ids = [i for i, r in forces["jxcnet"].items() if r["kind"] == kind and all(i in v for v in forces.values())]
        for key, rows in forces.items():
            out[key][lab_] = (R.pooled([rows[i]["rmse_mev_ang"] ** 2 * 3 * rows[i]["natoms"] for i in ids],
                                       [3 * rows[i]["natoms"] for i in ids]), len(ids))
            out[key][f"{lab_} all"] = (R.pooled([r["rmse_mev_ang"] ** 2 * 3 * r["natoms"] for r in rows.values()
                                                 if r["kind"] == kind],
                                                [3 * r["natoms"] for r in rows.values() if r["kind"] == kind]),
                                       sum(r["kind"] == kind for r in rows.values()))
    for sp in ("singlets", "triplets"):
        err = {key: {(r["molecule"], r["state"], r["teacher"]): r["model"] - r["teacher"]
                     for r in quest_states(f[sp], more_roots=False) if r["model"] is not None}
               for key, f in files.items()}
        common = set.intersection(*(set(v) for v in err.values()))
        for key, v in err.items():
            out[key][sp] = (R.mae([v[k] for k in common]), len(common))
            out[key][f"{sp} matched"] = (R.mae(list(v.values())), len(v))
    ref = {r[0]: r[1:] for r in json.loads(UVVIS.read_text())["orbitals"]["quest"]}   # homo_t, lumo_t, homo_m, lumo_m
    for key, f in files.items():
        if f["orbitals"] is None:
            a = np.array([[v[0], v[1], v[2], v[3]] for v in ref.values()], float)
        else:
            rows = [r for i, r in _jsonl_rows(f["orbitals"]).items() if "homo_ev" in r and i in ref]
            a = np.array([[ref[r["id"]][0], ref[r["id"]][1], r["homo_ev"], r["lumo_ev"]] for r in rows], float)
        h, l_ = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
        for lab_, v in (("HOMO", h), ("LUMO", l_), ("gap", l_ - h)):
            out[key][lab_] = (R.mae(v), int(v.size))
    return out


def fig_label_controls():
    """Methods figure (Fig. 7 of the paper), one column: the organic panels of Fig. 2a-c for the organic model and two
    controls trained with the same recipe (data, updates, architecture, overlap term) on the labels of the sum of the
    three learned terms only: the energy, the fixed-density force and the Fock blocks of the sum, or the energy and
    the force alone.  Bars in the order of the legend; the value is written above each bar and the number of
    reactions, structures or states under each label (label_set_stats: the same ones for the three models)."""
    plt.rcParams.update(STYLE)
    plt.rcParams.update(CAPTION_RC)
    stats = label_set_stats()
    fig = plt.figure(figsize=(W_COL, 4.75))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.0, 0.9], hspace=0.72, left=0.175, right=0.985, top=0.95,
                          bottom=0.078)
    wb = 0.27

    def bars(ax, xs, keys, labels, fmt, pad):
        for x, k in zip(xs, keys):
            for j, (key, _, _, col) in enumerate(LABEL_SERIES):
                v = stats[key][k][0]
                ax.bar(x + (j - 1) * wb, v, wb * 0.9, color=col, lw=0, zorder=3)
                ax.text(x + (j - 1) * wb, v + pad, fmt(v), ha="center", va="bottom", fontsize=FS2, color=INK,
                        rotation=90, zorder=4)
            # the number of reactions, structures or states under the label, as in Fig. 2
            ax.annotate(f"{stats['jxcnet'][k][1]}", xy=(x, 0), xycoords=("data", "axes fraction"), xytext=(0, -15.0),
                        textcoords="offset points", ha="center", va="top", fontsize=FS2, color=INK)
        ax.set_xticks(xs, labels, fontsize=FS2)
        ax.tick_params(axis="x", length=0, pad=2.5)

    def small(v):
        return f"{v:.3f}".lstrip("0")

    def head(ax, text, char):
        _panel_title(ax, text, x=-0.115, y=1.05)
        letter(ax, char, dx=-0.215, dy=1.05)

    # (a) Delta-SCF energies: GMTKN55 molecular ionization energies and electron affinities; the legend beside them
    a = fig.add_subplot(gs[0])
    bars(a, [0, 1], ["IP", "EA"], ["IP", "EA"], small, 0.003)
    a.set_xlim(-0.62, 4.38)
    a.set_ylim(0, 0.29)                           # room for the two-line label above the value labels
    a.set_yticks([0.0, 0.10, 0.20], ["0.00", "0.10", "0.20"])
    a.set_ylabel("MAE (eV)")
    a.text(0.5, 0.985, "Molecular\nG21IP/G21EA", ha="center", va="top", fontsize=FS2, color=INK, linespacing=1.15,
           transform=a.get_xaxis_transform())
    a.legend(handles=[mpatches.Patch(color=col, label=lab_) for _, _, lab_, col in LABEL_SERIES], loc="center left",
             bbox_to_anchor=(0.44, 0.5), fontsize=FS2, handlelength=1.3, labelspacing=0.4, borderaxespad=0.0,
             title="Training Labels", alignment="left")
    head(a, "ΔSCF energies", "a")
    # (b) forces on the QM9 test molecules
    b = fig.add_subplot(gs[1])
    bars(b, range(6), ["S0", "S1", "S2", "D0+", "D0-", "T1"],
         ["S$_0$", "S$_1$", "S$_2$", "D$_0^+$", "D$_0^-$", "T$_1$"], lambda v: f"{v:.1f}" if v < 100 else f"{v:.0f}", 3.0)
    b.set_xlim(-0.62, 5.62)
    b.set_ylim(0, 175)
    b.set_yticks([0, 50, 100, 150])
    b.set_ylabel("RMSE (meV/Å)")
    b.text(0.025, 0.95, "QM9 test", ha="left", va="top", fontsize=FS2, color=INK, transform=b.transAxes)
    head(b, "Forces", "b")
    # (c) QUEST excitation energies (singlets and triplets) and frontier orbital energies
    c = fig.add_subplot(gs[2])
    bars(c, [0, 1, 2.3, 3.3, 4.3], ["singlets", "triplets", "HOMO", "LUMO", "gap"], ["S", "T", "HOMO", "LUMO", "gap"],
         small, 0.002)
    c.axvline(1.65, color=LIGHT, lw=0.7, ls=(0, (2, 2)), zorder=0)
    c.set_xlim(-0.62, 4.92)
    c.set_ylim(0, 0.108)
    c.set_yticks([0.0, 0.05, 0.10], ["0.00", "0.05", "0.10"])
    c.set_ylabel("MAE (eV)")
    c.text(0.5, 0.95, "QUEST", ha="center", va="top", fontsize=FS2, color=INK, transform=c.get_xaxis_transform())
    c.text(3.3, 0.95, "frontier orbitals", ha="center", va="top", fontsize=FS2, color=INK,
           transform=c.get_xaxis_transform())
    head(c, "Excitation and orbital energies", "c")
    save(fig, "fig_label_controls")
    return stats




# ------------------------------------------------------------------------------------------------ figure 3 (condensed phase)
def draw_water_box(ax, path):
    """The W64 cell viewed along z: whole molecules (each H with its nearest O), clipped to the cell."""
    z = json.loads(Path(path).read_text())
    pos, num, cell = np.array(z["positions_ang"]), np.array(z["numbers"]), np.diag(np.array(z["cell_ang"]))
    pos = pos - np.floor(pos / cell) * cell
    oxy = np.nonzero(num == 8)[0]
    whole, bonds = pos.copy(), []
    for h in np.nonzero(num == 1)[0]:
        dv = pos[h] - pos[oxy]
        dv -= np.round(dv / cell) * cell
        o = oxy[np.argmin(np.linalg.norm(dv, axis=1))]
        whole[h] = pos[o] + dv[np.argmin(np.linalg.norm(dv, axis=1))]
        bonds.append((int(o), int(h)))
    n0 = len(ax.patches)
    render(ax, whole, num, oriented=True, bonds=bonds, fade=0.35, ball=1.15, bond=0.2, layers=6, lw=0.3)
    clip = mpatches.Rectangle((0, 0), cell[0], cell[1], transform=ax.transData)
    for p_ in ax.patches[n0:]:
        p_.set_clip_path(clip)
    ax.add_patch(mpatches.Rectangle((0, 0), cell[0], cell[1], fill=False, ec=INK, lw=0.8, zorder=40))
    ax.set_xlim(-0.6, cell[0] + 0.6)
    ax.set_ylim(-0.6, cell[1] + 0.6)
    ax.set_aspect("equal")
    ax.axis("off")


def _head(ax, s, main, sub=None, lx=30.0, tx=0.0, y0=4.5):
    """Fig. 3 panel heading above the axes: the bold letter `lx` points left of the axes, the bold title `tx` points
    right of the axes' left edge and, on the line below it, a regular subtitle (all at the caption's size or
    larger)."""
    up = 1.22 * FS2 if sub else 0.0
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(tx, y0), textcoords="offset points", ha="left",
                    va="baseline", fontsize=FS2, color=MUTED, annotation_clip=False)
    ax.annotate(main, xy=(0, 1), xycoords="axes fraction", xytext=(tx, y0 + up), textcoords="offset points",
                ha="left", va="baseline", fontsize=FS2, fontweight="bold", color=INK, annotation_clip=False)
    ax.annotate(s, xy=(0, 1), xycoords="axes fraction", xytext=(-lx, y0 + up), textcoords="offset points",
                ha="left", va="baseline", fontsize=10.5, fontweight="bold", color=INK, annotation_clip=False)


def _axes_in(fig, x, y, w, h):
    """Axes at (x, y) with size (w, h), in inches from the lower left of the figure."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def _water_dimer(path):
    """The most strongly hydrogen-bonded pair of whole waters of the W64 snapshot (shortest intermolecular O...H):
    positions (Å), atomic numbers and the (H, O) pair of the hydrogen bond."""
    z = json.loads(Path(path).read_text())
    pos, num, cell = np.array(z["positions_ang"]), np.array(z["numbers"]), np.diag(np.array(z["cell_ang"]))
    oxy, hyd = np.nonzero(num == 8)[0], np.nonzero(num == 1)[0]
    image = lambda v: v - np.round(v / cell) * cell  # noqa: E731
    mol = {}
    for h in hyd:
        d = np.linalg.norm(image(pos[h] - pos[oxy]), axis=1)
        mol.setdefault(int(oxy[np.argmin(d)]), []).append(int(h))
    best = None
    for o, hs in mol.items():
        for h in hs:
            v = image(pos[oxy] - pos[h])
            d = np.linalg.norm(v, axis=1)
            d[oxy == o] = np.inf
            k = int(np.argmin(d))
            if best is None or d[k] < best[0]:
                best = (d[k], o, h, int(oxy[k]))
    _, o1, h1, o2 = best
    centre = pos[o1]
    whole = lambda i: centre + image(pos[i] - centre)  # noqa: E731
    atoms = [o1] + mol[o1] + [o2] + mol[o2]
    p = np.array([whole(i) for i in atoms])
    return p, [8, 1, 1, 8, 1, 1], (atoms.index(h1), 3)


def _water_liquid(b, c, out):
    """Liquid water: g_OO with the W64 cell as inset (b) and the infrared spectrum with a hydrogen-bonded pair of
    that cell (c), periodic model and teacher."""
    box_ = b.inset_axes([0.60, 0.33, 0.40, 0.66])
    draw_water_box(box_, PDATA / "w64_snapshot.json")
    base = SUITE / "05_water" / "expected"
    gr = R.load_json(base / "gr.json")
    r = np.array(gr["r_angstrom"])
    for key, col, lab in (("teacher", TEACHER, "CP2K"), ("model", MODEL, JXC)):
        y = np.array(gr[key]["OO"])
        sem = np.array(gr[f"{key}_block_sem"]["OO"])
        b.fill_between(r, y - 2 * sem, y + 2 * sem, color=col, alpha=0.25, lw=0)
        b.plot(r, y, color=col, lw=1.2 if key == "model" else 1.5, label=lab, ls="-" if key == "teacher" else "--")
    b.set_xlim(2.2, 6.5)
    b.set_ylim(0, 4.0)
    b.set_xticks([3, 4, 5, 6])
    b.set_xlabel("r$_\\mathrm{OO}$ (Å)")
    b.set_ylabel("g$_\\mathrm{OO}$(r)")
    b.legend(loc="upper left", bbox_to_anchor=(0.27, 1.0), fontsize=FS2, labelspacing=0.15, borderaxespad=0.25,
             handlelength=1.2, handletextpad=0.4)
    pos, num, hb = _water_dimer(PDATA / "w64_snapshot.json")
    structure_inset(c, [0.36, 0.30, 0.44, 0.30], pos, num, hbond=hb, ball=1.0, bond=0.17, layers=5, lw=0.25,
                    pad=0.35)
    ir = R.load_json(base / "ir.json")
    vexp = np.loadtxt(PDATA / "water_ir_bertie_lan_1996.dat")

    def norm_area(x, y):
        x, y = np.asarray(x), np.asarray(y)
        m = (x >= 100) & (x <= 4000)
        return y / np.trapezoid(y[m], x[m])
    ex_x, ex_y = vexp[:, 0], vexp[:, 1]
    c.fill_between(ex_x, 0, norm_area(ex_x, ex_y) * 1e3, color="#d9d9d9", lw=0, label="experiment")
    c.plot(ir["teacher_frequency_cm1"], norm_area(ir["teacher_frequency_cm1"], ir["teacher"]) * 1e3, color=TEACHER,
           lw=1.4, label="CP2K")
    c.plot(ir["model_frequency_cm1"], norm_area(ir["model_frequency_cm1"], ir["model"]) * 1e3, color=MODEL, lw=1.1,
           ls="--", label=JXC)
    c.set_xlim(0, 4000)
    c.set_xticks([0, 2000, 4000])
    c.set_xticks([1000, 3000], minor=True)
    c.set_ylim(0, 1.75 * max(norm_area(ir["teacher_frequency_cm1"], ir["teacher"]) * 1e3))
    c.set_xlabel("wavenumber (cm$^{-1}$)")
    c.set_ylabel("IR intensity (a.u.)")
    c.set_yticks([])
    c.legend(loc="upper left", fontsize=FS2, labelspacing=0.15, borderaxespad=0.25, handlelength=1.4,
             handletextpad=0.4)
    s = R.load_json(base / "summary.json")
    cm, ct = s["runs"]["model"]["ir_centroids_cm1"], s["runs"]["teacher"]["ir_centroids_cm1"]
    out["ir_centroid_diff"] = {k: cm[k] - ct[k] for k in ("libration", "bend", "stretch")}


def _md_step(e, out):
    """Fig. 3f: one MD step of the water model against the exact functional (same H200, same warm start) and CP2K,
    W64 and W128, S0 and S1."""
    ex = REV / "water_md_step_timing" / "expected"
    bench = {t: R.load_json(ex / f"md_step_bench_{t}.json")["engines"] for t in ("w64", "w128")}
    rows_e = [("w64", "s0", "W64 S$_0$"), ("w64", "s1", "W64 S$_1$"), ("w128", "s0", "W128 S$_0$"),
              ("w128", "s1", "W128 S$_1$")]
    y = np.arange(len(rows_e))[::-1] * 1.0
    out["m2_step"] = {}
    for yi, (tag, st, lab) in zip(y, rows_e):
        m2, ext = bench[tag][f"fast_{st}_warm"]["median_s"], bench[tag][f"exact_{st}_warm"]["median_s"]
        e.barh(yi + 0.2, m2, height=0.36, color=MODEL)
        e.barh(yi - 0.2, ext, height=0.36, color=TEACHER)
        cp = CP2K_STEP_W64[st] if tag == "w64" else 0.0
        e.text(max(ext, cp) * 1.25, yi - 0.2, f"{ext / m2:.0f}×", va="center", fontsize=FS2, color=TEACHER,
               fontweight="bold")
        if tag == "w64":
            e.scatter([cp], [yi - 0.2], marker="|", s=60, color=INK, linewidths=1.1, zorder=4)
        out["m2_step"][f"{tag}_{st}"] = dict(model=m2, exact=ext, ratio=ext / m2)
    log_axis(e, "x", [1, 10, 100])
    e.set_xlim(0.8, 30000)
    e.set_yticks(y, [r_[2] for r_ in rows_e], fontsize=FS2)
    e.tick_params(axis="y", length=0)
    e.set_xlabel("time per MD step (s)")
    e.legend(handles=[mpatches.Patch(color=MODEL, label=JXC), mpatches.Patch(color=TEACHER, label=EXACT),
                      Line2D([], [], ls="", marker="|", ms=7, mew=1.1, color=INK, label="CP2K")],
             loc="upper center", fontsize=FS2, borderaxespad=0.15, ncol=2, handlelength=0.6, handletextpad=0.35,
             columnspacing=0.9, labelspacing=0.1)       # two rows: the engines on the GPU, the CP2K ticks beside them
    e.set_ylim(-0.6, y.max() + 2.05)


def _fock_build(d, out):
    """The periodic model's Fock build and its parts against size, W64 to W512 supercells of one frame (H200).
    With d = None only the numbers."""
    rows = R.load_jsonl(REV / "water_md_step_timing" / "expected" / "scaling_ao.jsonl")
    out["m2_fock_build"] = [r["fock_build_s"] for r in rows]
    out["m2_exchange"] = [r["fock_parts"]["exchange"] for r in rows]
    if d is None:
        return
    n = np.array([r["atoms"] for r in rows], float) / 3.0                  # waters
    parts = [("fock_build_s", None, MODEL, "o", "Fock build"), (None, "mesh", YELLOW, "^", "mesh"),
             (None, "exchange", COMP["k"], "D", "exchange"), (None, "semilocal", COMP["b97"], "s", "semilocal")]
    for key, part, col, mk, lab in parts:
        y = np.array([r[key] if key else r["fock_parts"][part] for r in rows])
        d.plot(n, y, marker=mk, ms=3.6, color=col, lw=1.2 if key else 1.0, label=lab, zorder=3)
    nn = np.array([50, 650])
    lin = lambda x_: rows[0]["fock_build_s"] * x_ / 64 * 0.06  # noqa: E731   (a line proportional to N below every part)
    d.plot(nn, lin(nn), color=REFC, lw=0.9, ls="--", zorder=0)
    d.text(330, lin(330) * 0.40, "∝ N", fontsize=FS2, color=MUTED, ha="center", va="center")
    log_axis(d, "x", [64, 128, 256, 512])
    log_axis(d, "y", [0.01, 0.1, 1, 10])
    d.set_xlim(53, 620)
    d.set_ylim(0.004, 300)
    d.set_xlabel("waters")
    d.set_ylabel("time (s)")
    d.legend(loc="upper left", fontsize=FS2, labelspacing=0.1, borderaxespad=0.2, handlelength=1.1,
             handletextpad=0.35)
    out["m2_fock_build"] = [r["fock_build_s"] for r in rows]
    out["m2_exchange"] = [r["fock_parts"]["exchange"] for r in rows]


def _he_mechanism(ax, pr, out):
    """Mechanism of the S1/S0 crossing on the starts both engines classify, deposited CP2K and the periodic model."""
    cats = [("hat_cavity", "HAT,\ncavity", "#9ecae1", INK), ("hat_h3o", "HAT via\nH$_3$O", HATC, "white"),
            ("pcet", "PCET", PCC, INK)]
    xs = (0.0, 0.95)
    for x, who in zip(xs, ("reference", "model")):
        bottom = 0.0
        for key, name, col, tc in cats:
            v = 100 * pr[f"{who}_{key}"]
            ax.bar(x, v, bottom=bottom, width=0.66, color=col, edgecolor="white", lw=0.6)
            ax.text(x, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=FS2, color=tc)
            if who == "model":
                ax.text(x + 0.42, bottom + v / 2, name, ha="left", va="center", fontsize=FS2, color=INK,
                        linespacing=1.1)
            bottom += v
    ax.set_xticks(xs, ["CP2K", JXC])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("trajectories (%)")
    out["mechanism"] = {k: pr[k] for k in ("model_hat", "reference_hat", "mcnemar_exact_p", "mechanism_agreement",
                                           "n_both_crossed", "discordant_model_hat_reference_pcet",
                                           "discordant_model_pcet_reference_hat")}


def _he_mechanism_pies(fig, x, y, size, gap, pr, out, summaries):
    """Outcome of all deposited starts within 1 ps, as two rings (deposited CP2K above, the periodic model below) with
    the number of trajectories in each wedge: the mechanism of the S1/S0 crossing, or no crossing (still on S1 at
    1 ps, the run length of the deposit and of the model).  `summaries` = (reference, model) summary blocks of the
    mechanism file.  Returns the legend handles."""
    cats = [("PCET", "PCET", PCC, INK), ("HAT_H3O", "HAT via H$_3$O", HATC, "white"),
            ("HAT_cavity", "HAT, cavity", "#9ecae1", INK), ("stayed_s1", "no crossing", "#c9c9c9", INK)]
    for n_, (sm_, key, name) in enumerate(zip(summaries, ("CP2K", "model"), ("CP2K", JXC))):
        ax = _axes_in(fig, x, y + (1 - n_) * (size + gap), size, size)
        counts = [sm_[k] if k == "stayed_s1" else sm_[k]["count"] for k, *_ in cats]
        assert sum(counts) == sm_["trajectories"], counts
        wedges, _ = ax.pie(counts, colors=[c for _, _, c, _ in cats], startangle=180, counterclock=False, radius=1.0,
                           wedgeprops=dict(width=0.43, edgecolor="white", linewidth=1.0))
        for w_, c_, (_, _, _, tc) in zip(wedges, counts, cats):
            th = np.deg2rad((w_.theta1 + w_.theta2) / 2)
            r_ = 0.785 if c_ >= 8 else 1.17                # small wedges are labelled outside the ring
            ax.text(r_ * np.cos(th), r_ * np.sin(th), f"{c_}", ha="center", va="center", fontsize=FS2,
                    color=tc if c_ >= 8 else MUTED)
        out.setdefault("mechanism_counts", {})[key] = dict(zip([k for k, *_ in cats], counts))
        ax.text(0, 0, name, ha="center", va="center", fontsize=FS2, color=INK)    # regular weight: fits the hole
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
    out["mechanism"] = {k: pr[k] for k in ("model_hat", "reference_hat", "mcnemar_exact_p", "mechanism_agreement",
                                           "n_both_crossed", "discordant_model_hat_reference_pcet",
                                           "discordant_model_pcet_reference_hat")}
    return [mpatches.Patch(color=c, label=name) for _, name, c, _ in cats]


def _he_paired(ax, pr, out):
    """Paired crossing times and mechanisms (triangles: one of the pair still on S1 at 1 ps, plotted at 1 ps)."""
    rows = [q for q in pr["rows"] if q["model"][0] is not None and q["reference"][0] is not None]
    cens = [q for q in pr["rows"] if q["model"][0] is None or q["reference"][0] is None]
    ax.scatter([q["reference"][2] for q in cens], [q["model"][2] for q in cens], s=16, marker="^",
               facecolor="white", edgecolor="#7a7a7a", linewidths=0.8, zorder=3)
    for q in rows:
        mm, rr = q["model"][0], q["reference"][0]
        col = HATC if mm == rr == "HAT" else (PCC if mm == rr == "PCET" else "#7a7a7a")
        mk = "o" if mm == rr else "x"
        ax.scatter(q["reference"][2], q["model"][2], s=13 if mk == "o" else 16, marker=mk, color=col,
                   linewidths=0.9 if mk == "x" else 0, alpha=0.85, zorder=3)
    identity(ax, 4, 1300)
    log_axis(ax, "x", [10, 100, 1000])
    log_axis(ax, "y", [10, 100, 1000])
    ax.set_ylim(4, 6e4)
    ax.set_xlabel("deposited (fs)")
    ax.set_ylabel(f"{JXC} (fs)")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, color=HATC, label="both HAT"),
                       Line2D([], [], ls="", marker="o", ms=4, color=PCC, label="both PCET"),
                       Line2D([], [], ls="", marker="x", ms=4.5, mew=0.9, color="#7a7a7a", label="discordant"),
                       Line2D([], [], ls="", marker="^", ms=4.5, mfc="white", mec="#7a7a7a",
                              label="S$_1$ at 1 ps")],
              loc="upper left", fontsize=FS2, labelspacing=0.12, borderaxespad=0.2, handletextpad=0.1, ncol=2,
              columnspacing=0.5, handlelength=1.0)


def _he_survival(ax, pr, ps, out):
    """Fraction of the 101 starts still on S1, model against the deposited runs."""
    tgrid = np.linspace(0, 1000, 1001)
    for who, col, lab in (("reference", REFC, "CP2K"), ("model", MODEL, JXC)):
        tc = np.array([q[who][2] if q[who][0] is not None else np.inf for q in pr["rows"]], float)
        k_ = (tc[None, :] > tgrid[:, None]).sum(1)
        lo, hi = _wilson(k_, tc.size)                  # Wilson 95% band of the fraction at each time
        ax.fill_between(tgrid, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(tgrid, k_ / tc.size, color=col, lw=1.4, label=lab)
        for mech in ("HAT", "PCET"):                   # the incidence of each mechanism (numbers of the text)
            t = np.array([q[who][2] for q in pr["rows"] if q[who][0] == mech], float)
            out[f"incidence_{who}_{mech}"] = dict(n=int(t.size), median_fs=float(np.median(t)),
                                                  within_50fs=float(np.mean(t <= 50.0)))
    ax.set_xlim(0, 1000)
    ax.set_xticks([0, 500, 1000])
    ax.set_xticks([250, 750], minor=True)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("time (fs)")
    ax.set_ylabel("fraction on S$_1$")
    ax.legend(loc="upper right", fontsize=FS2, labelspacing=0.15, borderaxespad=0.25, handlelength=1.4,
              handletextpad=0.4)
    sv, rm = ps["survival_difference_200fs"], ps["restricted_mean_s1_time_fs"]
    kw = dict(transform=ax.transAxes, ha="right", fontsize=FS2)      # mean time on S1, each engine in its colour
    ax.text(0.97, 0.66, "Mean time on S$_1$", va="top", color=INK, **kw)
    ax.text(0.97, 0.55, f"{rm['reference']:.0f} fs", va="top", color=REFC, fontweight="bold", **kw)
    ax.text(0.97, 0.44, f"{rm['model']:.0f} fs", va="top", color=MODEL, fontweight="bold", **kw)
    out["survival_200"] = sv
    out["rmst"] = rm


def _he_exact(ax, out):
    """The exact functional at eight geometries of the model's own trajectories: gap error, exact gap, S1 force."""
    xg = R.load_json(SUITE / "06_hydrated_electron" / "exact_gap_c2oo_20261029.json")
    gx = sorted(xg["rows"], key=lambda r_: (r_["crossed"], -r_["model_gap_ev"]))
    y = np.arange(len(gx))[::-1]
    gm = xg["model_minus_exact_gap_ev"]
    ax.axvspan(gm["mean"] - gm["sd"], gm["mean"] + gm["sd"], color=GRIDC, zorder=0)
    cols = ((26.0, "gap"), (56.0, "RMSE"))
    for yi, r_ in zip(y, gx):
        dv = r_["model_gap_ev"] - r_["exact_gap_ev"]
        ax.scatter([dv], [yi], s=24, color=TEACHER if r_["crossed"] else MODEL, marker="o", zorder=3)
        for (dx, _), v in zip(cols, (R.minus(f"{r_['exact_gap_ev']:+.2f}"),
                                      f"{r_['s1_force_rmse_mev_per_ang']:.1f}")):
            ax.annotate(v, xy=(1, yi), xycoords=("axes fraction", "data"), xytext=(dx + 4, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=FS2, color=INK,
                        annotation_clip=False)
    for dx, head in cols:
        ax.annotate(head, xy=(1, len(gx)), xycoords=("axes fraction", "data"), xytext=(dx + 4, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=FS2, color=MUTED,
                    annotation_clip=False)

    def frame_label(r_):
        traj, rest = r_["frame"].replace("traj_", "").split("_", 1)
        return f"{traj}, crossing" if r_["crossed"] else f"{traj}, {int(rest.replace('step', '')) // 2} fs"
    zero(ax, "x")
    ax.set_yticks(y, [frame_label(r_) for r_ in gx])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.15, 0.03)
    ax.set_xticks([-0.1, 0.0])
    ax.set_ylim(-0.6, len(gx) + 0.6)
    ax.set_xlabel(f"{JXC} − {EXACT}\nS$_1$−S$_0$ gap (eV)")
    out["exact_gap"] = dict(gm, force=xg["s1_force_rmse_mev_per_ang"])


def _he_branch(ax, pr, out):
    """The branch taken from the model's own starting state on the discordant trajectories: the model, the exact
    functional, CP2K at the teacher's and the deposited grid settings and with the deposit's rounding, the deposit."""
    he = SUITE / "06_hydrated_electron"
    au = R.load_json(he / "matched_start_audit_c2oo_20261029.json")
    xc = R.load_json(he / "exact_continuations_c2oo_20261029.json")["trajectories"]
    rowsd = {q["id"]: q for q in pr["rows"]}
    ids = [29, 37, 38, 52, 91, 17, 63]
    cols_h = [JXC, EXACT, CP2K_REF, "CP2K dep.", "+ rounding", "deposited"]
    NAC = "#efefef"

    def cell(x_, y_, v):
        col = NAC if v is None else (HATC if v else PCC)
        ax.add_patch(mpatches.Rectangle((x_ - 0.45, y_ - 0.42), 0.9, 0.84, fc=col, ec="white", lw=0.8))
        ax.text(x_, y_, "·" if v is None else ("H" if v else "P"), ha="center", va="center", fontsize=FS2,
                color="white" if v else (MUTED if v is None else INK), fontweight="bold")
    out["same_start"] = {}
    for yi, tid in enumerate(ids[::-1]):
        k = str(tid)
        mod = rowsd[tid]["model"][0] == "HAT"
        dep = rowsd[tid]["reference"][0] == "HAT"
        ex_ = (xc[k]["exact"]["first_free_h_fs"] is not None) if k in xc else None
        tr = au["trajectories"].get(k)
        lab_, dg = (tr["cp2k_plain900"]["hat_by_120fs"], tr["cp2k_deposited"]["hat_by_120fs"]) if tr else (None, None)
        jt = au["jitter"]["trajectories"].get(k)
        jv = None
        if jt:
            js = [jt[j]["first_free_h_fs"] is not None for j in ("jit1", "jit2")]
            jv = js[0] if js[0] == js[1] else None
        vals = (mod, ex_, lab_, dg, jv, dep)
        for xi, v in enumerate(vals):
            cell(xi, yi, v)
        out["same_start"][tid] = vals
    ax.set_xlim(-0.55, len(cols_h) - 0.45)
    ax.set_ylim(-0.55, len(ids) - 0.45)
    ax.set_xticks(range(len(cols_h)), cols_h, rotation=90)
    ax.set_yticks(range(len(ids)), [str(t) for t in ids[::-1]])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.plot([4.5, 4.5], [-0.5, len(ids) - 0.5], color=INK, lw=0.9)
    ax.set_ylabel("discordant trajectory")


def _he_nve(ax, out):
    """S1 NVE from the same four hydrated-electron starts in every engine over a common window."""
    c5 = R.load_json(REV / "energy_conservation_water/expected/m2_c5_engines.json")
    eng = [("model", JXC, MODEL), ("exact", EXACT, TEACHER), ("cp2k_teacher", "CP2K\n900 Ry", REFC),
           ("cp2k_deposited", "CP2K\ndep.", "#b5b5b5")]
    for k, (key, lab_, col) in enumerate(eng):
        v = np.array([r_["window"]["slope_mha_per_ps"] for r_ in c5["runs"] if r_["engine"] == key])
        ax.scatter(np.full(v.size, k) + R.jitter(v.size, 0.13, seed=k), v, s=20, color=col, zorder=3, linewidths=0)
        med = c5["summary"][key]["window"]["median_slope_mha_per_ps"]
        ax.plot([k - 0.24, k + 0.24], [med] * 2, color=INK, lw=1.2, zorder=4)
        out[f"nve_{key}_median"] = med
    zero(ax)
    ax.set_xticks(range(len(eng)), [e_[1] for e_ in eng])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, len(eng) - 0.75)
    ax.set_ylim(-40, 40)
    ax.set_yticks([-40, -20, 0, 20, 40])
    ax.set_ylabel("S$_1$ NVE drift\n(mE$_h$/ps per cell)")
    out["nve_m2_s0"] = c5["s0"]["nocarry_tol1e-5"]["slope_mha_per_ps"]


HE_SPIN_FILE = PDATA / "he_spin_density.npz"
HE_SPIN_STEPS = {44: (0, 29), 0: (0, 440)}   # Fig. 3d: the vertical excitation and the crossing mark


def extract_he_spin(npz_dir):
    """Extract of Fig. 3d (written to tex/paper/figures/data/he_spin_density.npz) from the frames of
    scripts/he_spin_snapshots.py: column densities (e/Å²) of the hole and electron orbitals of the periodic model's
    ROKS S1 state, integrated through the whole cell along the cell axis that the hole-to-electron vector at the
    crossing has least of, on the model's mesh, with the cell rolled in every frame so that the midpoint of the
    radical O and the electron centre is at the centre; and the atoms in the same frame (x, y in the plane,
    z the depth; minimum image)."""
    bohr = 0.529177210903
    arrays, meta = {}, []
    for tid, mech, _ in HE_SNAPSHOTS:
        steps = HE_SPIN_STEPS[tid]
        zs = [np.load(Path(npz_dir) / f"he_spin_traj{tid}_step{s_}.npz") for s_ in steps]
        chk = [json.loads(str(z["check"])) for z in zs]
        cell = float(zs[0]["cell_angstrom"][0, 0])
        n = int(np.atleast_1d(zs[0]["mesh"])[0])
        def pair(z, c):                      # the radical O and the minimum-image vector to the electron centre
            o_rad = z["positions_angstrom"][c["radical_oxygen"]]
            dv = np.array(c["centre"]) - o_rad
            return o_rad, dv - cell * np.round(dv / cell)
        axis = int(np.argmin(np.abs(pair(zs[-1], chk[-1])[1])))
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for s_, z, c in zip(steps, zs, chk):
            o_rad, dv = pair(z, c)
            idx = np.round((o_rad + dv / 2) / cell * n).astype(int)
            centre = idx * cell / n
            for key in ("hole", "electron"):
                col = np.moveaxis(z[key].astype(np.float64), (u, v, axis), (0, 1, 2)).sum(2) * (cell / n) / bohr ** 3
                col = np.roll(col, (n // 2 - idx[u], n // 2 - idx[v]), axis=(0, 1))
                arrays[f"t{tid}_s{s_}_{key}"] = col.T.astype(np.float32)          # [y, x], origin lower
            rel = z["positions_angstrom"] - centre
            rel -= cell * np.round(rel / cell)
            ec = np.array(c["centre"]) - centre
            ec -= cell * np.round(ec / cell)
            meta.append(dict(trajectory=tid, mechanism=mech, step=s_, time_fs=c["time_fs"],
                             positions_ang=np.round(rel[:, [u, v, axis]], 3).tolist(),
                             numbers=[int(q) for q in z["numbers"]], radical_oxygen=c["radical_oxygen"],
                             electron_centre_ang=np.round(ec[[u, v, axis]], 3).tolist(),
                             electron_rg_ang=c["electron_rg"], electron_rg_logged_ang=c["electron_rg_logged"],
                             roks_converged=c["roks_converged"], norms=c["norms"], view_axis="xyz"[axis]))
    x = (np.arange(n) - n // 2) * cell / n
    np.savez_compressed(HE_SPIN_FILE, x_ang=x, cell_ang=cell, meta=json.dumps(meta), **arrays)
    print("wrote", HE_SPIN_FILE)
    for m in meta:
        print(f"  traj {m['trajectory']} step {m['step']}: r_g {m['electron_rg_ang']:.2f} "
              f"(logged {m['electron_rg_logged_ang']:.2f}) Å, norms {m['norms']}")


def _he_spin(fig, x0, y0, size, gap, out, half=5.4, near=3.6, slab=2.5):
    """Fig. 3d: hole (blue) and electron (orange) orbital column densities of the periodic model's S1 state at the
    vertical excitation and at the S1/S0 crossing mark of one HAT and one PCET trajectory (rows), over the waters:
    in colour within `near` Å of the radical O or of the electron centre, pale within `slab` Å of the plane through
    the two, none otherwise.  The opacity of every map
    is relative to its own maximum.  Returns the host axes of the block (for the heading)."""
    z = np.load(HE_SPIN_FILE)
    meta, x, cell = json.loads(str(z["meta"])), z["x_ang"], float(z["cell_ang"])
    host = _axes_in(fig, x0, y0, 2 * size + gap, 2 * size + gap)
    host.axis("off")
    ext = (x[0], x[-1] + (x[1] - x[0]), x[0], x[-1] + (x[1] - x[0]))
    out["he_spin"] = []
    for n_, m in enumerate(meta):
        row, colm = n_ // 2, n_ % 2
        ax = _axes_in(fig, x0 + colm * (size + gap), y0 + (1 - row) * (size + gap), size, size)
        pos, num = np.array(m["positions_ang"]), np.array(m["numbers"])
        oxy = np.nonzero(num == 8)[0]
        whole, bonds, owner = pos.copy(), [], {}
        for h_ in np.nonzero(num == 1)[0]:
            dv = pos[h_] - pos[oxy]
            dv -= np.round(dv / cell) * cell
            k = int(np.argmin(np.linalg.norm(dv, axis=1)))
            whole[h_] = pos[oxy[k]] + dv[k]
            owner[int(h_)] = int(oxy[k])
            if np.linalg.norm(dv[k]) < 1.3:
                bonds.append((int(oxy[k]), int(h_)))
        ec = np.array(m["electron_centre_ang"])

        def dist(q, c):
            d_ = q - c
            return np.linalg.norm(d_ - np.round(d_ / cell) * cell, axis=-1)
        d_o = np.minimum(dist(pos[oxy], pos[m["radical_oxygen"]]), dist(pos[oxy], ec))
        close = {int(o): bool(d < near) for o, d in zip(oxy, d_o)}
        plane = 0.5 * (pos[m["radical_oxygen"], 2] + ec[2])
        dz = pos[:, 2] - plane
        dz -= np.round(dz / cell) * cell
        mol = [owner.get(i, i) for i in range(len(num))]
        keep = np.array([close[o] or abs(dz[o]) < slab for o in mol])
        front = np.array([close[o] for o in mol])
        cols = [None if f_ else _mix(CPK[int(q)], "white", 0.82) for f_, q in zip(front, num)]
        order = np.nonzero(keep)[0]
        remap = {int(o): k for k, o in enumerate(order)}
        depth = whole[order].copy()
        depth[:, 2] = np.where(front[order], depth[:, 2] + 2 * cell, depth[:, 2])      # the coloured waters on top
        render(ax, depth, num[order], oriented=True, colors=[cols[i] for i in order], ball=0.95, bond=0.18,
               bonds=[(remap[i], remap[j]) for i, j in bonds if keep[i] and keep[j]], layers=5, lw=0.25, z0=4.0)
        for key, col in (("electron", ELECTRON), ("hole", HOLE)):
            arr = z[f"t{m['trajectory']}_s{m['step']}_{key}"]
            rgba = np.zeros(arr.shape + (4,))
            rgba[..., :3] = matplotlib.colors.to_rgb(col)
            rgba[..., 3] = 0.88 * np.clip(arr / (0.8 * arr.max()), 0, 1) ** 0.75
            ax.imshow(rgba, extent=ext, origin="lower", interpolation="bilinear", zorder=30)
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#9a9a9a")
            sp.set_linewidth(0.6)
        tb = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
        ax.text(0.04, 0.955, R.minus(f"{m['time_fs']:g} fs"), transform=ax.transAxes, ha="left", va="top",
                fontsize=FS2, color=INK, bbox=tb, zorder=60)
        ax.text(0.96, 0.045, f"r$_g$ {m['electron_rg_ang']:.1f} Å", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS2, color=ELECTRON, bbox=tb, zorder=60)
        if colm == 0:
            ax.text(-0.05, 0.5, m["mechanism"], transform=ax.transAxes, ha="right", va="center", rotation=90,
                    fontsize=FS2, fontweight="bold", color=HATC if m["mechanism"] == "HAT" else PCC)
        out["he_spin"].append({k: m[k] for k in ("trajectory", "mechanism", "step", "time_fs", "electron_rg_ang",
                                                 "electron_rg_logged_ang", "roks_converged", "view_axis")})
    return host


def _trained_banner(fig, rect, trained, tested):
    """A grey pill with what a model was trained on, an arrow and blue tags with what the panels below test (the
    Fig. 2 style: grey = ground-state training, blue = excited states)."""
    ax = fig.add_axes(rect)
    ax.axis("off")
    kw = dict(va="center", fontsize=FS2, fontweight="bold", color=INK, zorder=3)
    prev = ax.text(0.003, 0.5, trained, ha="left", transform=ax.transAxes,
                   bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.5", fc="#e4e4e4", ec="none"), **kw)
    prev = ax.annotate("\u2192", xy=(1, 0.5), xycoords=prev, xytext=(7, 0), textcoords="offset points", ha="left",
                       va="center", fontsize=FS2 + 4, color=INK)
    for k, text in enumerate(tested):
        prev = ax.annotate(text, xy=(1, 0.5), xycoords=prev, xytext=(7 if k == 0 else 9, 0),
                           textcoords="offset points", ha="left",
                           bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.5", fc=EXTRAPOLATION["excited"][1],
                                     ec="none"), **kw)


def fig3():
    """The condensed phase.  Periodic model (trained only on ground-state water): liquid water (a, b), one MD step
    against the exact functional and CP2K (c) and the hydrated electron (d-f; d: hole and electron of S1 on a HAT and
    a PCET trajectory)."""
    fig = plt.figure(figsize=(W, 5.12))
    H = fig.get_size_inches()[1]
    out = {}
    he = SUITE / "06_hydrated_electron"
    pr = R.load_json(he / "final_mechanism_c2oo_20261027.json")["paired"]
    ps = R.load_json(he / "paired_stats_c2oo_20261027.json")
    _trained_banner(fig, [0.012, 1 - 0.33 / H, 0.976, 0.26 / H],
                    "Ground-State Water", ["Hydrated-Electron Dynamics"])
    size, gap = 1.0, 0.06
    h2 = 2 * size + gap
    y2 = 0.44
    h1 = 1.10
    y1 = y2 + h2 + 0.46 + 0.42
    # row 1: the liquid and the cost of a step
    a = _axes_in(fig, 0.56, y1, 2.15, h1)
    b = _axes_in(fig, 3.08, y1, 1.52, h1)
    c = _axes_in(fig, 5.28, y1, 1.64, h1)
    _water_liquid(a, b, out)
    _md_step(c, out)
    _fock_build(None, out)
    _head(a, "a", "Liquid water, g$_\\mathrm{OO}$", lx=40.0)
    a.text(0.305, 0.62, "64 waters\n300 K", transform=a.transAxes, ha="left", va="top", fontsize=FS2, color=MUTED,
           linespacing=1.15)
    _head(b, "b", "IR spectrum", lx=24.0)
    _head(c, "c", "One MD step", lx=50.0)
    # row 2: the hydrated electron: S1 on one HAT and one PCET trajectory (d); mechanism rings and S1 survival (e)
    d = _he_spin(fig, 0.40, y2, size, gap, out)
    _head(d, "d", "S$_1$ hole and electron", "excitation → crossing", lx=24.0)
    for k, (word, col) in enumerate((("hole", HOLE), ("electron", ELECTRON))):
        d.annotate(word, xy=(1, 1), xycoords="axes fraction", xytext=(0, 4.5 + (1 - k) * 1.22 * FS2),
                   textcoords="offset points", ha="right", va="baseline", fontsize=FS2, fontweight="bold", color=col,
                   annotation_clip=False)
    xe_, ring = 3.02, 0.95
    e = _axes_in(fig, xe_, y2, 6.90 - xe_, h2)
    e.axis("off")
    mech = R.load_json(he / "final_mechanism_c2oo_20261027.json")
    handles = _he_mechanism_pies(fig, xe_ - 0.12, y2 - 0.13, 1.16, -0.22, pr, out,
                                 (mech["reference_summary"], mech["model_summary"]))
    f = _axes_in(fig, 4.72, y2, 2.08, 1.36)
    _he_survival(f, pr, ps, out)
    sub = dict(fontsize=FS2, color=INK, ha="left", va="baseline")
    fig.text(xe_ / W, (y2 + 1.89) / H, "Outcome after excitation", **sub)
    fig.text(4.72 / W, (y2 + 1.36 + 0.08) / H, "Survival on S$_1$", **sub)
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(6.90 / W, (y2 + 1.70) / H),
               fontsize=FS2, ncol=2, handlelength=0.75, handletextpad=0.3, columnspacing=0.8, labelspacing=0.15,
               borderaxespad=0.0)
    e.annotate("S$_1$→S$_0$ crossing", xy=(0, 1), xycoords="axes fraction", xytext=(0, 4.5 + 1.22 * FS2),
               textcoords="offset points", ha="left", va="baseline", fontsize=FS2, fontweight="bold", color=INK,
               annotation_clip=False)
    e.annotate(f"{len(pr['rows'])} trajectories, CP2K and {JXC}", xy=(0, 1), xycoords="axes fraction",
               xytext=(0, 4.5), textcoords="offset points", ha="left", va="baseline", fontsize=FS2,
               color=MUTED, annotation_clip=False)
    e.annotate("e", xy=(0, 1), xycoords="axes fraction", xytext=(-24.0, 4.5 + 1.22 * FS2),
               textcoords="offset points", ha="left",
               va="baseline", fontsize=10.5, fontweight="bold", color=INK, annotation_clip=False)
    out["electron_rg_summary_ang"] = R.load_json(PDATA / "he_snapshots.json")["electron_rg_summary_ang"]
    save(fig, "fig3_water")
    return out




# ================================================================================================ command line

def _envelope(rows, key):
    best, env = np.inf, []
    for r in sorted(rows, key=lambda r: r["points_per_atom"]):
        if r.get(key) is not None and r[key] < best:
            best = r[key]
            env.append(r)
    return env





FIGURES = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, fig6=fig6, fig7=fig7, fig8=fig8,
               fig_mlip_cost=fig_mlip_cost, fig_label_controls=fig_label_controls)


def main():
    global PREVIEW
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", help="all | extract | extract-apps | extract-uvvis | extract-uvvis-tm | extract-he-spin | "
                   + " | ".join(FIGURES))
    p.add_argument("--preview", type=Path, help="also write PNG previews here")
    p.add_argument("--grid-dumps", default=None, help="with extract: the organic model's semilocal-grid dumps of the "
                   "water cluster tex/paper/figures/data/w64_water_cluster.json (scripts/dump_model_grids.py --name "
                   "w64_cluster_R6) for the inset of Fig. 1b (tex/paper/figures/data/water_cluster_grid_motion.npz)")
    p.add_argument("--esmd-dir", help="the periodic model's hydrated-electron runs (traj_<id>/), for extract-apps")
    p.add_argument("--he-spin-dir", help="the frames of scripts/he_spin_snapshots.py, for extract-he-spin")
    p.add_argument("--uvvis-dir", help="the scripts/uvvis_oscillators.py runs (and geoms/), for extract-uvvis")
    p.add_argument("--tm-labels", help="the tmQM transfer labels (<CODE>:tda.npz), for extract-uvvis(-tm)")
    p.add_argument("--tm-model", help="a transition-metal model's tm_model.jsonl, for extract-uvvis-tm (replaces the "
                   "tmQM parts of uvvis_spectra.json only)")
    a = p.parse_args()
    PREVIEW = a.preview
    if "extract" in a.what:
        extract()
        if a.grid_dumps:
            extract_water_motion(a.grid_dumps)
    if "extract-apps" in a.what:
        if not a.esmd_dir:
            p.error("extract-apps needs --esmd-dir")
        extract_applications(a.esmd_dir)
    if "extract-he-spin" in a.what:
        if not a.he_spin_dir:
            p.error("extract-he-spin needs --he-spin-dir")
        extract_he_spin(a.he_spin_dir)
    if "extract-uvvis" in a.what:
        if not (a.uvvis_dir and a.tm_labels):
            p.error("extract-uvvis needs --uvvis-dir and --tm-labels")
        extract_uvvis(a.uvvis_dir, a.tm_labels)
    if "extract-uvvis-tm" in a.what:
        if not (a.tm_model and a.tm_labels):
            p.error("extract-uvvis-tm needs --tm-model and --tm-labels")
        update_uvvis_tm(a.tm_model, a.tm_labels)
    names = list(FIGURES) if "all" in a.what else [w for w in a.what if w in FIGURES]
    numbers = {}
    for n in names:
        # caption-size text (>= 9 pt): Fig. 1 sets its own sizes; the figures in CAPTION_FIGS here
        with plt.rc_context(CAPTION_RC if n in CAPTION_FIGS else {}):
            numbers[n] = FIGURES[n]()
        print("wrote", OUT / f"{n}*.pdf")
    if names:
        PDATA.mkdir(parents=True, exist_ok=True)
        path = PDATA / "numbers.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        old.update(numbers)
        path.write_text(json.dumps(old, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
