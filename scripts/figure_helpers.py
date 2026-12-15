"""Shared helpers of the figure script (scripts/plot_paper_figures.py): data loading, error statistics, the base
plotting style, and the timing files of Fig. 1c."""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#0b0b0b"
METALS = ("Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn")

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "axes.spines.top": True, "axes.spines.right": True,
    "xtick.top": False, "ytick.right": False,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "legend.frameon": False, "legend.handlelength": 1.6, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "pdf.fonttype": 42, "figure.dpi": 150})

# style of the timing panel (Fig. 1c), applied before that panel is drawn
TIMING_RC = {"font.size": 8, "axes.linewidth": 0.7, "figure.dpi": 150, "legend.frameon": False,
             "axes.spines.top": True, "axes.spines.right": True, "xtick.top": False, "ytick.right": False}

# timing records of Fig. 1c on one B200 (test-suite/controls/timing_organic/expected)
TIMING_B200 = dict(model=["f4_smooth_b200_a_upto76.json", "f4_smooth_b200_b_upto76.json"],
                   large="f4_smooth_b200_large.json",
                   teacher=["f4_teacher_rep3_upto76_b200.jsonl", "f4_teacher_only_upto76_b200.jsonl",
                            "f4_large_teacher_a_b200.jsonl", "f4_large_teacher_b_b200.jsonl",
                            "f4_large_teacher_df_a_b200.jsonl", "f4_large_teacher_df_b_b200.jsonl",
                            "f4_upto76_b200.jsonl"],
                   errors=[])


def load_json(path):
    return json.loads(Path(path).read_text())


def load_jsonl(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rms(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x ** 2)))


def mae(x):
    return float(np.mean(np.abs(np.asarray(x, dtype=float))))


def pooled(sq_sums, counts):
    return float(np.sqrt(np.sum(sq_sums) / np.sum(counts)))


def jitter(n, width=0.28, seed=0):
    return np.random.default_rng(seed).uniform(-width, width, n)


def minus(text):
    """Typographic minus for negative numbers in annotations."""
    return re.sub(r"(?<![A-Za-z0-9])-(?=[0-9.])", "−", text)


def esipt_times(block, ids=None):
    pt = block["per_trajectory"]
    keys = [str(i) for i in (ids if ids is not None else block["ids"])]
    return np.array([pt[k]["esipt_fs"] if pt[k]["esipt_fs"] is not None else np.nan for k in keys], float)


def dscf_good(states, kind):
    """The rows counted in the ΔSCF statistics: converged or stalled below 1e-4; a broken-symmetry state where the
    reference's UKS fell back to RKS counts as another solution."""
    good = [s for s in states if s.get("delta_error_ev") is not None and
            (s.get("converged") or (s.get("residual") or 1.0) < 1e-4)]
    for s in good:
        if kind == "bs" and s.get("teacher_broken") is False and s.get("broken"):
            s["state_mismatch"] = True
        if s.get("state_mismatch") is None and s.get("relaxation_ev") is not None:
            s["state_mismatch"] = abs(s["relaxation_ev"]) > 0.05
    return good
