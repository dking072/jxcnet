#!/usr/bin/env python3
"""tmQM UV/Vis statistics of several transition-metal model runs (scripts/uvvis_oscillators.py model .jsonl) against
the teacher's transfer TDA records, with the definitions of the paper's numbers (scripts/plot_paper_figures.py:
matched isolated roots, bright = teacher f >= 0.01): bright roots, median relative f error, bright roots within 20 %,
r(log f), root energy MAE, spectral similarity (median / 10th percentile / lowest) and the BAHYEO 2.23 eV band.

Usage: compare_tm_uvvis_runs.py LABELS_DIR NAME=run.jsonl [NAME=run.jsonl ...] > out.json
LABELS_DIR: the transfer labels (<code>:tda.npz).  Run from the repository root.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_paper_figures import _f_stats, _jsonl_rows, _matched_roots, _spectral_similarity  # noqa: E402

labels = Path(sys.argv[1])
out = {}
for spec in sys.argv[2:]:
    name, path = spec.split("=", 1)
    tmm = _jsonl_rows(Path(path))
    matched, sim, band = [], [], None
    for k, r in tmm.items():
        meta = json.loads(str(np.load(labels / f"{k}:tda.npz")["meta"]))
        n = len(meta["tda_singlet_ev"])
        em, fm, et, ft = r["e_ev"][:n], r["f"][:n], meta["tda_singlet_ev"], meta["tda_singlet_oscillator"]
        m = _matched_roots(em, fm, et, ft)
        matched += [(k, *x) for x in m]
        sim.append(_spectral_similarity(em, fm, et, ft))
        if k == "BAHYEO":
            near = min(m, key=lambda x: abs(x[0] - 2.23))
            band = dict(e_teacher=near[0], f_teacher=near[1], e_model=near[2], f_model=near[3],
                        de_ev=near[2] - near[0], rel_f=(near[3] - near[1]) / near[1],
                        similarity=_spectral_similarity(em, fm, et, ft))
    st = _f_stats(matched)
    r = np.array([x[1:] for x in matched], float)
    b = r[:, 1] >= 0.01
    st["bright_within_20pct"] = int((np.abs(r[b, 3] - r[b, 1]) / r[b, 1] <= 0.2).sum())
    st["roots_e_mae_ev"] = float(np.abs(r[:, 2] - r[:, 0]).mean())
    st.update(structures=len(tmm), similarity_median=float(np.median(sim)), similarity_min=float(np.min(sim)),
              similarity_p10=float(np.percentile(sim, 10)), BAHYEO_band=band)
    out[name] = st
print(json.dumps(out, indent=1))
