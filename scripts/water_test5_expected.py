#!/usr/bin/env python3
"""Test 5: write the committed expected files of test-suite/05_water from the analysis outputs.

Inputs
- ``--spectra``: scripts/water_spectra.py output (model and teacher runs, with --blocks standard errors).
(g(r) and IR only, the protocol since 26 Oct 2026; the earlier polarizability comparison and its inputs were removed
with the polarizability code.)

Outputs (``--out``)
- ``summary.json``: production lengths, temperatures, g(r) first-shell features and IR band centroids / maxima with
  their block standard errors, and the first-shell features per window and over the span both runs cover.
- ``gr.json``: g_OO, g_OH, g_HH and their block standard errors (both runs), and both runs' g(r) over the common span.
- ``ir.json``: area-normalized IR spectra (20-4000 cm^-1) and their block standard errors (both runs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rnd(x, digits):
    return [round(float(v), digits) for v in np.asarray(x).ravel()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spectra", type=Path, required=True)
    p.add_argument("--model-md", type=Path, default=None,
                   help="accepted for the recorded test-5 command; unused since the polarizability comparison was removed")
    p.add_argument("--skip-ps", type=float, default=3.0)
    p.add_argument("--dt-fs", type=float, default=0.5)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = {("model" if r["label"].startswith("fast") else "teacher"): r for r in json.loads(a.spectra.read_text())}

    summary = dict(skip_ps=a.skip_ps, runs={})
    gr, ir = {}, {}
    for key, r in runs.items():
        eq = r["equilibration"]
        rd, sp = r["rdf"], r["ir"]
        summary["runs"][key] = dict(
            production_ps=r["production_ps"], temperature_k=eq["temperature_k"]["mean"],
            temperature_block_sem=eq["temperature_k"]["block_sem"], rdf_frames=rd["frames"],
            rdf_first_peak=rd["first_peak"], rdf_first_shell=rd["first_shell"],
            rdf_first_shell_block_mean=rd["first_shell_block_mean"], rdf_first_shell_block_sem=rd["first_shell_block_sem"],
            ir_samples=sp["samples"], ir_maxima_cm1=sp["maxima_cm1"], ir_centroids_cm1=sp["centroids_cm1"],
            ir_centroids_block_sem_cm1=sp["centroids_block_sem_cm1"], blocks=rd["blocks"],
            rdf_windows=rd["windows"])
        gr["r_angstrom"] = rnd(rd["r_angstrom"], 4)
        gr[key] = {k: rnd(v, 4) for k, v in rd["g"].items()}
        gr[key + "_block_sem"] = {k: rnd(v, 4) for k, v in rd["g_block_sem"].items()}
        if "common_span" in rd:
            span = rd["common_span"]
            summary["runs"][key]["rdf_common_span"] = {k: v for k, v in span.items() if k != "g"}
            gr[key + "_common_span"] = {k: rnd(v, 4) for k, v in span["g"].items()}
        f = np.asarray(sp["frequency_cm1"])
        sel = (f >= 20) & (f <= 4000)
        ir[key + "_frequency_cm1"] = rnd(f[sel], 2)          # the runs store dipoles at different strides
        ir[key] = rnd(np.asarray(sp["alpha_n"])[sel], 8)
        ir[key + "_block_sem"] = rnd(np.asarray(sp["alpha_n_block_sem"])[sel], 8)

    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (a.out / "gr.json").write_text(json.dumps(gr))
    (a.out / "ir.json").write_text(json.dumps(ir))
    print(json.dumps(dict(out=str(a.out))))


if __name__ == "__main__":
    main()
