#!/usr/bin/env python3
"""Equilibrium liquid water from one equilibrated MD run per method: g(r), IR and isotropic / anisotropic Raman, the
equilibration checks behind them, and the comparison with experiment.

Runs
- ``--model DIR``: scripts/pbeh40_fast_md.py output (md.jsonl with dipoles / polarizabilities, trajectory.xyz).
- ``--teacher NPZ``: scripts/cp2k_pbeh40_teacher.py collect output (CP2K .ener, positions, Berry dipoles, LINRES
  snapshot polarizabilities).
Statistics use MD steps >= --skip-ps (equilibration discarded); the equilibration check reports block means and
linear drifts of T, E_pot, the isotropic polarizability and the g_OO first-peak height over that window. Standard
errors of g(r), of its first shell (g_OO peak, first minimum, coordination number) and of the IR spectrum and its band
centroids come from --blocks contiguous blocks of the production run. The first-shell features are also given per
--rdf-window-ps window (their slow fluctuation is what the blocks sample) and, with both runs, over the time span
both production runs cover (``common_span``), so runs of different length are compared over equal times.

Spectra (classical correlation functions, Wiener-Khinchin, Hann window of --window-fs; series with gaps are split
into contiguous chunks whose correlation functions are averaged by their pair counts):
- IR: n(w) alpha(w) ~ w^2 FT<M(0).M(t)> = FT<dM/dt(0).dM/dt(t)> (M = ionic + Berry electronic cell dipole, unwrapped
  across branch jumps).  This is the harmonic quantum correction already: alpha n ~ w (1 - exp(-b hw)) I_qm(w) with
  I_qm = [b hw / (1 - exp(-b hw))] I_cl gives b w^2 I_cl (Ramirez et al., J. Chem. Phys. 121, 3973 (2004)); no
  further factor is applied.
- Reduced Raman (Morawietz et al., J. Phys. Chem. B 122, 4356 (2018); Park et al., arXiv:2605.05746 eqs. 52-53):
    R_iso(w)   ~ w^2 FT<a(0) a(t)>,          a = tr(alpha) / 3,
    R_aniso(w) ~ w^2 FT<Tr[beta(0) beta(t)]>, beta = alpha - a I,
  i.e. the spectra of the derivative correlation functions.  The time-domain autocorrelation functions
  <da(0)da(t)> / <da^2> and <Tr dbeta(0)dbeta(t)> / <Tr dbeta^2> are written too.
Experiment
- IR: Bertie & Lan, Appl. Spectrosc. 50, 1047 (1996), 298 K (--exp-ir: two columns, cm^-1 and absorbance).
- Raman: Pattenaude, Streacker & Ben-Amotz, J. Raman Spectrosc. 49, 1860 (2018), SI CSVs of the isotropic and
  anisotropic H2O spectra at 280-360 K (--exp-raman-iso / --exp-raman-aniso), reduced as in arXiv:2605.05746:
  R = I nu (1 - exp(-h c nu / k T)) / (nu_0 (nu_0 - nu)^3), nu_0 = 1e7 / 514.532 cm^-1.
All spectra are area-normalized on 100-4000 cm^-1 for the comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BOHR_ANG = 0.529177210903
DEBYE_AU = 0.393430307
CM1_PER_FS = 33356.40952         # 1 / fs -> cm^-1
C2_CM_K = 1.438776877             # h c / k_B (cm K)
NU_LASER = 1e7 / 514.532          # cm^-1, Pattenaude et al.
WATERS = 64


# ----------------------------------------------------------------------------------------------- loading
def load_model(path, dt_fs):
    rows = [json.loads(l) for l in (Path(path) / "md.jsonl").read_text().splitlines() if l.strip()]
    by_step = {}
    for r in rows:
        if "step" in r:
            by_step[r["step"]] = r                  # restarts rewrite steps: keep the last
    steps = np.array(sorted(by_step))
    rr = [by_step[s] for s in steps]
    run: dict = dict(label="fast runtime", dt_fs=dt_fs, steps=steps,
               temperature=np.array([r.get("temperature_k", np.nan) for r in rr]),
               epot=np.array([r.get("potential_ha", np.nan) for r in rr]))
    dip = [(s, np.add(r["dipole_electronic"], r["dipole_ionic"])) for s, r in zip(steps, rr)
           if r.get("dipole_electronic") is not None]
    pol = [(s, np.array(r["polarizability"])) for s, r in zip(steps, rr) if r.get("polarizability") is not None]
    run["dipole_steps"] = np.array([s for s, _ in dip]); run["dipole"] = np.array([v for _, v in dip])
    run["dipole_quantum"] = 2.0 * 12.42 / BOHR_ANG          # e bohr: Berry phase, two electrons per orbital
    run["polar_steps"] = np.array([s for s, _ in pol]); run["polarizability"] = np.array([v for _, v in pol])
    run["xyz"] = Path(path) / "trajectory.xyz"
    return run


def load_teacher(path, dt_fs):
    z = np.load(path)
    e = z["ener"]                                    # CP2K .ener: step, time, Ekin, T, Epot, Econs, used time
    run: dict = dict(label="teacher (CP2K)", dt_fs=dt_fs, steps=e[:, 0].astype(int), temperature=e[:, 3],
                     epot=e[:, 4])
    run["dipole_steps"] = z["dipole_steps"] if "dipole_steps" in z.files else np.array([])
    run["dipole"] = z["dipole_au"] if "dipole_au" in z.files else np.zeros((0, 3))
    run["dipole_quantum"] = 12.42 / BOHR_ANG                # CP2K: modulo the cell vectors (e L)
    run["polar_steps"] = z["polar_steps"]; run["polarizability"] = z["polarizability"]
    run["frames"] = (z["frame_steps"], z["positions"])
    run["symbols"] = np.where(np.asarray(z["numbers"]) == 8, "O", "H")
    return run


def model_frames(xyz, every, first_step):
    """(steps, positions, symbols) of trajectory.xyz frames (extended XYZ with step=... in the comment)."""
    import re
    lines = Path(xyz).read_text().splitlines()
    n0 = int(lines[0].split()[0])
    symbols = np.array([l.split()[0] for l in lines[2:2 + n0]])
    out, i, k = [], 0, 0
    while i < len(lines):
        n = int(lines[i].split()[0])
        m = re.search(r"step=(\d+)", lines[i + 1])
        step = int(m.group(1)) if m else k
        if step >= first_step and (k % every == 0):
            out.append((step, np.array([[float(v) for v in l.split()[1:4]] for l in lines[i + 2:i + 2 + n]])))
        i += 2 + n
        k += 1
    steps = np.array([s for s, _ in out])
    _, keep = np.unique(steps[::-1], return_index=True)      # last occurrence of a repeated step
    keep = len(steps) - 1 - keep
    keep.sort()
    return steps[keep], np.array([out[j][1] for j in keep]), symbols


# ----------------------------------------------------------------------------------------------- analysis
def unwrap(series, quanta):
    out = np.array(series, dtype=float)
    for t in range(1, len(out)):
        out[t:] -= np.round((out[t] - out[t - 1]) / quanta) * quanta
    return out


def chunks(steps, stride):
    """Index ranges of contiguous runs (consecutive steps differing by ``stride``)."""
    if len(steps) == 0:
        return []
    cut = np.nonzero(np.diff(steps) != stride)[0] + 1
    bounds = np.concatenate([[0], cut, [len(steps)]])
    return [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a > 8]


def acf(x, max_lag):
    """sum_d <x_d(0) x_d(t)> with pair counts (unnormalized sums, counts) for x [T, d]."""
    n = len(x)
    f = np.fft.rfft(x, n=2 * n, axis=0)
    c = np.fft.irfft(f * np.conj(f), n=2 * n, axis=0)[:max_lag].sum(-1)
    lag = min(max_lag, n)
    sums = np.zeros(max_lag); counts = np.zeros(max_lag)
    sums[:lag] = c[:lag]; counts[:lag] = n - np.arange(lag)
    return sums, counts


def series_acf(steps, values, stride, max_lag, derivative):
    """Pair-count averaged ACF of a (possibly gapped) series [T, d]; derivative: central differences per chunk."""
    sums = np.zeros(max_lag); counts = np.zeros(max_lag)
    for sl in chunks(steps, stride):
        v = values[sl]
        v = np.gradient(v, axis=0) if derivative else v - v.mean(0)
        s, c = acf(v, max_lag)
        sums += s; counts += c
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0), counts


def spectrum(corr, dt_fs, window_fs):
    lags = np.arange(len(corr)) * dt_fs
    w = np.where(lags <= window_fs, 0.5 * (1.0 + np.cos(np.pi * lags / window_fs)), 0.0)
    n = max(4 * len(corr), 16384)
    c = np.zeros(n); c[:len(corr)] = corr * w
    full = np.concatenate([c, c[-2:0:-1]])
    s = np.fft.rfft(full).real * dt_fs
    return np.fft.rfftfreq(len(full), d=dt_fs) * CM1_PER_FS, s


def area_normalized(freq, s, lo=100.0, hi=4000.0):
    sel = (freq >= lo) & (freq <= hi)
    area = np.trapezoid(s[sel], freq[sel])
    return s / area if area != 0 else s


def band_maxima(freq, s):
    bands = dict(hbond=(100, 300), libration=(300, 1000), bend=(1400, 1900), combination=(1900, 2600),
                 stretch=(2600, 4000))
    out = {}
    for name, (lo, hi) in bands.items():
        sel = (freq >= lo) & (freq <= hi)
        if sel.any():
            out[name] = float(freq[sel][np.argmax(s[sel])])
    return out


CENTROID_BANDS = dict(libration=(300, 1100), bend=(1450, 1900), stretch=(2800, 4000))


def band_centroids(freq, s):
    """First moments of the (clipped non-negative) spectrum in fixed windows; steadier than the maxima of broad,
    noisy bands."""
    out = {}
    for name, (lo, hi) in CENTROID_BANDS.items():
        sel = (freq >= lo) & (freq <= hi)
        w = np.clip(s[sel], 0.0, None)
        out[name] = float((freq[sel] * w).sum() / w.sum()) if w.sum() > 0 else None
    return out


def block_sem(values):
    """Mean and standard error over contiguous blocks (rows of ``values``)."""
    v = np.asarray(values, dtype=float)
    return v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))


def rdf_shell(r, g, box, n_o, lo=3.0, hi=3.8):
    """First minimum of g_OO in [lo, hi] and the coordination number 4 pi rho_O int_0^r_min g r^2 dr."""
    s = (r > lo) & (r < hi)
    i = np.nonzero(s)[0][np.argmin(g[s])]
    dr = r[1] - r[0]
    n = 4.0 * np.pi * n_o / box ** 3 * float(np.sum(g[:i + 1] * r[:i + 1] ** 2) * dr)
    return dict(min_position_angstrom=float(r[i]), min_height=float(g[i]), coordination=n)


def rdf_frames(positions, sym, box, r_max=6.0, bins=300):
    edges = np.linspace(0.0, r_max, bins + 1)
    hist = {k: np.zeros(bins) for k in ("OO", "OH", "HH")}
    per_frame_peak = []
    centres = 0.5 * (edges[1:] + edges[:-1])
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    volume = box ** 3
    no, nh = (sym == "O").sum(), (sym == "H").sum()
    pairs = dict(OO=no * (no - 1) / 2, OH=no * nh, HH=nh * (nh - 1) / 2)
    for pos in positions:
        o, h = pos[sym == "O"], pos[sym == "H"]
        for key, a, b in (("OO", o, o), ("OH", o, h), ("HH", h, h)):
            d = a[:, None] - b[None]
            d -= box * np.round(d / box)
            r = np.linalg.norm(d, axis=-1)
            r = r[np.triu_indices(len(a), 1)] if key in ("OO", "HH") else r.ravel()
            hcount = np.histogram(r, edges)[0]
            hist[key] += hcount
            if key == "OO":
                g = hcount / (pairs[key] / volume * shell)
                sel = (centres > 2.4) & (centres < 3.2)
                per_frame_peak.append(g[sel].max())
    g = {k: hist[k] / max(len(positions), 1) / (pairs[k] / volume * shell) for k in hist}
    return centres, g, np.array(per_frame_peak)


def shell_features(r, g_oo, box, n_o):
    """g_OO first-peak height, first-minimum height and position, and the O-O coordination number."""
    s_oo = (r > 2.4) & (r < 3.2)
    sh = rdf_shell(r, g_oo, box, n_o)
    return [float(g_oo[s_oo].max()), sh["min_height"], sh["min_position_angstrom"], sh["coordination"]]


SHELL_FEATURES = ("oo_peak_height", "oo_min_height", "oo_min_position_angstrom", "oo_coordination")


def block_stats(t_ps, y, blocks=5):
    """Block means (with the overall mean) and the linear drift per ps with its standard error."""
    sel = np.isfinite(y)
    t_ps, y = t_ps[sel], y[sel]
    if len(y) < 2 * blocks:
        return None
    parts = np.array_split(np.arange(len(y)), blocks)
    means = [float(y[p].mean()) for p in parts]
    a = np.vstack([t_ps - t_ps.mean(), np.ones_like(t_ps)]).T
    coef, res, _, _ = np.linalg.lstsq(a, y, rcond=None)
    sigma2 = float(res[0]) / max(len(y) - 2, 1) if len(res) else float(np.var(y))
    # correlated data: inflate the standard error by the block-mean scatter
    se_block = float(np.std(means, ddof=1) / np.sqrt(blocks))
    se_slope = np.sqrt(sigma2 / np.sum((t_ps - t_ps.mean()) ** 2))
    return dict(mean=float(y.mean()), block_means=means, block_sem=se_block, drift_per_ps=float(coef[0]),
                drift_se_per_ps=float(max(se_slope, se_block / max(np.ptp(t_ps), 1e-9) * np.sqrt(12.0))),
                span_ps=[float(t_ps[0]), float(t_ps[-1])])


def analyze(run, a):
    dt = run["dt_fs"]
    skip = int(round(a.skip_ps * 1000 / dt))
    out = dict(label=run["label"], skip_ps=a.skip_ps)
    st = run["steps"]; keep = st >= skip
    t_ps = st[keep] * dt / 1000.0
    out["production_ps"] = float(np.ptp(t_ps)) if keep.any() else 0.0
    eq = dict(temperature_k=block_stats(t_ps, run["temperature"][keep]),
              epot_mha_per_water=block_stats(t_ps, (run["epot"][keep] - np.nanmean(run["epot"][keep])) * 1000 / WATERS))
    # IR
    ds, dm = run["dipole_steps"], run["dipole"]
    if len(ds) > 16:
        m = unwrap(dm, run["dipole_quantum"])
        sel = ds >= skip
        stride = int(np.median(np.diff(ds[sel])))
        dtd = stride * dt
        max_lag = int(a.window_fs / dtd) + 1
        c, _ = series_acf(ds[sel], m[sel], stride, max_lag, derivative=True)
        f, s = spectrum(c / dtd ** 2, dtd, a.window_fs)
        # alpha(w) n(w) with the harmonic correction (module docstring): w^2 times the classical spectrum, as is
        out["ir"] = dict(frequency_cm1=f, alpha_n=area_normalized(f, s),
                         acf_time_fs=np.arange(max_lag) * dtd, acf=c / c[0] if c[0] else c,
                         samples=int(sel.sum()), maxima_cm1=band_maxima(f, area_normalized(f, s)),
                         centroids_cm1=band_centroids(f, area_normalized(f, s)))
        # contiguous blocks of the production run: spectrum scatter and the standard errors of the band centroids
        idx = np.nonzero(sel)[0]
        spectra, cents = [], []
        for part in np.array_split(idx, a.blocks):
            cb, _ = series_acf(ds[part], m[part], stride, max_lag, derivative=True)
            _, sb = spectrum(cb / dtd ** 2, dtd, a.window_fs)
            spectra.append(area_normalized(f, sb))
            cents.append([band_centroids(f, spectra[-1])[k] for k in CENTROID_BANDS])
        _, sem = block_sem(spectra)
        cm, cs = block_sem(cents)
        out["ir"]["blocks"] = a.blocks
        out["ir"]["alpha_n_block_sem"] = sem
        out["ir"]["centroids_block_mean_cm1"] = dict(zip(CENTROID_BANDS, cm.tolist()))
        out["ir"]["centroids_block_sem_cm1"] = dict(zip(CENTROID_BANDS, cs.tolist()))
    # Raman
    ps, pa = run["polar_steps"], run["polarizability"]
    if len(ps) > 16:
        sel = ps >= skip
        ps, pa = ps[sel], pa[sel]
        stride = int(np.median(np.diff(ps)))
        dtp = stride * dt
        iso = np.trace(pa, axis1=1, axis2=2) / 3.0
        beta = (pa - iso[:, None, None] * np.eye(3)).reshape(len(pa), 9)
        max_lag = int(a.window_fs / dtp) + 1
        ci, _ = series_acf(ps, iso[:, None], stride, max_lag, derivative=True)
        ca, _ = series_acf(ps, beta, stride, max_lag, derivative=True)
        ci_raw, _ = series_acf(ps, iso[:, None], stride, max_lag, derivative=False)
        ca_raw, _ = series_acf(ps, beta, stride, max_lag, derivative=False)
        f, si = spectrum(ci / dtp ** 2, dtp, a.window_fs)
        _, sa = spectrum(ca / dtp ** 2, dtp, a.window_fs)
        nyquist = 0.5 / dtp * CM1_PER_FS
        out["raman"] = dict(frequency_cm1=f, reduced_isotropic=area_normalized(f, si),
                            reduced_anisotropic=area_normalized(f, sa), nyquist_cm1=nyquist,
                            acf_time_fs=np.arange(max_lag) * dtp,
                            acf_iso_derivative=ci / ci[0] if ci[0] else ci, acf_aniso_derivative=ca / ca[0] if ca[0] else ca,
                            acf_iso=ci_raw / ci_raw[0] if ci_raw[0] else ci_raw,
                            acf_aniso=ca_raw / ca_raw[0] if ca_raw[0] else ca_raw,
                            samples=len(ps), alpha_iso_per_water=float(iso.mean() / WATERS),
                            maxima_isotropic_cm1=band_maxima(f, area_normalized(f, si)),
                            maxima_anisotropic_cm1=band_maxima(f, area_normalized(f, sa)))
        eq["alpha_iso_per_water"] = block_stats(ps * dt / 1000.0, iso / WATERS)
    # g(r)
    if "frames" in run:
        fs_, pos = run["frames"]
        sel = fs_ >= skip
        fs_, pos, sym = fs_[sel][::a.rdf_every], pos[sel][::a.rdf_every], run["symbols"]
    elif run.get("xyz") is not None and Path(run["xyz"]).exists():
        fs_, pos, sym = model_frames(run["xyz"], a.rdf_every, skip)
    else:
        fs_, pos, sym = np.array([]), np.zeros((0, 0, 3)), None
    if len(pos):
        r, g, peak = rdf_frames(pos, sym, a.box_angstrom)
        first = {}
        for k, lo, hi in (("OO", 2.4, 3.2), ("OH", 1.5, 2.2), ("HH", 1.9, 2.8)):
            s = (r > lo) & (r < hi)
            first[k] = dict(position_angstrom=float(r[s][np.argmax(g[k][s])]), height=float(g[k][s].max()))
        n_o = int((sym == "O").sum())
        out["rdf"] = dict(r_angstrom=r, g=g, frames=len(pos), first_peak=first,
                          first_shell=rdf_shell(r, g["OO"], a.box_angstrom, n_o))
        # contiguous blocks: g(r) scatter and the standard errors of the peak / minimum / coordination number
        gs, feats = {k: [] for k in g}, []
        for part in np.array_split(np.arange(len(pos)), a.blocks):
            _, gb, _ = rdf_frames(pos[part], sym, a.box_angstrom)
            for k in gb:
                gs[k].append(gb[k])
            feats.append(shell_features(r, gb["OO"], a.box_angstrom, n_o))
        out["rdf"]["blocks"] = a.blocks
        out["rdf"]["g_block_sem"] = {k: block_sem(v)[1] for k, v in gs.items()}
        fm, fs = block_sem(feats)
        out["rdf"]["first_shell_block_mean"] = dict(zip(SHELL_FEATURES, fm.tolist()))
        out["rdf"]["first_shell_block_sem"] = dict(zip(SHELL_FEATURES, fs.tolist()))
        # fixed-length windows: the time series of the first-shell features
        t_frames = fs_ * dt / 1000.0
        win = np.floor((t_frames - a.skip_ps) / a.rdf_window_ps).astype(int)
        rows = []
        for w in np.unique(win):
            part = win == w
            _, gw, _ = rdf_frames(pos[part], sym, a.box_angstrom)
            rows.append(dict(start_ps=a.skip_ps + w * a.rdf_window_ps, frames=int(part.sum()),
                             **dict(zip(SHELL_FEATURES, shell_features(r, gw["OO"], a.box_angstrom, n_o)))))
        out["rdf"]["windows"] = dict(window_ps=a.rdf_window_ps, rows=rows)
        # the time span both production runs cover
        if a.common_end_step is not None:
            part = fs_ <= a.common_end_step
            _, gc, _ = rdf_frames(pos[part], sym, a.box_angstrom)
            fc = []
            for blk in np.array_split(np.nonzero(part)[0], a.blocks):
                _, gb, _ = rdf_frames(pos[blk], sym, a.box_angstrom)
                fc.append(shell_features(r, gb["OO"], a.box_angstrom, n_o))
            out["rdf"]["common_span"] = dict(
                end_ps=a.common_end_step * dt / 1000.0, frames=int(part.sum()), g=gc,
                first_shell=dict(zip(SHELL_FEATURES, shell_features(r, gc["OO"], a.box_angstrom, n_o))),
                first_shell_block_sem=dict(zip(SHELL_FEATURES, block_sem(fc)[1].tolist())))
        eq["g_oo_peak_height"] = block_stats(fs_ * dt / 1000.0, peak)
    out["equilibration"] = eq
    return out


# ----------------------------------------------------------------------------------------------- experiment
def experimental_raman(csv_path, temps=("280", "300", "320", "340", "360")):
    """Pattenaude et al. SI CSV -> {T: (nu, area-normalized reduced R)} (reduction of arXiv:2605.05746)."""
    import csv
    rows = list(csv.reader(open(csv_path)))
    header_row = next(i for i, r in enumerate(rows) if r and any(t in [c.strip() for c in r] for t in temps))
    header = [c.strip() for c in rows[header_row]]
    data = np.array([[float(c) for c in r[:len(header)]] for r in rows[header_row + 1:]
                     if r and r[0].strip() not in ("",)], dtype=float)
    nu = data[:, 0]
    keep = nu >= 100.0
    out = {}
    for t in temps:
        if t not in header:
            continue
        raw = data[keep, header.index(t)]
        v = nu[keep]
        red = raw * (1.0 - np.exp(-C2_CM_K * v / float(t))) * v / (NU_LASER * (NU_LASER - v) ** 3)
        out[t] = (v, red / np.trapezoid(red, v))
    return out


def experimental_ir(path):
    d = np.loadtxt(path)
    return d[:, 0], area_normalized(d[:, 0], d[:, 1])


# ----------------------------------------------------------------------------------------------- plotting
def plot(results, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.plot_dir)
    out.mkdir(parents=True, exist_ok=True)
    colors = {"fast runtime": "tab:blue", "teacher (CP2K)": "tab:red"}
    exp_iso = experimental_raman(a.exp_raman_iso) if a.exp_raman_iso else {}
    exp_aniso = experimental_raman(a.exp_raman_aniso) if a.exp_raman_aniso else {}
    t_exp = min(exp_iso or {"300": 0}, key=lambda t: abs(float(t) - a.temperature)) if exp_iso else None
    # Raman spectra (low-frequency part magnified below a split, as in arXiv:2605.05746)
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True)
    for ax, key, exp, mag, title in ((axes[0], "reduced_isotropic", exp_iso, a.mag_iso, "isotropic"),
                                     (axes[1], "reduced_anisotropic", exp_aniso, a.mag_aniso, "anisotropic")):
        def split(x, y, **kw):
            lo, hi = x <= a.split_cm1, x >= a.split_cm1
            ax.plot(x[lo], y[lo] * mag, **kw)
            kw.pop("label", None)
            ax.plot(x[hi], y[hi], **kw)
        for t, (v, r) in sorted(exp.items()):
            split(v, r, color="k" if t == t_exp else "0.75", lw=1.6 if t == t_exp else 0.8,
                  label=f"experiment {t} K" if t == t_exp else (f"experiment {min(exp)}–{max(exp)} K" if t == min(exp) else None))
        for res in results:
            if "raman" in res:
                f, y = np.asarray(res["raman"]["frequency_cm1"]), np.asarray(res["raman"][key])
                sel = (f >= 100) & (f <= 4000)
                split(f[sel], y[sel], color=colors.get(res["label"], "tab:green"), lw=1.4, label=res["label"])
        ax.axvline(a.split_cm1, color="k", lw=0.6)
        ax.text(a.split_cm1 - 60, ax.get_ylim()[1] * 0.85, f"×{mag:g}", ha="right")
        ax.set_ylabel(f"reduced {title} Raman (area-normalized)")
        ax.legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("Raman shift (cm$^{-1}$)")
    axes[1].set_xlim(100, 4000)
    fig.tight_layout(); fig.savefig(out / "raman_reduced.png", dpi=200); fig.savefig(out / "raman_reduced.pdf")
    # time-domain autocorrelation functions
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5))
    for res in results:
        if "raman" not in res:
            continue
        rr = res["raman"]; c = colors.get(res["label"], "tab:green")
        for ax, k, title in ((axes[0, 0], "acf_iso", r"$\langle\delta a(0)\delta a(t)\rangle$"),
                             (axes[0, 1], "acf_aniso", r"$\langle \mathrm{Tr}\,\beta(0)\beta(t)\rangle$"),
                             (axes[1, 0], "acf_iso_derivative", r"$\langle\dot a(0)\dot a(t)\rangle$"),
                             (axes[1, 1], "acf_aniso_derivative", r"$\langle \mathrm{Tr}\,\dot\beta(0)\dot\beta(t)\rangle$")):
            t = np.asarray(rr["acf_time_fs"]); y = np.asarray(rr[k])
            lim = 2000 if "derivative" not in k else 300
            sel = t <= lim
            ax.plot(t[sel], y[sel], color=c, lw=1.2, label=res["label"])
            ax.set_title(title, fontsize=10); ax.axhline(0, color="k", lw=0.5)
    for ax in axes[1]:
        ax.set_xlabel("t (fs)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "raman_acf.png", dpi=200); fig.savefig(out / "raman_acf.pdf")
    # IR
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    if a.exp_ir:
        v, y = experimental_ir(a.exp_ir)
        ax.plot(v, y, color="k", lw=1.6, label="experiment 298 K (Bertie & Lan 1996)")
    for res in results:
        if "ir" in res:
            f, y = np.asarray(res["ir"]["frequency_cm1"]), np.asarray(res["ir"]["alpha_n"])
            sel = (f >= 20) & (f <= 4000)
            ax.plot(f[sel], y[sel], color=colors.get(res["label"], "tab:green"), lw=1.3, label=res["label"])
    ax.set_xlim(0, 4000); ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.set_ylabel("IR (area-normalized)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "ir.png", dpi=200); fig.savefig(out / "ir.pdf")
    # g(r)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    for res in results:
        if "rdf" not in res:
            continue
        r = np.asarray(res["rdf"]["r_angstrom"])
        for ax, k in zip(axes, ("OO", "OH", "HH")):
            ax.plot(r, np.asarray(res["rdf"]["g"][k]), color=colors.get(res["label"], "tab:green"), lw=1.3,
                    label=res["label"])
            ax.set_title(f"g$_{{{k}}}$(r)"); ax.set_xlabel("r (Å)")
    axes[0].axvline(2.80, color="k", lw=0.6, ls="--", label="X-ray peak 2.80 Å (Skinner 2013)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(out / "rdf.png", dpi=200); fig.savefig(out / "rdf.pdf")


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=None, help="pbeh40_fast_md output directory")
    p.add_argument("--teacher", type=Path, default=None, help="cp2k_pbeh40_teacher collect npz")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--skip-ps", type=float, default=3.0, help="equilibration discarded")
    p.add_argument("--dt-fs", type=float, default=0.5)
    p.add_argument("--box-angstrom", type=float, default=12.42)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--window-fs", type=float, default=1000.0, help="Hann window of the correlation functions")
    p.add_argument("--rdf-every", type=int, default=10, help="every k-th stored frame")
    p.add_argument("--blocks", type=int, default=4, help="contiguous blocks for the standard errors of g(r) and IR")
    p.add_argument("--rdf-window-ps", type=float, default=1.0, help="window of the first-shell time series")
    p.add_argument("--plot-dir", type=Path, default=None)
    p.add_argument("--exp-ir", type=Path, default=None)
    p.add_argument("--exp-raman-iso", type=Path, default=None)
    p.add_argument("--exp-raman-aniso", type=Path, default=None)
    p.add_argument("--split-cm1", type=float, default=2300.0)
    p.add_argument("--mag-iso", type=float, default=180.0)
    p.add_argument("--mag-aniso", type=float, default=30.0)
    a = p.parse_args()
    runs = []
    if a.model is not None:
        runs.append(load_model(a.model, a.dt_fs))
    if a.teacher is not None:
        runs.append(load_teacher(a.teacher, a.dt_fs))
    # last step both runs reached (the model's g(r) frames come from trajectory.xyz, whose steps md.jsonl records)
    a.common_end_step = int(min(r["frames"][0].max() if "frames" in r else r["steps"].max() for r in runs)) \
        if len(runs) == 2 else None
    results = [analyze(run, a) for run in runs]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(jsonable(results)))
    brief = []
    for r in results:
        brief.append(dict(label=r["label"], production_ps=r["production_ps"],
                          equilibration={k: (None if v is None else dict(mean=v["mean"], drift_per_ps=v["drift_per_ps"],
                                                                          drift_se=v["drift_se_per_ps"],
                                                                          block_means=v["block_means"]))
                                         for k, v in r["equilibration"].items()},
                          ir_maxima=r.get("ir", {}).get("maxima_cm1"),
                          ir_centroids=r.get("ir", {}).get("centroids_cm1"),
                          ir_centroids_block_sem=r.get("ir", {}).get("centroids_block_sem_cm1"),
                          rdf_first_shell=r.get("rdf", {}).get("first_shell"),
                          rdf_first_shell_block_sem=r.get("rdf", {}).get("first_shell_block_sem"),
                          raman_iso_maxima=r.get("raman", {}).get("maxima_isotropic_cm1"),
                          raman_aniso_maxima=r.get("raman", {}).get("maxima_anisotropic_cm1"),
                          alpha_iso_per_water=r.get("raman", {}).get("alpha_iso_per_water"),
                          rdf_first_peak=r.get("rdf", {}).get("first_peak")))
    print(json.dumps(jsonable(brief), indent=1))
    if a.plot_dir is not None:
        plot(results, a)


if __name__ == "__main__":
    main()
