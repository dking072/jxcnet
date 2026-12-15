"""Smooth near-null treatment of the AO overlap for the linear runtime (replaces the hard canonical-orthogonalization
cutoff in dynamics).

The hard cutoff drops overlap eigen-directions below a threshold.  Along a trajectory eigenvalues cross it, the
variational space changes dimension and the energy jumps (atorvastatin, 1e-4: 25 jumps of 0.2-0.5 mHa in 150 fs).
Keeping every direction is not an option either: the FP32 operators carry noise that the orthonormal frame
amplifies by s^-1/2, and the full-basis SCF does not converge for these systems.

Here the dimension never changes and every ingredient is a smooth matrix function of S:

  metric   S~ = f(S),  f(s) = s + tau exp(-(s/tau)^2)            (f >= tau-ish: the frame amplifies noise by at
                                                                    most ~tau^-1/2, as the hard cutoff at tau did)
  penalty  L  = lambda(S),  lambda(s) = shift exp(-(s/tau)^2) f(s) (one-electron operator added to h: in the
                                                                    S~-orthonormal frame it lifts a near-null
                                                                    direction by ~shift, so it stays unoccupied)

Directions with s >> tau are untouched (f(s) = s, lambda = 0 to e^-9 at s = 3 tau).  The SCF solves
(F + L) C = S~ C eps with C^T S~ C = I; the energy is E[P] + Tr(P L).  Forces stay exact: the Pulay term
-Tr(W dS~) + Tr(P_rel dL) = -Tr(W_eff dS) with W_eff = Df(S)[W] - Dlambda(S)[P_rel] (Daleckii-Krein derivatives,
divided differences in the eigenbasis of S), so the existing overlap-derivative contraction is reused with W_eff.
Physics that uses the true overlap (THC dual weights, cell-J charges) keeps S.

Profiles (MLES_SMOOTH_PROFILE):
  "gauss" (default; above): metric and penalty share the Gaussian exp(-(s/tau)^2); the penalty reaches ~2.5 tau, so
          directions in [tau, 2.5 tau] that a hard cut at tau keeps are partly lifted, and those just below tau are
          lifted by only ~1.8 Ha (s = tau) to 5 Ha.
  "step"  a smooth step at tau: penalty lambda(s) = shift sigma((tau - s)/(width tau)) f(s) with the logistic sigma
          (MLES_SMOOTH_WIDTH, relative, default 0.05) and MLES_SMOOTH_SHIFT (default 20 Ha for this profile), metric
          f(s) = s + a exp(-(s/a)^2) with a = tau/2 (noise cap below tau, untouched above it).  It approaches the hard
          cut at tau (directions below lifted by ~shift, directions above 1.25 tau untouched to e^-5 shift) while the
          energy stays smooth: an eigenvalue crosses the 20%-wide window in tens of fs of thermal motion.
"""
from __future__ import annotations

import os

import torch

__all__ = ["SmoothMetric", "smooth_lindep_settings"]


def smooth_profile():
    """(profile, relative width) from MLES_SMOOTH_PROFILE ("gauss" | "step") / MLES_SMOOTH_WIDTH."""
    profile = os.environ.get("MLES_SMOOTH_PROFILE", "gauss").strip().lower()
    if profile not in ("gauss", "step"):
        raise ValueError(f"MLES_SMOOTH_PROFILE={profile!r}: gauss or step")
    return profile, float(os.environ.get("MLES_SMOOTH_WIDTH", "0.05"))


def smooth_lindep_settings():
    """(tau, shift Ha) from MLES_SMOOTH_TAU / MLES_SMOOTH_SHIFT (default 5 Ha for the gauss profile, 20 for step)."""
    default_shift = "20.0" if smooth_profile()[0] == "step" else "5.0"
    return (float(os.environ.get("MLES_SMOOTH_TAU", "1e-4")),
            float(os.environ.get("MLES_SMOOTH_SHIFT", default_shift)))


class SmoothMetric:
    def __init__(self, overlap, tau=None, shift=None, profile=None, width=None, eigensystem=None):
        """``eigensystem``: (eigenvalues, eigenvectors) of ``overlap`` already formed (FP64), e.g. for another tau
        of the same geometry; otherwise scripts.qm9_cs_dense_scf.overlap_eigh (MLES_OVERLAP_EIGH)."""
        from scripts.qm9_cs_dense_scf import overlap_eigh
        default_tau, default_shift = smooth_lindep_settings()
        default_profile, default_width = smooth_profile()
        self.tau = float(default_tau if tau is None else tau)
        self.shift = float(default_shift if shift is None else shift)
        self.profile = default_profile if profile is None else profile
        self.width = float(default_width if width is None else width)
        self.a = 0.5 * self.tau if self.profile == "step" else self.tau      # metric scale
        if eigensystem is None:
            s = overlap.double()
            s = 0.5 * (s + s.mT)
            # FP64 eigenvectors (default): the FP32 + refinement path leaves the near-null cluster's rotation
            # unrefined, and f / lambda vary strongly across it (energy jumps; qm9_cs_dense_scf.overlap_eigh_mode)
            eps, u = overlap_eigh(s)
            del s
        else:
            eps, u = eigensystem
        self.s, self.u = eps, u
        self.f, self.df = self._f(eps), self._df(eps)
        self.lam, self.dlam = self._lam(eps), self._dlam(eps)
        self.metric = self._from_eigen(self.f)
        self.penalty = self._from_eigen(self.lam)
        self.smin = float(eps[0])
        reach = 3 * self.tau if self.profile == "gauss" else self.tau * (1 + 5 * self.width)
        self.softened = int((eps < reach).sum())              # directions the metric / penalty act on

    # scalar functions --------------------------------------------------------------------------------------------
    def _g(self, s):
        """Metric bump exp(-(s/a)^2)."""
        return torch.exp(-(s / self.a).square())

    def _f(self, s):
        return s + self.a * self._g(s)

    def _df(self, s):
        return 1.0 - 2.0 * (s / self.a) * self._g(s)

    def _window(self, s):
        """Penalty window and its derivative: the metric Gaussian (gauss) or the logistic step at tau (step)."""
        if self.profile == "gauss":
            g = self._g(s)
            return g, -2.0 * s / self.a ** 2 * g
        x = (self.tau - s) / (self.width * self.tau)
        sig = torch.sigmoid(x)
        return sig, -sig * (1.0 - sig) / (self.width * self.tau)

    def _lam(self, s):
        return self.shift * self._window(s)[0] * self._f(s)

    def _dlam(self, s):
        w, dw = self._window(s)
        return self.shift * (w * self._df(s) + dw * self._f(s))

    # matrix functions ----------------------------------------------------------------------------------------------
    def _from_eigen(self, values):
        return (self.u * values[None, :]) @ self.u.mT

    def _divided(self, values, derivative):
        """Divided-difference matrix G_ij = (g_i - g_j)/(s_i - s_j), g'(s_i) on (near-)degenerate pairs."""
        ds = self.s[:, None] - self.s[None, :]
        dv = values[:, None] - values[None, :]
        mean = 0.5 * (derivative[:, None] + derivative[None, :])
        close = ds.abs() <= 1e-12 * torch.clamp(self.s.abs()[:, None].maximum(self.s.abs()[None, :]), min=1.0)
        return torch.where(close, mean, dv / torch.where(close, torch.ones_like(ds), ds))

    def frechet(self, which, e):
        """D g(S)[E] for g = f ('metric') or lambda ('penalty'); self-adjoint in the Frobenius product."""
        values, derivative = (self.f, self.df) if which == "metric" else (self.lam, self.dlam)
        e = e.to(self.u)
        e = 0.5 * (e + e.mT)
        return self.u @ ((self.u.mT @ e @ self.u) * self._divided(values, derivative)) @ self.u.mT

    def pulay(self, w, relaxed):
        """W_eff with -Tr(W dS~) + Tr(P_rel dL) = -Tr(W_eff dS): the metric's Pulay density for the true-S overlap
        derivative contraction (W: overlap multiplier in the S~ metric; relaxed: the density contracting h)."""
        return (self.frechet("metric", w) - self.frechet("penalty", relaxed)).to(w)


if __name__ == "__main__":                # self-check of the Frechet derivatives against finite differences
    torch.manual_seed(0)
    n = 40
    a = torch.randn(n, n, dtype=torch.float64)
    q, _ = torch.linalg.qr(a)
    s = torch.cat([torch.logspace(-7, -3, 10, dtype=torch.float64), torch.linspace(0.01, 3.0, n - 10, dtype=torch.float64)])
    s[3] = s[4] * (1 + 1e-14)          # a near-degenerate pair
    overlap = (q * s) @ q.mT
    s = torch.cat([s, torch.tensor([0.9e-4, 1.0e-4, 1.05e-4, 1.1e-4], dtype=torch.float64)])   # inside the step window
    n = s.shape[0]
    q, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    overlap = (q * s) @ q.mT
    e = torch.randn(n, n, dtype=torch.float64); e = 0.5 * (e + e.mT)
    w = torch.randn(n, n, dtype=torch.float64); w = 0.5 * (w + w.mT)
    h = 1e-10
    for profile, shift in (("gauss", 5.0), ("step", 20.0)):
        kw = dict(tau=1e-4, shift=shift, profile=profile, width=0.05)
        m = SmoothMetric(overlap, **kw)
        for which, attr in (("metric", "metric"), ("penalty", "penalty")):
            plus = getattr(SmoothMetric(overlap + h * e, **kw), attr)
            minus = getattr(SmoothMetric(overlap - h * e, **kw), attr)
            fd = float((w * (plus - minus)).sum() / (2 * h))
            an = float((m.frechet(which, w) * e).sum())
            print(profile, which, "analytic", f"{an:.8e}", "FD", f"{fd:.8e}",
                  "rel", f"{abs(an - fd) / max(abs(fd), 1e-30):.2e}")
        lift = m.lam / m.f                            # S~-frame lift per eigen-direction (m.s ascending)
        probe = [int(torch.argmin((m.s - v * m.tau).abs())) for v in (0.5, 0.9, 1.0, 1.05, 1.1)]
        print(profile, "min f / tau", f"{float(m.f.min() / m.tau):.3f}", "softened", m.softened,
              "lift (Ha) at s/tau = 0.5, 0.9, 1.0, 1.05, 1.1:", [round(float(lift[i]), 3) for i in probe],
              "max lift above 1.5 tau:", f"{float(lift[m.s > 1.5 * m.tau].max()):.2e}")
