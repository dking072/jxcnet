#!/usr/bin/env python3
"""FP32 uniform-mesh Hartree (Gamma point, any lattice) with the tiled AO machinery: the 5090-friendly counterpart of
the GPU4PySCF multigrid J (whose FP64 collocation runs at the 5090's 1/64 FP64 rate).

  rho_g = sum_{mu nu} P_{mu nu} phi_mu(r_g) phi_nu(r_g)      (lattice-summed AOs on the mesh, FP32 tile GEMMs)
  v = IFFT[ (4 pi / G^2) FFT[rho] ]  (G != 0; FP64 FFT),   E_H = (dv / 2) sum_g rho_g v_g,
  J_{mu nu} = dv sum_g v_g phi_mu(r_g) phi_nu(r_g),
  F_A^H(fixed P) = -dE_H/dR_A through the AO centres (the mesh is fixed in space).

The mesh points are the cell's uniform grid along the lattice vectors, r = (i / n_0) a_0 + (j / n_1) a_1 + (k / n_2) a_2
(PySCF ``cell.gen_uniform_grids`` order is not needed: everything is computed in place), and its G set is PySCF's:
G = m @ B, B = 2 pi A^-T, with the FFT frequencies |m_i| <= n_i / 2 of the given basis (pass a reduced basis,
model.periodic.periodic_lattice.reduce_lattice, for a basis-independent mesh); |G|^2 uses the full metric.
Images of the atoms within the AO reach of the cell parallelepiped supply the lattice sums (image AOs map onto their
parents' AO indices, scripts/w64_tiled_xc.extend_table).  Orthorhombic cells keep the separable box formulas.

Usage (validation): periodic_mesh_hartree.py <record.npz> [--mesh 120 160 200] [--repeat 2]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
MEV = 27211.386245988 / BOHR_ANG


def fourier_resample(x, shape_from, shape_to):
    """Band-limited resampling of a real periodic field [prod(shape_from)] to shape_to (odd sizes: symmetric
    frequency ranges): zero-padding or truncation of the centred spectrum, values preserved."""
    f = torch.fft.fftshift(torch.fft.fftn(x.reshape(shape_from).double()))
    out = torch.zeros(tuple(shape_to), dtype=f.dtype, device=f.device)
    src, dst = [], []
    for nf, nt in zip(shape_from, shape_to):
        n = min(nf, nt)
        src.append(slice((nf - n) // 2, (nf - n) // 2 + n))
        dst.append(slice((nt - n) // 2, (nt - n) // 2 + n))
    out[tuple(dst)] = f[tuple(src)]
    scale = float(np.prod(shape_to)) / float(np.prod(shape_from))
    return (torch.fft.ifftn(torch.fft.ifftshift(out)).real * scale).reshape(-1)


def _fft_size(n):
    """Smallest 2^a 3^b 5^c 7^d >= n."""
    while True:
        m = n
        for f in (2, 3, 5, 7):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


def _gaussian_reach(power, tol):
    """Smallest x with exp(-x^2 / 2) (1 + x^power) <= tol: the reach of a Gaussian envelope times a polynomial, in
    units of its width, in real space (spreading cutoff) and in G space (alias distance)."""
    x = 1.0
    while math.exp(-0.5 * x * x) * (1.0 + x ** power) > tol:
        x += 0.01
    return x


class MeshHartree:
    """Hartree energy, AO operator and fixed-P force on an n_0 x n_1 x n_2 uniform mesh of a periodic cell."""

    def __init__(self, basis, cell_bohr, mesh, *, device="cuda", ao_threshold=1e-8, dtype=torch.float32,
                 tile_points=1024, batch_elements=1 << 24, local_pp_backend="auto", spread_tol=1e-13,
                 spread_chunk=1 << 22, spread_triton=None):
        """``local_pp_backend``: how the GTH local part (local_pp_g, local_pp_structure_gradient) sums over atoms:
        "spread" (linear: each ion's Gaussian on a finer FFT grid within its reach, cut to the mesh's G set; exact to
        ``spread_tol`` relative), "dense" (the per-atom structure-factor contraction, O(atoms x mesh)) or "auto"
        (spread on odd meshes, every production mesh; dense on even ones, whose one-sided Nyquist planes the
        band-limited real-space field does not represent).  ``spread_triton``: fused Triton spreading / gathering
        (None: on CUDA when Triton imports; False: the torch reference path)."""
        from scripts.qm9_b97_tiled import build_shell_table
        if local_pp_backend not in ("auto", "spread", "dense"):
            raise ValueError(f"local_pp_backend {local_pp_backend!r}")
        from model.periodic.periodic_lattice import is_orthorhombic
        self.device = torch.device(device)
        self.cell = torch.as_tensor(cell_bohr, dtype=torch.float64, device=self.device)
        self.orthorhombic = is_orthorhombic(self.cell)
        self.lengths = self.cell.diagonal() if self.orthorhombic else None
        self.inverse = torch.linalg.inv(self.cell)
        self.volume = float(torch.prod(self.lengths)) if self.orthorhombic else abs(float(torch.linalg.det(self.cell)))
        self.mesh = [int(m) for m in (mesh if hasattr(mesh, "__len__") else (mesh,) * 3)]
        self.dtype, self.tile_points, self.batch_elements = dtype, int(tile_points), int(batch_elements)
        self.table = build_shell_table(basis, ao_threshold, self.device)
        self.ao_reach = max(float(g.cutoff.max()) for g in self.table.groups)
        if self.orthorhombic:
            axes = [torch.arange(n, dtype=torch.float64, device=self.device) * (float(l) / n)
                    for n, l in zip(self.mesh, self.lengths)]
            self.points = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            self.dv = self.volume / float(np.prod(self.mesh))
            g = [torch.fft.fftfreq(n, d=1.0 / n, device=self.device, dtype=torch.float64) * (2 * math.pi / float(l))
                 for n, l in zip(self.mesh, self.lengths)]
            gz = torch.fft.rfftfreq(self.mesh[2], d=1.0 / self.mesh[2], device=self.device,
                                    dtype=torch.float64) * (2 * math.pi / float(self.lengths[2]))
            g2 = g[0][:, None, None] ** 2 + g[1][None, :, None] ** 2 + gz[None, None, :] ** 2
            self.g_axes = (g[0], g[1], gz)
        else:
            axes = [torch.arange(n, dtype=torch.float64, device=self.device) / n for n in self.mesh]
            self.points = (torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3) @ self.cell).contiguous()
            self.dv = self.volume / float(np.prod(self.mesh))
            # integer FFT frequencies m_i (rfft half spectrum on the last axis); G = m @ B with B = 2 pi A^-T
            m = [torch.fft.fftfreq(n, d=1.0 / n, device=self.device, dtype=torch.float64) for n in self.mesh[:2]]
            m.append(torch.fft.rfftfreq(self.mesh[2], d=1.0 / self.mesh[2], device=self.device, dtype=torch.float64))
            self.m_axes = tuple(m)
            self.recip = 2 * math.pi * self.inverse.mT
            gvec = (m[0][:, None, None, None] * self.recip[0] + m[1][None, :, None, None] * self.recip[1]
                    + m[2][None, None, :, None] * self.recip[2])
            g2 = gvec.square().sum(-1)
            self.g_axes = None
        self.coulomb_g = torch.where(g2 > 0, 4 * math.pi / g2.clamp_min(1e-30), torch.zeros_like(g2))
        from scripts.qm9_b97_tiled import kd_tiles
        self.tiling = kd_tiles(self.points, self.tile_points)          # the mesh never moves: tile once
        self.g2 = g2
        # rfft half-spectrum multiplicity (Parseval weights): interior kz planes count twice
        mult = torch.full((self.mesh[2] // 2 + 1,), 2.0, dtype=torch.float64, device=self.device)
        mult[0] = 1.0
        if self.mesh[2] % 2 == 0:
            mult[-1] = 1.0
        self.multiplicity = mult
        self.plan = None
        self.pseudo = None
        self.local_part2 = False
        odd = all(n % 2 == 1 for n in self.mesh)
        if local_pp_backend == "spread" and not odd:
            raise ValueError("local_pp_backend='spread' needs an odd mesh")
        self.local_pp_spread = local_pp_backend == "spread" or (local_pp_backend == "auto" and odd)
        self.spread_tol, self.spread_chunk, self.spread_triton = float(spread_tol), int(spread_chunk), spread_triton
        self._spread = None

    def set_pseudo(self, charges, rloc, local_coefficients=None):
        """GTH long-range local part (PySCF get_gth_vlocG_part1 convention) for atoms with valence charges Z_A
        and r_loc,A [N]: V(G) = -sum_A e^{-i G.R_A} Z_A (4 pi / G^2) exp(-r_loc^2 G^2 / 2), V(0) = sum_A 2 pi Z r_loc^2.
        ``local_coefficients`` (C_1..C_4 per atom, [N, <=4]): also the short-range local part 2 on the mesh,
        exp(-r^2 / 2 r_loc^2) sum_i C_i (r / r_loc)^(2i-2), whose transform (GTH 1996, eq. 5) is
        (2 pi)^(3/2) r_loc^3 exp(-x / 2) [C_1 + C_2 (3 - x) + C_3 (15 - 10 x + x^2) + C_4 (105 - 105 x + 21 x^2 - x^3)],
        x = (G r_loc)^2; then h_core needs no host part-2 matrix or gradient (pyscf_core_terms(local_part2=False))."""
        z = torch.as_tensor(charges, dtype=torch.float64, device=self.device)
        c = torch.zeros(len(z), 4, dtype=torch.float64, device=self.device)
        if local_coefficients is not None:
            for a, coeff in enumerate(local_coefficients):
                c[a, :len(coeff)] = torch.as_tensor(np.asarray(coeff, dtype=np.float64), device=self.device)
        self.pseudo = (z, torch.as_tensor(rloc, dtype=torch.float64, device=self.device), c)
        self.local_part2 = local_coefficients is not None
        self._spread = None

    def _element_groups(self):
        z, rl, c = self.pseudo
        keys = torch.cat([z[:, None], rl[:, None], c], -1)
        uniq, inverse = torch.unique(keys, dim=0, return_inverse=True)
        return uniq, inverse

    def _part2_form(self, rl, c):
        """GTH local part 2 form factor V_2(G) of one element (no structure factor) on the half spectrum."""
        x = rl * rl * self.g2
        poly = c[0] + c[1] * (3.0 - x) + c[2] * (15.0 - 10.0 * x + x * x) + c[3] * (105.0 - 105.0 * x + 21.0 * x * x - x ** 3)
        return (2.0 * math.pi) ** 1.5 * rl ** 3 * torch.exp(-0.5 * x) * poly

    def _phases(self, positions, atoms):
        """sum over ``atoms`` of exp(-i G.R) on the rfft half spectrum [n0, n1, n2/2+1] (complex128); a general cell
        factorizes over the fractional coordinates s (G.R = 2 pi m.s)."""
        if self.g_axes is None:
            gx, gy, gz = (2 * math.pi * m for m in self.m_axes)
            r = positions[atoms].double() @ self.inverse
        else:
            gx, gy, gz = self.g_axes
            r = positions[atoms].double()
        px = torch.exp(-1j * gx[None, :] * r[:, 0:1])
        py = torch.exp(-1j * gy[None, :] * r[:, 1:2])
        pz = torch.exp(-1j * gz[None, :] * r[:, 2:3])
        return torch.einsum("ai,aj,ak->ijk", px, py, pz)

    def local_pp_g(self, positions):
        """V_loc^(1)(G) on the half spectrum (energy convention: E = (1/V) sum_G rho(G)^* V(G))."""
        if self.local_pp_spread:
            return self._local_pp_g_spread(positions)
        return self._local_pp_g_dense(positions)

    def _local_pp_g_dense(self, positions):
        uniq, inverse = self._element_groups()
        out = torch.zeros_like(self.g2, dtype=torch.complex128)
        for e, key in enumerate(uniq):
            z, rl, c = key[0], key[1], key[2:]
            atoms = torch.nonzero(inverse == e).flatten()
            form = z * self.coulomb_g * torch.exp(-0.5 * rl * rl * self.g2)
            form = torch.where(self.g2 > 0, form, -2.0 * math.pi * z * rl * rl * torch.ones_like(form))
            if self.local_part2:
                form = form - self._part2_form(rl, c)
            out -= form * self._phases(positions.detach(), atoms)
        return out

    def local_pp_structure_gradient(self, rho, positions):
        """dE_loc1/dR_A through the structure factors (ions moving at fixed AO density): [N, 3].

        E = -sum_A Re sum_G F_e(G) e^{-i G.R_A} with F_e = conj(rho(G)) V_e(G) mult / V."""
        if self.local_pp_spread:
            return self._structure_gradient_spread(rho, positions)
        return self._structure_gradient_dense(rho, positions)

    def _structure_gradient_dense(self, rho, positions):
        """The phase factorizes over the three axes, so the G sums are three complex contractions per element (no
        per-atom loop), each O(atoms x mesh).  A general cell: the same contractions in fractional coordinates
        (2 pi m_i for G_i), then dE/dR = dE/ds A^-T."""
        uniq, inverse = self._element_groups()
        rho_g = torch.fft.rfftn(rho.reshape(self.mesh)) * self.dv                 # rho(G)
        general = self.g_axes is None
        gx, gy, gz = (2 * math.pi * m for m in self.m_axes) if general else self.g_axes
        grad = torch.zeros(positions.shape[0], 3, dtype=torch.float64, device=self.device)
        volume = self.volume
        r = positions.detach().double() @ self.inverse if general else positions.detach().double()
        for e, key in enumerate(uniq):
            z, rl, c = key[0], key[1], key[2:]
            atoms = torch.nonzero(inverse == e).flatten()
            form = torch.where(self.g2 > 0, z * self.coulomb_g * torch.exp(-0.5 * rl * rl * self.g2),
                               torch.zeros_like(self.g2))
            if self.local_part2:
                form = form - self._part2_form(rl, c)
            field = torch.conj(rho_g) * form * self.multiplicity / volume              # [n0, n1, n2']
            ra = r[atoms]
            px = torch.exp(-1j * ra[:, 0:1] * gx[None, :])                            # [A, n0]
            py = torch.exp(-1j * ra[:, 1:2] * gy[None, :])
            pz = torch.exp(-1j * ra[:, 2:3] * gz[None, :])
            # d/dR_k of e^{-iG.R} = -i G_k e^{-iG.R};  dE/dR_k = -Re sum_G F (-i G_k) e^{-iG.R}
            t_z = torch.einsum("ijk,ak->aij", field, pz)                              # [A, n0, n1]
            t_zg = torch.einsum("ijk,ak->aij", field, pz * gz[None, :])
            t_y = torch.einsum("aij,aj->ai", t_z, py)                                 # [A, n0]
            t_yg = torch.einsum("aij,aj->ai", t_z, py * gy[None, :])
            t_zy = torch.einsum("aij,aj->ai", t_zg, py)
            gxv = torch.einsum("ai,ai->a", t_y, px * gx[None, :])
            gyv = torch.einsum("ai,ai->a", t_yg, px)
            gzv = torch.einsum("ai,ai->a", t_zy, px)
            grad[atoms] = -torch.real(-1j * torch.stack([gxv, gyv, gzv], -1))
        return grad @ self.inverse.mT if general else grad

    # ------------------------------------------------------------------ linear local part (real-space spreading)
    #
    # The local part is a sum of ion functions with Gaussian envelopes,  V(G) = sum_A f_e(G) e^{-i G.R_A}:
    #   part 1:  f = -(4 pi / G^2) rho_c^(G),  rho_c(r) = Z (2 pi r_loc^2)^{-3/2} exp(-r^2 / 2 r_loc^2)  (Gaussian ion),
    #   part 2:  f = V_2^(G),                  V_2(r) = exp(-r^2 / 2 r_loc^2) sum_i C_i (r / r_loc)^{2i-2},
    # so each ion's rho_c / V_2 is spread in real space (within its reach) onto a finer grid of M >= n points per axis,
    # FFT'd and cut to the mesh's G set: the same band-limited V(G) as the structure-factor sum, while the work per ion
    # is constant.  M puts the first alias of every kept mode where the Gaussian has decayed to ``spread_tol``.  The
    # structure gradient is the transpose: the band-limited fields u1 = (1/V) sum (4 pi / G^2) rho(G) e^{iGr} and
    # u2 = (1/V) sum_{G != 0} rho(G) e^{iGr} on the fine grid, contracted with grad rho_c and grad V_2 around each ion.
    # Spreading and gathering are fused Triton kernels on CUDA (scripts/periodic_local_pp_triton.py), torch otherwise.

    def _spread_setup(self):
        if self._spread is not None:
            return self._spread
        uniq, inverse = self._element_groups()
        elements, k_need = [], 0.0
        for e, key in enumerate(uniq):
            z, rl, c = float(key[0]), float(key[1]), key[2:].clone()
            nz = torch.nonzero(c != 0).flatten() if self.local_part2 else c.new_zeros(0, dtype=torch.long)
            power = 2 * (int(nz.max()) if len(nz) else 0) + 1        # polynomial degree in r / r_loc, + one gradient
            x = _gaussian_reach(power, self.spread_tol)
            norm = z * (2.0 * math.pi * rl * rl) ** -1.5
            par = torch.cat([torch.tensor([norm], dtype=torch.float64, device=self.device), c,
                             torch.tensor([-norm / (rl * rl), -2.0 / (rl * rl)], dtype=torch.float64, device=self.device)])
            elements.append(dict(z=z, rl=rl, c=c, norm=norm, par=par.contiguous(), part2=bool(len(nz)), x=x,
                                 atoms=torch.nonzero(inverse == e).flatten()))
            k_need = max(k_need, x / rl)
        # the first alias of a kept mode (|m_i| <= n_i / 2) along axis i lies 2 pi (M_i - n_i / 2) / |a_i| away in |G|
        # (G.a_i / |a_i| = 2 pi m_i / |a_i|): M_i >= k_need |a_i| / 2 pi + n_i / 2 puts it beyond k_need
        lengths = ([float(v) for v in self.lengths] if self.orthorhombic else
                   torch.linalg.vector_norm(self.cell, dim=1).tolist())
        fine = [_fft_size(max(n, int(math.ceil(k_need * l / (2.0 * math.pi) + n / 2.0)))) for n, l in zip(self.mesh, lengths)]
        if self.orthorhombic:
            h = torch.tensor([l / m for l, m in zip(lengths, fine)], dtype=torch.float64, device=self.device)
            step, spacing = None, h.tolist()
            hn = float(h.norm())
        else:
            from model.periodic.periodic_lattice import perpendicular_widths
            h = None
            step = self.cell / torch.tensor(fine, dtype=torch.float64, device=self.device)[:, None]    # fine steps
            spacing = (perpendicular_widths(self.cell) / np.asarray(fine)).tolist()     # perpendicular fine spacing
            hn = max(float(torch.linalg.vector_norm(step[0] + s1 * step[1] + s2 * step[2]))
                     for s1 in (-1.0, 1.0) for s2 in (-1.0, 1.0))                       # longest fine-cell diagonal
        for el in elements:
            rcut = el["x"] * el["rl"]
            w = [int(math.ceil(rcut / float(hi))) + 1 for hi in spacing]
            axes = [torch.arange(-wi, wi + 1, device=self.device) for wi in w]
            off = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            disp = off * h if self.orthorhombic else off.double() @ step
            keep = (disp.square().sum(-1) <= (rcut + hn) ** 2)
            el["offsets"] = off[keep].contiguous()
            el["offsets32"] = el["offsets"].int().contiguous()
            el["half"], el["widths"] = w, [2 * wi + 1 for wi in w]
            if self.orthorhombic:
                el["axis_steps"] = [torch.arange(-wi, wi + 1, device=self.device, dtype=torch.float64) * hi
                                    for wi, hi in zip(w, h.tolist())]
            else:
                el["displacements"] = (el["offsets"].double() @ step).contiguous()
        crop = [torch.remainder(torch.fft.fftfreq(n, d=1.0 / n, device=self.device).round().long(), m)
                for n, m in zip(self.mesh[:2], fine[:2])]
        crop.append(torch.arange(self.mesh[2] // 2 + 1, device=self.device))
        use_triton = self.spread_triton and self.orthorhombic   # fused kernels: separable per-axis envelope tables
        if self.spread_triton is None and self.orthorhombic:
            try:
                import scripts.periodic_local_pp_triton  # noqa: F401
                use_triton = self.device.type == "cuda"
            except ImportError:
                use_triton = False
        self._spread = dict(elements=elements, fine=fine, h=h, step=step, crop=crop, triton=bool(use_triton),
                            fine_m=torch.tensor(fine, device=self.device),
                            support_points=[int(el["offsets"].shape[0]) for el in elements])
        return self._spread

    def _ion_tables(self, sp, el, r):
        """Per-ion fine-grid base index [a, 3] and per-axis tables [a, W0 + W1 + W2] of e^{-d^2 / 2 r_loc^2},
        d^2 / r_loc^2 and d (d = r'_k - R_k at offsets -w..w): the envelope and q of a support point are the product /
        sum of its three axis entries."""
        ra = r[el["atoms"]]
        base = torch.floor(ra / sp["h"]).long()
        frac = ra - base * sp["h"]
        d = torch.cat([steps[None] - frac[:, k:k + 1] for k, steps in enumerate(el["axis_steps"])], 1).contiguous()
        q = d.square() / (el["rl"] * el["rl"])
        return base.contiguous(), torch.exp(-0.5 * q).contiguous(), q.contiguous(), d

    def _ion_chunks(self, sp, el, r):
        """torch path: (atoms, flat fine-grid indices [a, P], displacements [a, P, 3], q, e^{-q/2}) per ion chunk (a
        general cell: base fine index from the fractional coordinates, Cartesian displacements of the offsets)."""
        step = max(1, self.spread_chunk // int(el["offsets"].shape[0]))
        atoms = el["atoms"]
        m1, m2 = sp["fine"][1], sp["fine"][2]
        for a0 in range(0, len(atoms), step):
            ids = atoms[a0:a0 + step]
            if self.orthorhombic:
                base = torch.floor(r[ids] / sp["h"]).long()
                frac = r[ids] - base * sp["h"]
            else:
                base = torch.floor((r[ids] @ self.inverse) * sp["fine_m"]).long()
                frac = r[ids] - base.double() @ sp["step"]
            idx = torch.remainder(base[:, None, :] + el["offsets"][None], sp["fine_m"])
            d = ((el["offsets"] * sp["h"]) if self.orthorhombic else el["displacements"])[None] - frac[:, None]
            q = d.square().sum(-1) / (el["rl"] * el["rl"])
            yield ids, (idx[..., 0] * m1 + idx[..., 1]) * m2 + idx[..., 2], d, q, torch.exp(-0.5 * q)

    @staticmethod
    def _poly(c, q, derivative=False):
        if derivative:
            return c[1] + q * (2.0 * c[2] + q * 3.0 * c[3])
        return c[0] + q * (c[1] + q * (c[2] + q * c[3]))

    def _wrapped(self, positions):
        from model.periodic.periodic_lattice import wrap_offset
        r = positions.detach().double()
        return r - wrap_offset(r, self.cell)

    def _crop(self, sp, spectrum):
        c0, c1, c2 = sp["crop"]
        return spectrum.index_select(0, c0).index_select(1, c1)[:, :, :len(c2)]

    def _pad(self, sp, half):
        m = sp["fine"]
        out = torch.zeros(m[0], m[1], m[2] // 2 + 1, dtype=torch.complex128, device=self.device)
        c0, c1, c2 = sp["crop"]
        out[c0[:, None, None], c1[None, :, None], c2[None, None, :]] = half
        return out

    @torch.no_grad()
    def _local_pp_g_spread(self, positions):
        sp = self._spread_setup()
        r = self._wrapped(positions)
        m = sp["fine"]
        npts = m[0] * m[1] * m[2]
        dvf = self.volume / npts
        part2 = any(el["part2"] for el in sp["elements"])
        charge = torch.zeros(npts, dtype=torch.float64, device=self.device)
        v2 = torch.zeros(npts, dtype=torch.float64, device=self.device) if part2 else None
        const0 = 0.0
        for el in sp["elements"]:
            const0 += 2.0 * math.pi * el["z"] * el["rl"] ** 2 * len(el["atoms"])
            if sp["triton"]:
                from scripts.periodic_local_pp_triton import spread
                spread(charge, v2 if el["part2"] else None, sp, el, self._ion_tables(sp, el, r), el["par"])
                continue
            for _, flat, _, q, g in self._ion_chunks(sp, el, r):
                flat = flat.reshape(-1)
                charge.index_add_(0, flat, (el["norm"] * g).reshape(-1))
                if el["part2"]:
                    v2.index_add_(0, flat, (g * self._poly(el["c"], q)).reshape(-1))
        out = -self.coulomb_g * self._crop(sp, torch.fft.rfftn(charge.view(m)) * dvf)
        del charge
        if v2 is not None:
            out += self._crop(sp, torch.fft.rfftn(v2.view(m)) * dvf)
        out[0, 0, 0] += const0
        return out

    @torch.no_grad()
    def _structure_gradient_spread(self, rho, positions):
        sp = self._spread_setup()
        r = self._wrapped(positions)
        m = sp["fine"]
        npts = m[0] * m[1] * m[2]
        dvf = self.volume / npts
        rho_g = torch.fft.rfftn(rho.reshape(self.mesh).double())
        scale = npts / float(np.prod(self.mesh))
        u1 = torch.fft.irfftn(self._pad(sp, self.coulomb_g * rho_g), s=m).reshape(-1) * scale
        u2 = None
        if any(el["part2"] for el in sp["elements"]):
            rho_g[0, 0, 0] = 0.0
            u2 = torch.fft.irfftn(self._pad(sp, rho_g), s=m).reshape(-1) * scale
        del rho_g
        grad = torch.zeros(positions.shape[0], 3, dtype=torch.float64, device=self.device)
        for el in sp["elements"]:
            if sp["triton"]:
                from scripts.periodic_local_pp_triton import gather
                gather(grad, u1, u2 if el["part2"] else None, sp, el, self._ion_tables(sp, el, r), el["par"])
                continue
            rl2 = el["rl"] * el["rl"]
            for ids, flat, d, q, g in self._ion_chunks(sp, el, r):
                # dE/dR_A = int u1 grad rho_c(r - R_A) - int u2 grad V_2(r - R_A);
                # grad rho_c = -(d / r_loc^2) rho_c,  grad V_2 = (2 d / r_loc^2) e^{-q/2} (P'(q) - P(q) / 2)
                w = (-el["norm"] / rl2) * g * u1[flat]
                if el["part2"]:
                    w = w + (-2.0 / rl2) * g * (self._poly(el["c"], q, True) - 0.5 * self._poly(el["c"], q)) * u2[flat]
                grad.index_add_(0, ids, torch.einsum("ap,apk->ak", w, d))
        return grad * dvf

    def prepare(self, positions):
        """Images and the tiled AO plan of the mesh at one geometry (positions bohr [N,3])."""
        from scripts.m2_tiled_plan import build_plan          # qm9_b97_tiled.build_plan's plan, fewer launches
        from scripts.w64_tiled_xc import extend_table, periodic_extension
        from model.periodic.periodic_lattice import wrap_offset
        offset = wrap_offset(positions, self.cell)
        wrapped = positions - offset
        parent, shift = periodic_extension(wrapped.detach(), self.cell, self.ao_reach + 1.0)
        self.parent, self.shift = parent, shift
        extended = wrapped[parent] + shift
        self.plan = build_plan(self.points, extended.detach(), extend_table(self.table, parent),
                               tile_points=self.tile_points, batch_elements=self.batch_elements, tiling=self.tiling)
        return extended

    @torch.no_grad()
    def density(self, density_matrix, extended):
        from scripts.qm9_b97_tiled import features_pass
        rho, _ = features_pass(self.plan, density_matrix[None], self.points, extended.detach(), gradient=False,
                               dtype=self.dtype)
        return rho[0]

    @torch.no_grad()
    def potential(self, rho):
        field = rho.reshape(self.mesh)
        return torch.fft.irfftn(self.coulomb_g * torch.fft.rfftn(field), s=self.mesh).reshape(-1)

    @torch.no_grad()
    def operator_and_force(self, density_matrix, potential, extended, *, force=True):
        """(J [nao, nao], AO-centre bar dE_H/dR_ext [M, 3] or None) for the mesh potential."""
        from scripts.qm9_b97_tiled import vjp_pass
        p_bar, _, a_bar = vjp_pass(self.plan, density_matrix[None], self.points, extended.detach(),
                                   (self.dv * potential)[None], want_density=True, want_geometry=force,
                                   dtype=self.dtype)
        return p_bar[0], a_bar

    def evaluate(self, density_matrix, positions, *, force=True):
        """E_H, J and (with ``force``) the fixed-P Hartree force on the cell atoms [N, 3]."""
        extended = self.prepare(positions)
        rho = self.density(density_matrix, extended)
        v = self.potential(rho)
        energy = 0.5 * self.dv * float(torch.dot(rho, v))
        j, a_bar = self.operator_and_force(density_matrix, v, extended, force=force)
        out = dict(energy=energy, operator=0.5 * (j + j.mT), electrons=self.dv * float(rho.sum()))
        if force:
            # vjp_pass: sum_g rho_bar_g d rho_g / dR with rho_bar = dv v = dE_H / d rho (E_H quadratic in rho)
            grad = torch.zeros_like(positions, dtype=torch.float64).index_add_(0, self.parent, a_bar.double())
            out["force"] = -grad
        return out


def pyscf_core_terms(cell, density_matrix=None, matrices=True, local_part2=True):
    """CPU PySCF pieces of h_core that are not on the mesh: kinetic, GTH local part 2 and nonlocal (FP64), and with a
    density matrix their fixed-P nuclear gradients dE/dR [N, 3] (``matrices=False``: the gradients only).
    ``local_part2=False``: part 2 is on the mesh (MeshHartree.set_pseudo(local_coefficients=...)); its entries are
    zero here."""
    from pyscf.pbc.gto.pseudo import pp_int
    out = {}
    if matrices:
        t = np.asarray(cell.pbc_intor("int1e_kin", hermi=1))
        vnl = np.asarray(pp_int.get_pp_nl(cell)).real
        vloc2 = np.asarray(pp_int.get_pp_loc_part2(cell)).real if local_part2 else np.zeros_like(t)
        if vnl.ndim == 3:
            vnl = vnl[0]
        if vloc2.ndim == 3:
            vloc2 = vloc2[0]
        out = dict(kinetic=t, nonlocal_pp=vnl, local_pp2=vloc2)
    if density_matrix is not None:
        dm = np.asarray(density_matrix)
        ipkin = np.asarray(cell.pbc_intor("int1e_ipkin", comp=3))          # <d mu / dr | T | nu>
        grad = np.zeros((cell.natm, 3))
        for atom, (_, _, a0, a1) in enumerate(cell.aoslice_by_atom()):
            grad[atom] -= 2.0 * np.einsum("xij,ij->x", ipkin[:, a0:a1], dm[a0:a1])
        g_nl = np.asarray(pp_int.vppnl_nuc_grad(cell, dm))
        g_l2 = np.asarray(pp_int.vpploc_part2_nuc_grad(cell, dm)) if local_part2 else np.zeros((cell.natm, 3))
        out.update(grad_kinetic=grad, grad_nonlocal_pp=g_nl.reshape(cell.natm, 3),
                   grad_local_pp2=g_l2.reshape(cell.natm, 3))
    return out


def gpu_core_available():
    """gpu4pyscf's periodic one-electron integrals importable here (cluster env: gpu_env.sh; locally the cu13 overlay
    with its lib/ on LD_LIBRARY_PATH)."""
    try:
        from gpu4pyscf.pbc.gto import int1e  # noqa: F401
        from gpu4pyscf.pbc.grad.pp import vppnl_nuc_grad  # noqa: F401
        return True
    except Exception:
        return False


def _host(a):
    return np.asarray(a.get() if hasattr(a, "get") else a)


def core_matrices(cell, local_part2=True, backend="cpu"):
    """(S, T + V_nl [+ V_loc2]) of h_core's non-mesh part: host PySCF, or ``backend="gpu"`` gpu4pyscf (CUDA
    torch tensors; part 2, if requested, stays on the host)."""
    if backend != "gpu":
        terms = pyscf_core_terms(cell, local_part2=local_part2)
        return (np.asarray(cell.pbc_intor("int1e_ovlp", hermi=1)),
                terms["kinetic"] + terms["nonlocal_pp"] + terms["local_pp2"])
    import cupy as cp
    from gpu4pyscf.pbc.gto import int1e
    from gpu4pyscf.pbc.gto.pseudo.pp_int import get_pp_nl_gpu
    vnl = cp.asarray(get_pp_nl_gpu(cell)).real
    h = cp.asarray(int1e.int1e_kin(cell)).reshape(vnl.shape[-2:]) + (vnl[0] if vnl.ndim == 3 else vnl)
    s = cp.asarray(int1e.int1e_ovlp(cell)).reshape(h.shape)
    s, h = torch.from_dlpack(cp.ascontiguousarray(s)).double(), torch.from_dlpack(cp.ascontiguousarray(h)).double()
    if local_part2:
        from pyscf.pbc.gto.pseudo import pp_int
        v2 = np.asarray(pp_int.get_pp_loc_part2(cell)).real
        h = h + torch.as_tensor(v2[0] if v2.ndim == 3 else v2, device=h.device)
    return s, h


def core_force_terms(cell, density_matrix, energy_weighted, *, local_part2=True, backend="cpu"):
    """Fixed-P nuclear gradients [N, 3] (numpy) of the non-mesh h_core (kinetic + GTH nonlocal [+ local part 2]), the
    overlap Pulay term 2 W:dS/dR, and the Ewald ion gradient: (core, pulay, ewald).  ``backend="gpu"``: gpu4pyscf's
    periodic int1e / PP gradients on the device (1e-13 from PySCF; W64 0.19 s on a 5090), no host OpenMP: on
    cluster nodes the host path left 4-13 s of force_cpu_wait per MD step.  Matrices may be torch, numpy or cupy."""
    from pyscf.pbc.gto import ewald_methods
    ewald = np.asarray(ewald_methods.ewald_nuc_grad(cell))
    if backend != "gpu":
        dm, wm = (_host(m.detach().cpu() if hasattr(m, "detach") else m) for m in (density_matrix, energy_weighted))
        terms = pyscf_core_terms(cell, dm, matrices=False, local_part2=local_part2)
        ipovlp = np.asarray(cell.pbc_intor("int1e_ipovlp", comp=3))
        pulay = np.zeros((cell.natm, 3))
        for atom, (_, _, a0, a1) in enumerate(cell.aoslice_by_atom()):
            pulay[atom] = 2.0 * np.einsum("xij,ij->x", ipovlp[:, a0:a1], wm[a0:a1])
        return terms["grad_kinetic"] + terms["grad_nonlocal_pp"] + terms["grad_local_pp2"], pulay, ewald
    import cupy as cp
    from gpu4pyscf.pbc.gto import int1e
    from gpu4pyscf.pbc.grad.pp import vppnl_nuc_grad
    from gpu4pyscf.pbc.grad.rhf import contract_h1e_dm
    dm, wm = (cp.from_dlpack(m.detach().double().contiguous()) if hasattr(m, "detach") else cp.asarray(m)
              for m in (density_matrix, energy_weighted))
    core = -_host(contract_h1e_dm(cell, int1e.int1e_ipkin(cell), dm, hermi=1)) + \
        _host(vppnl_nuc_grad(cell, dm)).reshape(cell.natm, 3)
    if local_part2:
        from pyscf.pbc.gto.pseudo import pp_int
        core = core + np.asarray(pp_int.vpploc_part2_nuc_grad(cell, _host(dm))).reshape(cell.natm, 3)
    pulay = _host(contract_h1e_dm(cell, int1e.int1e_ipovlp(cell), wm, hermi=1))
    return core, pulay, ewald


def validate_core(rec, cell, basis, mesh, P, mo, nocc, r, dev):
    """h_core = T + V_nl + V_loc2 (PySCF) + V_loc1 (mesh) and its fixed-P force vs the record."""
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)  # noqa: E731
    hartree = MeshHartree(basis, rec["cell_bohr"], mesh)
    pseudo = cell._pseudo
    hartree.set_pseudo([cell.atom_charge(i) for i in range(cell.natm)],
                       [pseudo[cell.atom_pure_symbol(i)][1] for i in range(cell.natm)])
    torch.cuda.synchronize(); tick = time.perf_counter()
    terms = pyscf_core_terms(cell, np.asarray(rec["density_matrix"]))
    t_cpu = time.perf_counter() - tick
    tick = time.perf_counter()
    extended = hartree.prepare(r)
    v1 = torch.fft.irfftn(hartree.local_pp_g(r), s=hartree.mesh).reshape(-1) / hartree.dv
    vloc1, a_bar = hartree.operator_and_force(P, v1, extended, force=True)
    rho = hartree.density(P, extended)
    g_sf = hartree.local_pp_structure_gradient(rho, r)
    torch.cuda.synchronize(); t_mesh = time.perf_counter() - tick
    g_ao = torch.zeros_like(r).index_add_(0, hartree.parent, a_bar.double())
    h = T(terms["kinetic"] + terms["nonlocal_pp"] + terms["local_pp2"]) + 0.5 * (vloc1 + vloc1.mT)
    target_h = T(rec["hcore"])
    err = mo.mT @ (h - target_h) @ mo * 1000
    grad = T(terms["grad_kinetic"] + terms["grad_nonlocal_pp"] + terms["grad_local_pp2"]) + g_ao + g_sf
    target_f = T(rec["force_core_fixed_p_ha_per_bohr"])
    return dict(mesh=mesh, core=True, cpu_s=round(t_cpu, 3), mesh_s=round(t_mesh, 3),
                energy_error_mha=1000 * (float((P * h).sum()) - float(np.asarray(rec["energy_one_electron_ha"]))),
                hcore_max_err=float((h - target_h).abs().max()), ov_rmse_mha=float(err[:nocc, nocc:].square().mean().sqrt()),
                oo_rmse_mha=float(err[:nocc, :nocc].square().mean().sqrt()),
                force_rmse_mev_per_ang=float(((-grad - target_f) * MEV).square().mean().sqrt()),
                force_rmse_flipped=float(((grad - target_f) * MEV).square().mean().sqrt()),
                target_force_rms=float((target_f * MEV).square().mean().sqrt()))


def validate_rvv10(rec, basis, mesh, P, mo, nocc, r, dev, kernel_path, repeat=2):
    """rVV10 (CP2K port, scripts/periodic_rvv10_cp2k.py) on the sampled mesh density vs the record."""
    import cupy as cp
    from scripts.periodic_rvv10_cp2k import load_kernel, rvv10_energy_potential
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)  # noqa: E731
    kernel = load_kernel(kernel_path)
    hartree = MeshHartree(basis, rec["cell_bohr"], mesh)
    for _ in range(repeat):
        torch.cuda.synchronize(); tick = time.perf_counter()
        extended = hartree.prepare(r)
        rho = hartree.density(P, extended)
        torch.cuda.synchronize(); t_rho = time.perf_counter() - tick
        tick = time.perf_counter()
        res = rvv10_energy_potential(cp.from_dlpack(rho.reshape(hartree.mesh)), np.asarray(rec["cell_bohr"]), kernel,
                                     xp=cp)
        cp.cuda.get_current_stream().synchronize(); t_rvv = time.perf_counter() - tick
        tick = time.perf_counter()
        v = torch.from_dlpack(res.potential).reshape(-1)
        op, a_bar = hartree.operator_and_force(P, v, extended, force=True)
        torch.cuda.synchronize(); t_op = time.perf_counter() - tick
    grad = torch.zeros_like(r).index_add_(0, hartree.parent, a_bar.double())
    err = mo.mT @ (0.5 * (op + op.mT) - T(rec["v_rvv10_ao"])) @ mo * 1000
    target_f = T(rec["force_rvv10_fixed_p_ha_per_bohr"])
    return dict(mesh=mesh, rvv10=True, density_s=round(t_rho, 3), rvv10_s=round(t_rvv, 3), operator_force_s=round(t_op, 3),
                energy_error_mha=1000 * (res.energy - float(np.asarray(rec["energy_rvv10_ha"]))),
                ov_rmse_mha=float(err[:nocc, nocc:].square().mean().sqrt()),
                oo_rmse_mha=float(err[:nocc, :nocc].square().mean().sqrt()),
                force_rmse_mev_per_ang=float(((-grad - target_f) * MEV).square().mean().sqrt()),
                target_force_rms=float((target_f * MEV).square().mean().sqrt()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rvv10", type=Path, default=None, help="CP2K rVV10 kernel table: validate rVV10 on the mesh")
    p.add_argument("--core", action="store_true", help="validate h_core (V_loc1 on the mesh + PySCF terms)")
    p.add_argument("record", type=Path)
    p.add_argument("--mesh", type=int, nargs="+", default=[120, 160, 200])
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--ao-threshold", type=float, default=1e-8)
    p.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    p.add_argument("--pseudo", type=Path, default=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"))
    a = p.parse_args()
    from model.periodic.periodic_cell import build_periodic_cell
    from model.grids.ao import extract_basis
    from scripts.w64_records import load_record
    rec = dict(load_record(str(a.record)))
    cell = build_periodic_cell(rec, a.pseudo, precision=1e-10)
    basis = extract_basis(cell, device="cuda")
    dev = torch.device("cuda")
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)  # noqa: E731
    P, mo = T(rec["density_matrix"]), T(rec["mo_coeff"])
    nocc = int((np.asarray(rec["mo_occ"]) > 0).sum())
    r = T(rec["positions_angstrom"]) / BOHR_ANG
    target_e, target_j = float(np.asarray(rec["energy_hartree_ha"])), T(rec["coulomb"])
    target_f = T(rec["force_hartree_fixed_p_ha_per_bohr"])
    if a.rvv10 is not None:
        for n in a.mesh:
            print(json.dumps(validate_rvv10(rec, basis, n, P, mo, nocc, r, dev, a.rvv10)), flush=True)
        return
    if a.core:
        for n in a.mesh:
            print(json.dumps(validate_core(rec, cell, basis, n, P, mo, nocc, r, dev)), flush=True)
        return
    for n in a.mesh:
        hartree = MeshHartree(basis, rec["cell_bohr"], n, ao_threshold=a.ao_threshold,
                              dtype=torch.float32 if a.dtype == "fp32" else torch.float64)
        for _ in range(a.repeat):
            torch.cuda.synchronize(); t = time.perf_counter()
            out = hartree.evaluate(P, r)
            torch.cuda.synchronize(); seconds = time.perf_counter() - t
        err = mo.mT @ (out["operator"] - target_j) @ mo * 1000
        res = dict(mesh=n, mesh_points=hartree.points.shape[0], seconds=round(seconds, 3),
                   electrons=out["electrons"], energy_error_mha=1000 * (out["energy"] - target_e),
                   ov_rmse_mha=float(err[:nocc, nocc:].square().mean().sqrt()),
                   oo_rmse_mha=float(err[:nocc, :nocc].square().mean().sqrt()),
                   force_rmse_mev_per_ang=float(((out["force"] - target_f) * MEV).square().mean().sqrt()),
                   force_ratio=float((out["force"] * target_f).sum() / target_f.square().sum()),
                   target_force_rms=float((target_f * MEV).square().mean().sqrt()), **hartree.plan.stats)
        print(json.dumps(res), flush=True)
        del hartree
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
