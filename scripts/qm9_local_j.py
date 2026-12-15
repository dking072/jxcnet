"""GNN-free local correction to the Gaussian-cell Hartree (no message passing, linear cost).

The deformation Hartree is E_cell (scripts/qm9_gaussian_cell_j.py, parameter-free) plus this
correction.  It is an exactly quadratic function of the cell charges q_g = w_g drho(r_g) on the
B97 points, read through per-atom density moments about each point's owner atom A:

    m_{A,l,n} = sum_{g in A} q_g R_n(|r_g - R_A|) Y_l(r_g - R_A)      (l = 0, 1, 2; n radial)

    E = 1/2 sum_A sum_l <m_{A,l}, W_{Z_A,l} m_{A,l}>                    (element-only, invariant)
      + 1/2 sum_{A != B, R_AB < r_c} f(R_AB) [ q_A K^qq q_B + d_A.d_B K^dd + (d_A.u)(d_B.u) K^du
                                              + 2 q_A K^qd (d_B.u) ]     (element-pair radial couplings)
      + 1/2 a X^2 + X sum_A b_{Z_A} . q_A,        X = sum_g q_g          (cell charge excess)

with q_A = m_{A,0}, d_A = m_{A,1} (Cartesian), u the unit pair vector and K(R) = sum_k phi_k(R) T_k
linear in a radial basis.  All couplings start at zero, so step 0 is the parameter-free cell J.
Cost: O(points * n * 9) pooling + O(pairs * n^2); no geometry network.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.func import functional_call

SPECIES = (1, 6, 7, 8, 9)


def _c2_envelope(distance, cutoff, onset=0.8):
    x = ((distance - onset * cutoff) / ((1.0 - onset) * cutoff)).clamp(0.0, 1.0)
    return 1.0 - x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def _angular(unit):
    """Real l = 0, 1, 2 harmonics (common normalization), [..., 1 + 3 + 5]."""
    x, y, z = unit.unbind(-1)
    s3 = math.sqrt(3.0)
    return (torch.ones_like(x)[..., None], unit,
            torch.stack((s3 * x * y, s3 * y * z, 0.5 * (3.0 * z * z - 1.0), s3 * x * z,
                         0.5 * s3 * (x * x - y * y)), dim=-1))


class LocalHartreeCorrection(nn.Module):
    def __init__(self, radial=8, point_radius=5.0, pair_cutoff=6.0, pair_radial=8, pair_quadrupole=False,
                 global_terms=True):
        super().__init__()
        s, n = len(SPECIES), int(radial)
        index = torch.full((119,), -1, dtype=torch.long)
        index[list(SPECIES)] = torch.arange(s)
        self.register_buffer("species_index", index)
        self.register_buffer("centers", torch.linspace(0.0, point_radius, n))
        self.register_buffer("pair_centers", torch.linspace(0.0, pair_cutoff, pair_radial))
        self.width, self.pair_width = point_radius / (n - 1), pair_cutoff / (pair_radial - 1)
        self.pair_cutoff = float(pair_cutoff)
        self.self_coupling = nn.Parameter(torch.zeros(s, 3, n, n))
        self.pair_qq = nn.Parameter(torch.zeros(s, s, pair_radial, n, n))
        self.pair_dd = nn.Parameter(torch.zeros(s, s, pair_radial, n, n))
        self.pair_du = nn.Parameter(torch.zeros(s, s, pair_radial, n, n))
        self.pair_qd = nn.Parameter(torch.zeros(s, s, pair_radial, n, n))
        # Optional quadrupole pair couplings (v2): axial projections Q^u = Q . Y2(u) against q, d.u and
        # Q^u of the partner, plus the full rotation-invariant contraction Q_A . Q_B.
        self.pair_quadrupole = bool(pair_quadrupole)
        if self.pair_quadrupole:
            self.pair_qQ = nn.Parameter(torch.zeros(s, s, pair_radial, n, n))
            self.pair_dQ = nn.Parameter(torch.zeros(s, s, pair_radial, n, n))
            self.pair_QQa = nn.Parameter(torch.zeros(s, s, pair_radial, n, n))
            self.pair_QQ = nn.Parameter(torch.zeros(s, s, pair_radial, n, n))
        # Global charge-excess couplings (X = sum_g q_g): NOT size-extensive (X grows with the molecule while the
        # couplings are fixed); global_terms=False drops them (v3, size-consistent transfer).
        self.global_terms = bool(global_terms)
        if self.global_terms:
            self.global_xx = nn.Parameter(torch.zeros(()))
            self.global_xq = nn.Parameter(torch.zeros(s, n))
        self.register_buffer("scales", torch.ones(s, 3, n))      # moment RMS per element/l/n
        self.register_buffer("calibrated", torch.zeros((), dtype=torch.bool))

    def moments(self, coordinates, charges, owners, positions, z):
        """(q [A,n], d [A,n,3], quadrupole [A,n,5]) normalized by the calibration scales."""
        rel = coordinates - positions.index_select(0, owners)
        r = rel.norm(dim=-1)
        unit = rel / r.clamp_min(1e-12)[:, None]
        radial = torch.exp(-(((r[:, None] - self.centers) / self.width) ** 2)) * charges[:, None]
        atoms = positions.shape[0]
        out = []
        for l, harmonic in enumerate(_angular(unit)):
            values = radial[:, :, None] * harmonic[:, None, :]
            moment = values.new_zeros(atoms, values.shape[1], values.shape[2]).index_add_(0, owners, values)
            out.append(moment / self.scales[z, l][:, :, None].to(moment))
        return out

    def energy(self, coordinates, charges, owners, positions, numbers):
        z = self.species_index[numbers]
        q, d, quad = self.moments(coordinates, charges, owners, positions, z)
        w = 0.5 * (self.self_coupling + self.self_coupling.transpose(-1, -2)).to(q)
        energy = 0.5 * sum(torch.einsum("anm,anp,apm->", m, w[z, l], m) for l, m in enumerate((q, d, quad)))
        # element-pair radial couplings over ordered pairs within the cutoff
        i, j = torch.meshgrid(torch.arange(len(z), device=z.device), torch.arange(len(z), device=z.device),
                              indexing="ij")
        keep = i != j
        vec = positions[None, :, :] - positions[:, None, :]
        dist = vec.norm(dim=-1)
        keep = keep & (dist < self.pair_cutoff)
        i, j = i[keep], j[keep]
        if len(i):
            r = dist[i, j]
            u = vec[i, j] / r[:, None]
            phi = torch.exp(-(((r[:, None] - self.pair_centers) / self.pair_width) ** 2)) \
                * _c2_envelope(r, self.pair_cutoff)[:, None]
            zi, zj = z[i], z[j]

            def coupling(table):
                return torch.einsum("pk,pknm->pnm", phi.to(q), table[zi, zj].to(q))
            qi, qj, di, dj = q[i, :, 0], q[j, :, 0], d[i], d[j]
            dui, duj = (di * u[:, None, :].to(di)).sum(-1), (dj * u[:, None, :].to(dj)).sum(-1)
            energy = energy + 0.5 * (
                torch.einsum("pn,pnm,pm->", qi, coupling(self.pair_qq), qj)
                + torch.einsum("pnc,pnm,pmc->", di, coupling(self.pair_dd), dj)
                + torch.einsum("pn,pnm,pm->", dui, coupling(self.pair_du), duj)
                + 2.0 * torch.einsum("pn,pnm,pm->", qi, coupling(self.pair_qd), duj))
            if self.pair_quadrupole:
                y2 = _angular(u)[2].to(quad)                                   # [p, 5], even in u
                Qi, Qj = quad[i], quad[j]                                      # [p, n, 5]
                qui, quj = (Qi * y2[:, None]).sum(-1), (Qj * y2[:, None]).sum(-1)
                energy = energy + 0.5 * (
                    2.0 * torch.einsum("pn,pnm,pm->", qi, coupling(self.pair_qQ), quj)
                    + 2.0 * torch.einsum("pn,pnm,pm->", dui, coupling(self.pair_dQ), quj)
                    + torch.einsum("pn,pnm,pm->", qui, coupling(self.pair_QQa), quj)
                    + torch.einsum("pnc,pnm,pmc->", Qi, coupling(self.pair_QQ), Qj))
        if not self.global_terms:
            return energy
        excess = charges.sum()
        return energy + 0.5 * self.global_xx * excess * excess + excess * (self.global_xq[z].to(q) * q[:, :, 0]).sum()


class LocalJ:
    """ColdJ-compatible wrapper: the correction on the frozen B97 grid (no trunk, no GNN)."""

    def __init__(self, boundary, **options):
        self.boundary = boundary
        self.readout = LocalHartreeCorrection(**options).to(boundary.device)
        self.trunk = None
        self.grid_gradients = False

    def parameters(self):
        return dict(self.readout.named_parameters())

    @property
    def scales(self):
        return (self.readout.scales,) if bool(self.readout.calibrated) else None

    @scales.setter
    def scales(self, value):
        self.readout.scales.copy_(value[0].to(self.readout.scales))
        self.readout.calibrated.fill_(True)

    def geometry(self, row, positions, shared, prepared=None):
        """(prepared B97 grid, point owners, numbers); a supplied live prepared grid is reused."""
        _t, z, (b97, _k) = self.boundary.topology(row)
        if prepared is None:
            from scripts.qm9_cs_ml_j import _GridPreparation
            params = {"grid.controller." + n: p.detach() for n, p in self.boundary.master.named_parameters()
                      if not n.startswith("backbone.")}
            prepared = functional_call(_GridPreparation(b97.grid), params, (positions, shared[0]), strict=False)
        owners = torch.repeat_interleave(torch.arange(len(z), device=positions.device),
                                         prepared.atomic_grid_sizes.to(positions.device))
        return prepared, owners, z

    def charges(self, prepared, delta):
        if hasattr(prepared, "point_features"):          # TiledB97Grid (linear runtime): tiled point densities
            return prepared.weights.float() * prepared.point_features(delta.double()).float()
        ao = prepared.ao[0].float()
        return prepared.grid_weights[0].float() * ((ao @ delta.float()) * ao).sum(-1)

    @staticmethod
    def _coordinates(prepared):
        return prepared.coordinates if hasattr(prepared, "point_features") else prepared.coordinates[0]

    def energy(self, row, positions, density, reference, shared, geometry=None):
        prepared, owners, z = geometry if geometry is not None else self.geometry(row, positions, shared)
        q = self.charges(prepared, density - reference)
        return self.readout.energy(self._coordinates(prepared).float(), q, owners, positions.float(), z).double()

    def point_energy_function(self, prepared, owners, positions, numbers):
        """f(rows) for the cached runtime: rows = total density on the points (reference subtracted
        by the caller's reference rows)."""
        coords, weights = prepared.coordinates[0].detach().float(), prepared.grid_weights[0].detach().float()
        positions = positions.detach().float()

        def energy(delta_rows):
            return self.readout.energy(coords, weights * delta_rows, owners, positions, numbers)
        return energy

    @torch.no_grad()
    def calibrate(self, records, names, device, *, normalize=False):
        """Natural units by default (moments in electrons, couplings in Ha/e^2): RMS normalization
        amplifies near-empty core channels and makes Adam steps blow up the operator."""
        if not normalize:
            self.scales = (torch.ones_like(self.readout.scales),)
            return
        self._calibrate_rms(records, names, device)

    @torch.no_grad()
    def _calibrate_rms(self, records, names, device):
        """Per-element/l/n RMS of the raw moments at teacher densities (training frames only)."""
        s = len(SPECIES)
        total = torch.zeros(s, 3, self.readout.centers.numel(), dtype=torch.float64, device=device)
        count = torch.zeros(s, dtype=torch.float64, device=device)
        self.readout.scales.fill_(1.0)
        for name in names:
            rec = records.load(name)
            t = rec["teacher"]
            r = torch.as_tensor(t["positions_ang"] / 0.529177210903, device=device, dtype=torch.float64)
            p = torch.as_tensor(t["p_alpha"] + t["p_beta"], device=device, dtype=torch.float64)
            p0 = torch.as_tensor(rec["p0"], device=device, dtype=torch.float64)
            shared = self.boundary.features(rec["row"], r)
            prepared, owners, z = self.geometry(rec["row"], r, shared)
            q = self.charges(prepared, p - p0)
            zi = self.readout.species_index[z]
            for l, m in enumerate(self.readout.moments(prepared.coordinates[0].float(), q, owners, r.float(), zi)):
                total[:, l].index_add_(0, zi, m.double().square().sum(-1))
            count.index_add_(0, zi, torch.ones_like(zi, dtype=torch.float64))
        rms = (total / count.clamp_min(1)[:, None, None]).sqrt().clamp_min(1e-6)
        self.scales = (rms.float(),)
