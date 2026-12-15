"""General (triclinic, monoclinic, hexagonal) periodic cells for the Gamma-point water runtime (M2).

Lattice vectors are the rows of ``cell`` (PySCF convention): x = s @ cell for fractional coordinates s.  The runtime
needs four things of a cell, none of which may assume orthogonal axes:

* the perpendicular widths h_i = V / |a_j x a_k| (distances between opposite faces): a sphere of radius r spans
  +-r / h_i in fractional coordinate i, so every image or translation search is bounded per axis by r / h_i;
* a reduced basis (``reduce_lattice``): greedy pairwise (Lagrange) and three-term size reduction, then the canonical
  shortest basis of the lattice (a function of the lattice alone, so every description of a crystal gets the same
  basis and mesh; diag(L) for an orthorhombic lattice; a basis that already is canonical comes back bit for bit);
* minimum images: the rounding image d - round(d A^-1) A in the reduced basis (``minimum_image`` with
  ``image_box``) is the nearest image of every vector shorter than the inscribed radius min_i h_i / 2 of the reduced
  cell (such a vector has |s_i| < 1/2 in every fractional coordinate), which is all a kernel with a cutoff below that
  radius needs: beyond it the kernel vanishes for every image.  ``nearest_image`` is the exact nearest image of any
  vector (rounding plus a bounded candidate search);
* image extensions (``periodic_images``): every image atom within a skin of the cell parallelepiped, by the exact
  Euclidean distance to the parallelepiped (``distance_to_cell``).

Orthorhombic cells (exactly zero off-diagonal entries) keep the box formulas d - L round(d / L) and the clamped box
distance, i.e. the runtime's orthorhombic numbers are unchanged.
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np
import torch

__all__ = ["is_orthorhombic", "perpendicular_widths", "reduce_lattice", "inscribed_radius", "image_box",
           "minimum_image", "nearest_image", "wrap_offset", "distance_to_cell", "periodic_images",
           "translation_range", "check_minimum_image"]


def _numpy(cell):
    if torch.is_tensor(cell):
        cell = cell.detach().cpu().numpy()
    return np.asarray(cell, dtype=np.float64)


def is_orthorhombic(cell) -> bool:
    """Lattice vectors along the Cartesian axes (off-diagonal entries exactly zero)."""
    c = _numpy(cell)
    return not bool(np.any(c - np.diag(np.diag(c))))


def perpendicular_widths(cell) -> np.ndarray:
    """h_i = V / |a_j x a_k|: the distance between the two faces of the cell spanned by a_j, a_k."""
    c = _numpy(cell)
    cross = np.linalg.norm(np.cross(c[[1, 2, 0]], c[[2, 0, 1]]), axis=1)
    return abs(float(np.linalg.det(c))) / cross


def reduce_lattice(cell, max_sweeps: int = 200, canonical: bool = True):
    """(reduced [3, 3], transform [3, 3] int64) with reduced = transform @ cell (unimodular, determinant +1).

    Sweeps over the vectors: a_i -= round(a_i.a_j / a_j.a_j) a_j for j != i, then the shortest a_i + s a_j + t a_k
    (s, t in {-1, 0, 1}); a step is taken only when it shortens a_i by more than 1e-12 relative, so a basis that no
    such step shortens is returned unchanged (exactly: the reduced rows are recomputed as integer combinations of the
    input rows).  ``canonical`` (default): the reduced basis is then replaced by the canonical shortest basis of the
    lattice (``_canonical``), the same for every description of the lattice: diag(L) with L > 0 for an orthorhombic
    lattice, unchanged for a basis that already is canonical."""
    c = _numpy(cell)
    reduced, u = _reduce_cached(tuple(c.ravel().tolist()), int(max_sweeps), bool(canonical))
    return reduced.copy(), u.copy()


@functools.lru_cache(maxsize=64)
def _reduce_cached(flat, max_sweeps, canonical):
    return _reduce(np.asarray(flat, dtype=np.float64).reshape(3, 3), max_sweeps, canonical)


def _reduce(cell, max_sweeps, canonical):
    c = _numpy(cell)
    u = np.eye(3, dtype=np.int64)
    for _ in range(max_sweeps):
        changed = False
        for i in range(3):
            others = [j for j in range(3) if j != i]
            for j in others:
                a, b = u[i] @ c, u[j] @ c
                k = int(np.rint(float(a @ b) / float(b @ b)))
                if k:
                    new = u[i] - k * u[j]
                    v = new @ c
                    if v @ v < (a @ a) * (1.0 - 1e-12):
                        u[i], changed = new, True
            a = u[i] @ c
            best, best_row = (a @ a) * (1.0 - 1e-12), None
            for s, t in itertools.product((-1, 0, 1), repeat=2):
                if s == 0 and t == 0:
                    continue
                new = u[i] + s * u[others[0]] + t * u[others[1]]
                v = new @ c
                if v @ v < best:
                    best, best_row = v @ v, new
            if best_row is not None:
                u[i], changed = best_row, True
        if not changed:
            break
    if canonical:
        u = u[np.argsort(np.linalg.norm(u @ c, axis=1), kind="stable")]
        u = _canonical(c, u if np.linalg.det(u @ c) > 0 else -u)
    return u @ c, u


def _canonical(c, u, tol=1e-9):
    """Among the shortest bases of the lattice (every right-handed unimodular triple of lattice vectors no longer than
    the longest vector of the reduced basis u, with the smallest sorted lengths within ``tol``), the one whose i-th
    vector is best aligned with Cartesian axis i (cosines compared to 1e-9, then the components, larger first): a
    function of the lattice alone, so every description of a lattice gets the same mesh basis; an orthorhombic lattice
    gets diag(L) with L > 0, and a basis that already is this choice comes back unchanged (the transform is then the
    identity: rows are integer combinations of the input rows)."""
    r = u @ c
    limit = float(np.linalg.norm(r, axis=1).max()) * (1.0 + tol)
    n = np.array([m for m in itertools.product(range(-3, 4), repeat=3) if any(m)], dtype=np.int64) @ u
    v = n @ c
    length = np.linalg.norm(v, axis=1)
    keep = length <= limit
    n, v, length = n[keep], v[keep], length[keep]
    volume = abs(float(np.linalg.det(c)))
    best, best_key = None, None
    for i, j, k in itertools.permutations(range(len(v)), 3):
        det = float(np.linalg.det(v[[i, j, k]]))
        if det <= 0 or abs(det - volume) > tol * volume * 1e3:
            continue
        lengths = tuple(np.round(np.sort(length[[i, j, k]]) / limit, 9))
        cosines = tuple(-np.round(v[idx, axis] / length[idx], 9) for axis, idx in enumerate((i, j, k)))
        key = (lengths, cosines, tuple(-np.round(v[[i, j, k]].ravel() / limit, 9)))
        if best_key is None or key < best_key:
            best, best_key = n[[i, j, k]], key
    return best if best is not None else u


def inscribed_radius(cell) -> float:
    """Half the smallest perpendicular width of the reduced cell: the largest radius below which the rounding minimum
    image (``minimum_image``) is the nearest image, and the largest truncated-Coulomb radius a Gamma-point supercell
    can carry without a point seeing two images of another."""
    return 0.5 * float(perpendicular_widths(reduce_lattice(cell)[0]).min())


def image_box(cell, dtype=torch.float64, device=None) -> torch.Tensor:
    """The metric of ``minimum_image``: box lengths [3] for an orthorhombic cell, otherwise [2, 3, 3] (the rows of the
    reduced lattice and its inverse)."""
    c = _numpy(cell)
    if is_orthorhombic(c):
        return torch.as_tensor(np.diag(c).copy(), dtype=dtype, device=device)
    r, _ = reduce_lattice(c)
    return torch.as_tensor(np.stack([r, np.linalg.inv(r)]), dtype=dtype, device=device)


def minimum_image(d, box):
    """The rounding minimum image of d [..., 3]: d - L round(d / L) (``box`` [3]) or d - round(d R^-1) R in the reduced
    basis R (``box`` [2, 3, 3]); the nearest image of every vector shorter than ``inscribed_radius``."""
    if box.dim() == 1:
        return d - box * torch.round(d / box)
    return d - torch.round(d @ box[1]) @ box[0]


def nearest_image(d, cell):
    """The exact nearest lattice image d - n A of every vector d [..., 3] (differentiable in d; ties: the first
    candidate in a fixed order).  Orthorhombic: the rounding image.  Otherwise the rounding image r in the reduced
    basis (|r| <= D, half the longest cell diagonal) and every candidate r - m R that can be shorter: |r - m R| <= |r|
    needs |g_i - m_i| <= D / h_i with |g_i| <= 1/2, i.e. |m_i| <= 1/2 + D / h_i."""
    c = _numpy(cell)
    if is_orthorhombic(c):
        box = torch.as_tensor(np.diag(c).copy(), dtype=d.dtype, device=d.device)
        return d - box * torch.round(d / box)
    r, _ = reduce_lattice(c)
    h = perpendicular_widths(r)
    diagonals = [r[0] + r[1] + r[2], r[0] + r[1] - r[2], r[0] - r[1] + r[2], -r[0] + r[1] + r[2]]
    half_diagonal = 0.5 * max(float(np.linalg.norm(v)) for v in diagonals)
    span = [int(math.floor(0.5 + half_diagonal / hi)) for hi in h]
    rt = torch.as_tensor(r, dtype=d.dtype, device=d.device)
    inv = torch.as_tensor(np.linalg.inv(r), dtype=d.dtype, device=d.device)
    base = d - torch.round(d.detach() @ inv) @ rt
    best, best2 = base, base.detach().square().sum(-1)
    for m in itertools.product(*(range(-s, s + 1) for s in span)):
        if not any(m):
            continue
        cand = base - torch.as_tensor(m, dtype=d.dtype, device=d.device) @ rt
        c2 = cand.detach().square().sum(-1)
        shorter = c2 < best2
        best = torch.where(shorter[..., None], cand, best)
        best2 = torch.where(shorter, c2, best2)
    return best


def wrap_offset(positions, cell):
    """Detached lattice translation that moves ``positions`` [..., 3] into the cell (fractional coordinates in [0, 1)):
    floor(x / L) L (orthorhombic) or floor(x A^-1) A."""
    x = positions.detach()
    c = torch.as_tensor(cell, dtype=x.dtype, device=x.device).detach()
    if is_orthorhombic(c):
        lengths = c.diagonal()
        return torch.floor(x / lengths) * lengths
    return torch.floor(x @ torch.linalg.inv(c)) @ c


def distance_to_cell(x, cell):
    """Euclidean distance of points x [..., 3] to the parallelepiped {s @ cell : s in [0, 1]^3} (zero inside): the
    clamped box distance (orthorhombic), otherwise the minimum over its 27 faces (interior, 6 faces, 12 edges, 8
    corners) of the distance to the face's affine hull where the foot point lies on the face."""
    c = torch.as_tensor(cell, dtype=x.dtype, device=x.device).detach()
    if is_orthorhombic(c):
        lengths = c.diagonal()
        low, high = torch.minimum(lengths, torch.zeros_like(lengths)), torch.maximum(lengths, torch.zeros_like(lengths))
        return torch.linalg.vector_norm(torch.clamp(torch.maximum(low - x, x - high), min=0.0), dim=-1)
    best = torch.full(x.shape[:-1], float("inf"), dtype=x.dtype, device=x.device)
    for pattern in itertools.product((None, 0, 1), repeat=3):
        free = [i for i, p in enumerate(pattern) if p is None]
        base = x
        for i, p in enumerate(pattern):
            if p == 1:
                base = base - c[i]
        if free:
            af = c[free]
            s = base @ af.mT @ torch.linalg.inv(af @ af.mT)
            on_face = ((s >= 0.0) & (s <= 1.0)).all(-1)
            dist = torch.linalg.vector_norm(base - s @ af, dim=-1)
            best = torch.where(on_face, torch.minimum(best, dist), best)
        else:
            best = torch.minimum(best, torch.linalg.vector_norm(base, dim=-1))
    return best


def translation_range(cell, reach, span=(1.0, 1.0, 1.0)):
    """Per-axis bound n_i of the integer translations n with |d + n A| < reach for a vector d whose fractional
    coordinates span ``span`` (|d_i| <= span_i in fractional units): n_i = ceil(reach / h_i + span_i)."""
    h = perpendicular_widths(cell)
    return [int(math.ceil(float(reach) / hi + float(si))) for hi, si in zip(h, span)]


def periodic_images(wrapped, cell, skin):
    """(parent [M] long, integer image [M, 3] long) of the cell atoms (first, zero image) and of every image atom within
    ``skin`` (bohr, exclusive) of the cell parallelepiped; ``wrapped`` [N, 3]: positions inside the cell.  Images are
    ordered translation-major (lexicographic integer image), atoms ascending within each."""
    x = wrapped.detach()
    c = torch.as_tensor(cell, dtype=x.dtype, device=x.device).detach()
    n = len(x)
    reach = [int(math.ceil(float(skin) / hi)) for hi in perpendicular_widths(c)]
    grid = [m for m in itertools.product(*(range(-r, r + 1) for r in reach)) if any(m)]
    parents = [torch.arange(n, device=x.device)]
    images = [torch.zeros(n, 3, dtype=torch.long, device=x.device)]
    if grid:
        image = torch.as_tensor(grid, dtype=torch.long, device=x.device)               # [K, 3]
        moved = x[None] + (image.to(x.dtype) @ c)[:, None]                               # [K, N, 3]
        keep = distance_to_cell(moved, c) < skin
        k, atom = torch.nonzero(keep, as_tuple=True)
        parents.append(atom)
        images.append(image[k])
    return torch.cat(parents), torch.cat(images)


def check_minimum_image(cell, cutoff, what="kernel cutoff"):
    """Raise unless ``cutoff`` (bohr) is at most the inscribed radius of the reduced cell (rounding minimum image exact
    for every pair within the cutoff)."""
    radius = inscribed_radius(cell)
    if float(cutoff) > radius * (1.0 + 1e-12):
        raise ValueError(f"{what} {float(cutoff):.4f} bohr exceeds the cell's inscribed radius {radius:.4f} bohr "
                         "(half the smallest perpendicular width of the reduced cell): a point would see two images")
    return radius
