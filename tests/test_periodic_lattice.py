"""model.periodic.periodic_lattice: reduction, minimum / nearest images, the distance to a cell
parallelepiped and image extensions on general (triclinic, hexagonal, sheared) lattices, against brute force."""
import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from model.periodic.periodic_lattice import (distance_to_cell, image_box, inscribed_radius,  # noqa: E402
                                                        is_orthorhombic, minimum_image, nearest_image,
                                                        perpendicular_widths, periodic_images, reduce_lattice,
                                                        wrap_offset)

CUBE = np.eye(3) * 23.47
TRICLINIC = np.array([[9.8, 0.0, 0.0], [2.6, 10.2, 0.0], [-1.7, 2.1, 10.8]])
HEXAGONAL = np.array([[7.6, 0.0, 0.0], [-3.8, 7.6 * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 7.2]])
SHEAR = np.array([[1, 0, 0], [1, 1, 0], [-1, 1, 1]])


def _brute_nearest(d, cell, span=4):
    n = np.array(list(itertools.product(range(-span, span + 1), repeat=3)))
    cand = d[:, None, :] - n @ cell
    return cand[np.arange(len(d)), np.linalg.norm(cand, axis=-1).argmin(1)]


def test_reduce_lattice_identity_and_canonical():
    for cell in (CUBE, np.diag([13.3, 15.4, 14.5])):
        reduced, u = reduce_lattice(cell)
        assert np.array_equal(reduced, cell) and np.array_equal(u, np.eye(3, dtype=np.int64))
    bases = [SHEAR, np.array([[-1, -1, 0], [-1, 0, 0], [-1, 0, -1]]), np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]),
             np.array([[1, 2, 0], [0, 1, 0], [1, 1, 1]])]
    for basis in bases:
        reduced, u = reduce_lattice(basis @ CUBE)
        assert np.array_equal(reduced, CUBE)
        assert round(np.linalg.det(u)) == 1 and np.array_equal(u @ basis, np.eye(3, dtype=np.int64))
    for cell in (TRICLINIC, HEXAGONAL):
        canonical, _ = reduce_lattice(cell)
        again, u = reduce_lattice(canonical)                     # idempotent, bit for bit
        assert np.array_equal(again, canonical) and np.array_equal(u, np.eye(3, dtype=np.int64))
        assert np.linalg.det(canonical) > 0
        assert perpendicular_widths(canonical).min() >= perpendicular_widths(cell).min() * (1 - 1e-12)
        for basis in bases:                                      # the same basis from every description
            reduced, u = reduce_lattice(basis @ cell)
            assert round(np.linalg.det(u)) == 1
            np.testing.assert_allclose(reduced, canonical, atol=1e-12)


def test_widths_and_orthorhombic():
    assert np.allclose(perpendicular_widths(np.diag([3.0, 4.0, 5.0])), [3.0, 4.0, 5.0])
    assert np.allclose(perpendicular_widths(HEXAGONAL)[:2], 7.6 * np.sqrt(3) / 2)
    assert is_orthorhombic(CUBE) and not is_orthorhombic(TRICLINIC)
    assert inscribed_radius(SHEAR @ CUBE) == pytest.approx(23.47 / 2)


@pytest.mark.parametrize("cell", [TRICLINIC, HEXAGONAL, SHEAR @ TRICLINIC, CUBE])
def test_nearest_and_minimum_image(cell):
    rng = np.random.default_rng(0)
    d = (rng.random((400, 3)) * 6 - 3) @ cell
    exact = _brute_nearest(d, cell)
    got = nearest_image(torch.as_tensor(d), cell).numpy()
    np.testing.assert_allclose(np.linalg.norm(got, axis=1), np.linalg.norm(exact, axis=1), atol=1e-10)
    # rounding image in the reduced basis: the nearest image of every vector shorter than the inscribed radius
    box = image_box(cell)
    rm = minimum_image(torch.as_tensor(d), box).numpy()
    short = np.linalg.norm(exact, axis=1) < inscribed_radius(cell)
    assert short.sum() > 20
    np.testing.assert_allclose(rm[short], exact[short], atol=1e-10)


@pytest.mark.parametrize("cell", [TRICLINIC, HEXAGONAL, SHEAR @ CUBE])
def test_distance_to_cell(cell):
    rng = np.random.default_rng(1)
    x = (rng.random((300, 3)) * 2.2 - 0.6) @ cell
    dist = distance_to_cell(torch.as_tensor(x), cell).numpy()
    # brute force: the parallelepiped sampled on a 41^3 fractional grid (resolution ~ cell / 40)
    g = np.linspace(0.0, 1.0, 41)
    pts = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) @ cell
    brute = np.array([np.linalg.norm(pts - xi, axis=1).min() for xi in x])
    step = np.linalg.norm(cell, axis=1).sum() / 40
    assert np.all(dist <= brute + 1e-9) and np.all(brute - dist <= step)
    inside = np.all((x @ np.linalg.inv(cell) >= 0) & (x @ np.linalg.inv(cell) <= 1), axis=1)
    assert inside.sum() > 20 and np.all(dist[inside] < 1e-12)


@pytest.mark.parametrize("cell", [TRICLINIC, SHEAR @ CUBE])
def test_periodic_images_complete(cell):
    rng = np.random.default_rng(2)
    x = torch.as_tensor(rng.random((7, 3)) @ cell)
    skin = 13.0
    parent, image = periodic_images(x, cell, skin)
    got = {(int(p), *map(int, n)) for p, n in zip(parent, image)}
    n = torch.as_tensor(list(itertools.product(range(-8, 9), repeat=3)), dtype=torch.float64)
    moved = x[None] + (n @ torch.as_tensor(cell))[:, None]
    keep = distance_to_cell(moved, cell) < skin
    want = {(int(a), *map(int, n[k])) for k, a in zip(*torch.nonzero(keep, as_tuple=True))}
    assert got == want


def test_wrap_offset():
    rng = np.random.default_rng(3)
    x = torch.as_tensor((rng.random((50, 3)) * 5 - 2) @ TRICLINIC)
    s = (x - wrap_offset(x, TRICLINIC)) @ torch.linalg.inv(torch.as_tensor(TRICLINIC))
    assert bool(((s >= 0) & (s < 1)).all())
