"""Distance-domain Becke partitions keep a point's owner even when the owner lies beyond the cutoff and at least
``width`` other atoms are nearer: the point then gets the owner's (near-zero) Becke weight, as in the all-atom
partition, not the nearest atom's (near one)."""
import torch

from model.grids.becke import (
    becke_partition_weights,
    becke_partition_weights_radius,
    becke_radius_candidate_buckets,
)


def _chain(n=8, spacing=1.4):
    atoms = torch.zeros(n, 3, dtype=torch.float64)
    atoms[:, 0] = spacing * torch.arange(n, dtype=torch.float64)
    return atoms


def test_radius_partition_matches_all_atom_partition_for_far_owner():
    atoms = _chain()
    cutoff = 3.0                                          # bohr: atom 0 is beyond it from points near atom 7
    points = torch.tensor([[atoms[7, 0] + 0.3, 0.2, 0.1],     # owner 0, ~10 bohr away: the missing-owner case
                           [atoms[7, 0] + 0.3, 0.2, 0.1],     # owner 7 (the nearest atom)
                           [0.4, 0.1, 0.0]], dtype=torch.float64)  # owner 0 inside the cutoff
    owners = torch.tensor([0, 7, 0])
    a = torch.zeros(len(atoms), len(atoms), dtype=torch.float64)
    reference = becke_partition_weights(points, atoms, owners, a)
    radius = becke_partition_weights_radius(points, atoms, owners, a, cutoff_bohr=cutoff,
                                            checkpoint_derivatives=False)
    assert reference[0] < 1e-6 and reference[1] > 0.5
    # within the cutoff truncation (atoms beyond 3 bohr are dropped: ~4e-7 here); the bug gave ~1 for point 0
    torch.testing.assert_close(radius, reference, atol=1e-5, rtol=0)


def test_candidate_buckets_put_a_far_owner_in_column_zero():
    atoms = _chain()
    points = torch.tensor([[atoms[7, 0] + 0.3, 0.2, 0.1]], dtype=torch.float64)
    owners = torch.tensor([0])
    for _, candidates, valid, _ in becke_radius_candidate_buckets(points, atoms, owners, cutoff_bohr=3.0):
        assert int(candidates[0, 0]) == 0 and bool(valid[0, 0])
        assert int(candidates[0, -1]) == 7                # the displaced nearest atom takes the last column
        assert len(set(candidates[0].tolist())) == candidates.shape[1]
