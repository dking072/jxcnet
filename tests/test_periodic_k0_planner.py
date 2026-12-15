"""scripts/periodic_k0_planner.py: a plan's index tensors packed into one buffer and unpacked as views (nested
dataclasses with extra attributes, lists, tuples, dicts), and the helper's CPU set from the cgroup."""
from dataclasses import dataclass

import torch

from scripts.periodic_k0_planner import allowed_cpus, pack, unpack


@dataclass
class _Leaf:
    name: str
    index: torch.Tensor
    pieces: list


@dataclass
class _Root:
    leaves: list
    pairs: tuple
    groups: dict


def test_pack_unpack_round_trip():
    leaves = []
    for k in range(3):
        leaf = _Leaf(f"b{k}", torch.arange(5 + k), [(("H", "O"), 0, 4, torch.tensor([k, 1]), torch.tensor([[2], [3]]))])
        leaf.extra = [(("O", "O"), torch.tensor([7, 8, 9]))]
        leaf.flag = k % 2 == 0
        leaves.append(leaf)
    root = _Root(leaves, (torch.tensor([1, 2]), torch.tensor([3])), {"a": (1, 2.0, "s"), "b": torch.tensor([4, 5])})
    expect = [leaf.index.clone() for leaf in leaves]
    structure, buffer = pack(root)
    out = unpack(structure, torch.from_numpy(buffer))
    for leaf, ref in zip(out.leaves, expect):
        assert torch.equal(leaf.index, ref) and leaf.flag in (True, False)
        assert torch.equal(leaf.pieces[0][4], torch.tensor([[2], [3]])) and leaf.pieces[0][0] == ("H", "O")
        assert torch.equal(leaf.extra[0][1], torch.tensor([7, 8, 9]))
    assert torch.equal(out.pairs[1], torch.tensor([3])) and out.groups["a"] == (1, 2.0, "s")
    assert torch.equal(out.groups["b"], torch.tensor([4, 5]))


def test_allowed_cpus_is_a_nonempty_cpu_set():
    cpus = allowed_cpus()
    assert cpus and all(0 <= c for c in cpus)
