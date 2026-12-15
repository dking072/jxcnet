"""Smooth exchange-symmetric scalar edge features.

Legacy absolute differences make the energy only piecewise differentiable.
The opt-in compact C2 extension changes the scalar itself, so its operator,
force and training derivatives remain derivatives of one function.
"""
from __future__ import annotations
import math
import torch


def compact_c2_absolute(value: torch.Tensor, width: float) -> torch.Tensor:
    """Match |x| exactly for |x|>=width, with continuous first two derivatives.

    Inside the interval use width*(3/8 + 3*t^2/4 - t^4/8).
    Its slope is bounded by one and its curvature is nonnegative. Width=0
    explicitly preserves the historical checkpoint function.
    """
    if not math.isfinite(width) or width < 0:
        raise ValueError('absolute-value smoothing width must be finite and nonnegative')
    absolute = torch.abs(value)
    if width == 0:
        return absolute
    square = (value / width).clamp(-1., 1.).square()
    inside = width * (0.375 + square * (0.75 - 0.125 * square))
    return torch.where(absolute < width, inside, absolute)


def symmetric_pair_features(directed: torch.Tensor, width: float = 0.) -> torch.Tensor:
    if directed.ndim != 4 or directed.shape[1] != directed.shape[2]:
        raise ValueError('directed edges must have shape [batch,atom,atom,channel]')
    reverse = directed.transpose(1, 2)
    return torch.cat((.5*(directed+reverse),
        compact_c2_absolute(directed-reverse, width)),dim=-1)


class SparseSymmetricEdgeFeatures:
    """Sparse drop-in for symmetric_pair_features(dense [batch, atom, atom, channel]).

    The dense native-edge layout is zero for every ordered atom pair without an Equiformer edge (O(N^2)
    memory, almost all zeros for large molecules).  This keeps the per-ordered-pair mean edge scalars
    (O(edges)) and evaluates cat(0.5 (E_ij + E_ji), |E_ij - E_ji|_C2) only for queried pairs, through the
    same ``[:, first, second]`` indexing the pair readout uses.  Values are identical to the dense layout.
    """

    def __init__(self, keys, values, batch, atoms, width=0.):
        self.keys, self.values = keys, values            # sorted unique frame*N*N + source*N + target, [U, C]
        self.batch, self.atoms, self.width = int(batch), int(atoms), float(width)
        self.shape = (self.batch, self.atoms, self.atoms, 2 * values.shape[-1])
        self.dtype, self.device = values.dtype, values.device

    def _directed(self, frame_keys):
        index = torch.searchsorted(self.keys, frame_keys).clamp_max(max(len(self.keys) - 1, 0))
        present = self.keys[index] == frame_keys if len(self.keys) else torch.zeros_like(frame_keys, dtype=torch.bool)
        gathered = self.values.index_select(0, index.reshape(-1)).reshape(*frame_keys.shape, -1)
        return gathered * present[..., None].to(gathered)

    def __getitem__(self, item):
        if not (isinstance(item, tuple) and len(item) == 3 and item[0] == slice(None)):
            raise TypeError("sparse edge features support [:, first, second] indexing only")
        _, first, second = item
        frames = torch.arange(self.batch, device=first.device)[:, None] * (self.atoms * self.atoms)
        forward = self._directed(frames + first[None] * self.atoms + second[None])
        reverse = self._directed(frames + second[None] * self.atoms + first[None])
        return torch.cat((.5 * (forward + reverse), compact_c2_absolute(forward - reverse, self.width)), dim=-1)

    def to(self, *args, **kwargs):
        return SparseSymmetricEdgeFeatures(self.keys, self.values.to(*args, **kwargs), self.batch, self.atoms,
                                           self.width)

    def detach(self):
        return SparseSymmetricEdgeFeatures(self.keys, self.values.detach(), self.batch, self.atoms, self.width)
