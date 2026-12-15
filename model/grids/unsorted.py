"""PySCF integration grid that keeps its atom-grouped point order."""

from __future__ import annotations

from typing import Any

from pyscf import gto
from pyscf.dft import gen_grid

__all__ = ["UnsortedGrids"]


class UnsortedGrids(gen_grid.Grids):
    """``gen_grid.Grids`` whose ``build`` never sorts the points.

    The learned quadratures index points by atom and radial shell, so the grid must keep PySCF's atom-grouped order;
    a ``sort_grids`` request is ignored."""

    def build(self, mol: gto.Mole | None = None, with_non0tab: bool = False, **kwargs: Any) -> "UnsortedGrids":
        kwargs.pop("sort_grids", None)
        return super().build(mol, with_non0tab, sort_grids=False, **kwargs)
