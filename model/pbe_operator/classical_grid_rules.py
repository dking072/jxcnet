"""Serializable classical atom-grid rules (radial/angular schedules, pruning, inner-shell drops)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
import sys
from typing import Any, Iterable

import numpy as np

__all__ = [
    "CanonicalGridRule",
    "ElementGridRule",
    "ShellAngularSchedule",
    "build_classical_grid",
    "classical_rule_ladder",
    "complementary_orientation_rotations",
    "grid_point_counts",
]


_ALLOWED_ANGULAR = np.asarray(
    [6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350],
    dtype=np.int64,
)


@dataclass(frozen=True)
class ElementGridRule:
    radial_shells: int
    angular_points: int

    def __post_init__(self) -> None:
        if self.radial_shells < 1:
            raise ValueError("radial_shells must be positive")
        if self.angular_points not in set(_ALLOWED_ANGULAR.tolist()):
            raise ValueError(
                f"{self.angular_points} is not a supported Lebedev count"
            )


@dataclass(frozen=True)
class CanonicalGridRule:
    """Fixed element/shell rule; safe for analytic canonical-frame forces."""

    name: str
    hydrogen: ElementGridRule
    carbon: ElementGridRule
    oxygen: ElementGridRule
    pruning: str = "none"
    shell_angular_fractions: tuple[float, ...] | None = None
    shell_angular_counts: tuple[int, ...] | None = None
    hydrogen_shell_angular_counts: tuple[int, ...] | None = None
    carbon_shell_angular_counts: tuple[int, ...] | None = None
    oxygen_shell_angular_counts: tuple[int, ...] | None = None
    alignment: int = 1
    # Optional species preserve every historical H/C/O positional constructor
    # and rule hash while allowing a shared controller on QM9 H/C/N/O/F.
    nitrogen: ElementGridRule | None = None
    fluorine: ElementGridRule | None = None
    nitrogen_shell_angular_counts: tuple[int, ...] | None = None
    fluorine_shell_angular_counts: tuple[int, ...] | None = None
    # (H, C, O) innermost radial shells removed from a (shells + drop)-node Treutler rule: the kept shells sit
    # exactly where the full rule puts them.  For pseudopotential (valence-only) densities, whose innermost
    # all-electron shells carry no density.
    inner_shell_drop_counts: tuple[int, ...] | None = None
    # Further elements (symbol, rule), e.g. the transition-metal model's Si/P/S/Cl and Sc-Zn; absent from the payload
    # (and the rule hash) when None, like nitrogen/fluorine.
    extra_elements: tuple[tuple[str, ElementGridRule], ...] | None = None

    def __post_init__(self) -> None:
        if self.inner_shell_drop_counts is not None and (
                len(self.inner_shell_drop_counts) != 3
                or any(int(d) < 0 for d in self.inner_shell_drop_counts)):
            raise ValueError("inner_shell_drop_counts needs three nonnegative (H, C, O) counts")
        if self.pruning not in {"none", "nwchem", "treutler", "sg1", "shell"}:
            raise ValueError(f"unsupported pruning rule {self.pruning!r}")
        if self.pruning == "shell":
            if (
                self.shell_angular_fractions is None
                or self.shell_angular_counts is None
            ):
                raise ValueError("shell pruning requires fractions and counts")
            if len(self.shell_angular_counts) != (
                len(self.shell_angular_fractions) + 1
            ):
                raise ValueError("shell counts must have one more entry")
            if tuple(sorted(self.shell_angular_fractions)) != (
                self.shell_angular_fractions
            ):
                raise ValueError("shell fractions must be sorted")
            if any(
                count not in set(_ALLOWED_ANGULAR.tolist())
                for count in self.shell_angular_counts
            ):
                raise ValueError("unsupported shell angular count")
            for counts in (
                self.hydrogen_shell_angular_counts,
                self.carbon_shell_angular_counts,
                self.oxygen_shell_angular_counts,
                self.nitrogen_shell_angular_counts,
                self.fluorine_shell_angular_counts,
            ):
                if counts is None:
                    continue
                if len(counts) != len(self.shell_angular_counts):
                    raise ValueError(
                        "element shell counts must match the global schedule"
                    )
                if any(
                    count not in set(_ALLOWED_ANGULAR.tolist())
                    for count in counts
                ):
                    raise ValueError(
                        "unsupported element-specific angular count"
                    )

    def atom_grid(self) -> dict[str, tuple[int, int]]:
        result = {
            "H": (
                self.hydrogen.radial_shells,
                self.hydrogen.angular_points,
            ),
            "C": (
                self.carbon.radial_shells,
                self.carbon.angular_points,
            ),
            "O": (
                self.oxygen.radial_shells,
                self.oxygen.angular_points,
            ),
        }
        if self.nitrogen is not None:
            result["N"] = (self.nitrogen.radial_shells, self.nitrogen.angular_points)
        if self.fluorine is not None:
            result["F"] = (self.fluorine.radial_shells, self.fluorine.angular_points)
        for symbol, rule in self.extra_elements or ():
            if symbol in result:
                raise ValueError(f"element {symbol} is given twice")
            result[symbol] = (rule.radial_shells, rule.angular_points)
        return result

    def payload(self) -> dict[str, Any]:
        # Omit only newly introduced element schedules when absent so hashes
        # of every established rule remain identical to older checkpoints.
        result = asdict(self)
        for key in (
            "hydrogen_shell_angular_counts",
            "carbon_shell_angular_counts",
            "oxygen_shell_angular_counts",
            "nitrogen", "fluorine",
            "nitrogen_shell_angular_counts", "fluorine_shell_angular_counts",
            "inner_shell_drop_counts", "extra_elements",
        ):
            if result[key] is None:
                result.pop(key)
        return result

    def rule_hash(self) -> str:
        serialized = json.dumps(
            self.payload(), sort_keys=True, separators=(",", ":")
        ).encode()
        return hashlib.sha256(serialized).hexdigest()[:16]


class ShellAngularSchedule:
    """Fixed radial-fraction angular allocation accepted by PySCF."""

    def __init__(
        self,
        fractions: Iterable[float],
        counts: Iterable[int],
    ) -> None:
        self.fractions = np.asarray(tuple(fractions), dtype=np.float64)
        self.counts = np.asarray(tuple(counts), dtype=np.int64)

    def __call__(
        self, nuclear_charge: int, radii: np.ndarray, maximum: int
    ) -> np.ndarray:
        del nuclear_charge
        if len(radii) == 0:
            return np.empty(0, dtype=np.int64)
        normalized = np.arange(len(radii), dtype=np.float64) / max(
            len(radii) - 1, 1
        )
        bins = np.searchsorted(self.fractions, normalized, side="right")
        values = self.counts[bins]
        # A rule may be reused with a lower element-specific maximum.
        allowed = _ALLOWED_ANGULAR[_ALLOWED_ANGULAR <= int(maximum)]
        if not len(allowed):
            return np.repeat(int(maximum), len(radii))
        return np.asarray(
            [allowed[np.argmin(np.abs(allowed - min(v, maximum)))] for v in values],
            dtype=np.int64,
        )


class ElementShellAngularSchedule(ShellAngularSchedule):
    """Radial schedule with optional element-specific angular counts."""

    def __init__(
        self,
        fractions: Iterable[float],
        counts: Iterable[int],
        element_counts: dict[int, Iterable[int]],
    ) -> None:
        super().__init__(fractions, counts)
        self.element_counts = {
            int(charge): np.asarray(tuple(values), dtype=np.int64)
            for charge, values in element_counts.items()
        }

    def __call__(
        self, nuclear_charge: int, radii: np.ndarray, maximum: int
    ) -> np.ndarray:
        original = self.counts
        try:
            self.counts = self.element_counts.get(
                int(nuclear_charge), original
            )
            return super().__call__(nuclear_charge, radii, maximum)
        finally:
            self.counts = original


def _pruning(rule: CanonicalGridRule):
    from pyscf.dft import gen_grid

    if rule.pruning == "none":
        return None
    if rule.pruning == "nwchem":
        return gen_grid.nwchem_prune
    if rule.pruning == "treutler":
        return gen_grid.treutler_prune
    if rule.pruning == "sg1":
        return gen_grid.sg1_prune
    assert rule.shell_angular_fractions is not None
    assert rule.shell_angular_counts is not None
    element_counts = {
        charge: counts
        for charge, counts in (
            (1, rule.hydrogen_shell_angular_counts),
            (6, rule.carbon_shell_angular_counts),
            (8, rule.oxygen_shell_angular_counts),
            (7, rule.nitrogen_shell_angular_counts),
            (9, rule.fluorine_shell_angular_counts),
        )
        if counts is not None
    }
    if element_counts:
        return ElementShellAngularSchedule(
            rule.shell_angular_fractions,
            rule.shell_angular_counts,
            element_counts,
        )
    return ShellAngularSchedule(
        rule.shell_angular_fractions, rule.shell_angular_counts
    )


def inner_shell_dropped(radial_method, drops):
    """``radial_method`` with the ``drop`` innermost nodes of an (n + drop)-node rule removed; ``drops`` = (H, C, O)
    by nuclear charge (N takes C's count, F O's).  PySCF radial methods return ascending radii (innermost first)."""
    by_charge = {1: int(drops[0]), 6: int(drops[1]), 7: int(drops[1]), 8: int(drops[2]), 9: int(drops[2])}

    def method(n, charge, *args, **kwargs):
        drop = by_charge.get(int(charge), 0)
        radii, weights = radial_method(n + drop, charge, *args, **kwargs)
        if drop and not np.all(np.diff(radii) > 0):
            raise ValueError("inner-shell drop expects ascending radial nodes")
        return radii[drop:], weights[drop:]
    return method


def build_classical_grid(molecule: Any, rule: CanonicalGridRule, *, partition: bool = True):
    """The rule's PySCF grid for ``molecule``. ``partition=False`` only configures it (atom grids, radial method,
    pruning, alignment) without building the Becke-partitioned points, for callers that need gen_atomic_grids
    alone: the partition costs O(atoms^2) per point, 95 min for a 1536-atom periodic cell."""
    if os.environ.get("FOCK_INFERENCE_DISABLE_GPU4PYSCF") == "1":
        sys.modules.setdefault("gpu4pyscf", None)
    from model.grids.unsorted import UnsortedGrids

    grid = UnsortedGrids(molecule)
    grid.atom_grid = rule.atom_grid()
    grid.prune = _pruning(rule)
    if rule.inner_shell_drop_counts is not None and any(rule.inner_shell_drop_counts):
        grid.radi_method = inner_shell_dropped(grid.radi_method, rule.inner_shell_drop_counts)
    grid.alignment = int(rule.alignment)
    if partition:
        grid.build(molecule, sort_grids=False)
    return grid


def grid_point_counts(grid: Any, molecule: Any) -> dict[str, Any]:
    atomic = grid.gen_atomic_grids(
        molecule,
        atom_grid=grid.atom_grid,
        radi_method=grid.radi_method,
        level=grid.level,
        prune=grid.prune,
    )
    per_atom = [
        int(len(atomic[molecule.atom_symbol(atom)][0]))
        for atom in range(molecule.natm)
    ]
    per_element: dict[str, int] = {}
    for atom, count in enumerate(per_atom):
        symbol = molecule.atom_symbol(atom)
        per_element[symbol] = per_element.get(symbol, 0) + count
    return {
        "total": int(len(grid.coords)),
        "per_atom": per_atom,
        "per_element": per_element,
    }


def classical_rule_ladder() -> list[CanonicalGridRule]:
    """Prospective WP1 rules from cheap controls through heavy-atom ladders."""

    rules = [
        CanonicalGridRule(
            "c0-32x50",
            ElementGridRule(32, 50),
            ElementGridRule(32, 50),
            ElementGridRule(32, 50),
        ),
        CanonicalGridRule(
            "c1-32x50-nwchem",
            ElementGridRule(32, 50),
            ElementGridRule(32, 50),
            ElementGridRule(32, 50),
            pruning="nwchem",
        ),
        CanonicalGridRule(
            "c2-element-lean",
            ElementGridRule(20, 26),
            ElementGridRule(24, 50),
            ElementGridRule(28, 74),
        ),
        CanonicalGridRule(
            "c2-element-balanced",
            ElementGridRule(24, 38),
            ElementGridRule(28, 74),
            ElementGridRule(32, 86),
        ),
    ]
    for angular in (50, 74, 86, 110):
        rules.append(
            CanonicalGridRule(
                f"c3-heavy-{angular}",
                ElementGridRule(24, 38),
                ElementGridRule(28, angular),
                ElementGridRule(32, angular),
            )
        )
    rules.append(
        CanonicalGridRule(
            "c4-shell-heavy-110",
            ElementGridRule(24, 38),
            ElementGridRule(28, 110),
            ElementGridRule(32, 110),
            pruning="shell",
            shell_angular_fractions=(0.20, 0.45, 0.75),
            shell_angular_counts=(26, 74, 110, 50),
        )
    )
    # Matched next-Lebedev-order rule for transport aliasing audits.  Radial
    # shell counts and shell boundaries are identical to c4-shell-heavy-110;
    # only each angular rule is promoted to its next supported order.
    rules.append(
        CanonicalGridRule(
            "c4-shell-heavy-146-alias",
            ElementGridRule(24, 50),
            ElementGridRule(28, 146),
            ElementGridRule(32, 146),
            pruning="shell",
            shell_angular_fractions=(0.20, 0.45, 0.75),
            shell_angular_counts=(38, 86, 146, 74),
        )
    )
    # Second matched angular-order control.  The radial shell count,
    # boundaries, canonical frame, and Becke construction remain unchanged.
    # Only the Lebedev schedules are promoted beyond the 146 audit rule.
    rules.append(
        CanonicalGridRule(
            "c4-shell-heavy-194-alias",
            ElementGridRule(24, 74),
            ElementGridRule(28, 194),
            ElementGridRule(32, 194),
            pruning="shell",
            shell_angular_fractions=(0.20, 0.45, 0.75),
            shell_angular_counts=(50, 110, 194, 86),
        )
    )
    base_counts = (26, 74, 110, 50)
    promoted_counts = (38, 86, 146, 74)
    rules.extend(
        (
            CanonicalGridRule(
                "c4-shell-o-all-146",
                ElementGridRule(24, 38),
                ElementGridRule(28, 110),
                ElementGridRule(32, 146),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                oxygen_shell_angular_counts=promoted_counts,
            ),
            CanonicalGridRule(
                "c4-shell-c-all-146",
                ElementGridRule(24, 38),
                ElementGridRule(28, 146),
                ElementGridRule(32, 110),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                carbon_shell_angular_counts=promoted_counts,
            ),
            CanonicalGridRule(
                "c4-shell-h-all-next",
                ElementGridRule(24, 50),
                ElementGridRule(28, 110),
                ElementGridRule(32, 110),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(38, 50, 50, 50),
            ),
            CanonicalGridRule(
                "c4-shell-o-intermediate-diffuse-146",
                ElementGridRule(24, 38),
                ElementGridRule(28, 110),
                ElementGridRule(32, 146),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                oxygen_shell_angular_counts=(26, 74, 146, 74),
            ),
            CanonicalGridRule(
                "c4-shell-c-intermediate-diffuse-146",
                ElementGridRule(24, 38),
                ElementGridRule(28, 146),
                ElementGridRule(32, 110),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                carbon_shell_angular_counts=(26, 74, 146, 74),
            ),
            CanonicalGridRule(
                "c4-shell-heavy-alias-qualified-legacy-o",
                ElementGridRule(24, 38),
                ElementGridRule(28, 146),
                ElementGridRule(32, 194),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                carbon_shell_angular_counts=(26, 74, 146, 74),
                oxygen_shell_angular_counts=(26, 86, 194, 86),
            ),
            # First-frame angular localization found that hydrogen, followed
            # by carbon, is load-bearing for force convergence.  This is the
            # compact parent to qualify across the 100-frame bank.
            CanonicalGridRule(
                "c4-shell-heavy-alias-qualified-candidate",
                ElementGridRule(24, 74),
                ElementGridRule(28, 146),
                ElementGridRule(32, 110),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(50, 74, 74, 74),
                carbon_shell_angular_counts=promoted_counts,
            ),
            CanonicalGridRule(
                "c4-shell-hc-all-146",
                ElementGridRule(24, 50),
                ElementGridRule(28, 146),
                ElementGridRule(32, 110),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(38, 50, 50, 50),
                carbon_shell_angular_counts=promoted_counts,
            ),
            CanonicalGridRule(
                "c4-shell-ho-all-146",
                ElementGridRule(24, 50),
                ElementGridRule(28, 110),
                ElementGridRule(32, 146),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(38, 50, 50, 50),
                oxygen_shell_angular_counts=promoted_counts,
            ),
            CanonicalGridRule(
                "c4-shell-h-o-intermediate-diffuse-146",
                ElementGridRule(24, 50),
                ElementGridRule(28, 110),
                ElementGridRule(32, 146),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(38, 50, 50, 50),
                oxygen_shell_angular_counts=(26, 74, 146, 74),
            ),
            CanonicalGridRule(
                "c4-shell-h-next2",
                ElementGridRule(24, 74),
                ElementGridRule(28, 110),
                ElementGridRule(32, 110),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(50, 74, 74, 74),
            ),
            CanonicalGridRule(
                "c4-shell-h-next3",
                ElementGridRule(24, 110),
                ElementGridRule(28, 110),
                ElementGridRule(32, 110),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(74, 110, 110, 110),
            ),
            CanonicalGridRule(
                "c4-shell-h-next2-c-all-146",
                ElementGridRule(24, 74),
                ElementGridRule(28, 146),
                ElementGridRule(32, 110),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(50, 74, 74, 74),
                carbon_shell_angular_counts=promoted_counts,
            ),
            CanonicalGridRule(
                "c4-shell-h-next2-o-all-146",
                ElementGridRule(24, 74),
                ElementGridRule(28, 110),
                ElementGridRule(32, 146),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(50, 74, 74, 74),
                oxygen_shell_angular_counts=promoted_counts,
            ),
            CanonicalGridRule(
                "c4-shell-h-next2-heavy-146",
                ElementGridRule(24, 74),
                ElementGridRule(28, 146),
                ElementGridRule(32, 146),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=base_counts,
                hydrogen_shell_angular_counts=(50, 74, 74, 74),
                carbon_shell_angular_counts=promoted_counts,
                oxygen_shell_angular_counts=promoted_counts,
            ),
        )
    )
    # Minimal order-7 development rule.  PySCF's element-specific radial
    # transform supplies nonuniform quadrature nodes; every radial shell
    # carries the complete 26-point Lebedev rule.  Ethanol therefore has
    # 3*10*26 + 6*5*26 = 1,560 points.
    rules.append(
        CanonicalGridRule(
            "r7-minimal-heavy10-h5",
            ElementGridRule(5, 26),
            ElementGridRule(10, 26),
            ElementGridRule(10, 26),
        )
    )
    # Minimal-grid capacity ladder for matched teacher-density force/Fov
    # screening.  These isolate angular order, hydrogen radial resolution,
    # and heavy-atom radial resolution before combining them.
    rules.extend(
        (
            CanonicalGridRule(
                "r7-screen-heavy10-h5-a38",
                ElementGridRule(5, 38),
                ElementGridRule(10, 38),
                ElementGridRule(10, 38),
            ),
            CanonicalGridRule(
                "r7-screen-heavy10-h5-a50",
                ElementGridRule(5, 50),
                ElementGridRule(10, 50),
                ElementGridRule(10, 50),
            ),
            CanonicalGridRule(
                "r7-screen-heavy10-h5-a74",
                ElementGridRule(5, 74),
                ElementGridRule(10, 74),
                ElementGridRule(10, 74),
            ),
            CanonicalGridRule(
                "r7-screen-heavy10-h8-a26",
                ElementGridRule(8, 26),
                ElementGridRule(10, 26),
                ElementGridRule(10, 26),
            ),
            CanonicalGridRule(
                "r7-screen-heavy14-h5-a26",
                ElementGridRule(5, 26),
                ElementGridRule(14, 26),
                ElementGridRule(14, 26),
            ),
            CanonicalGridRule(
                "r7-screen-heavy14-h8-a26",
                ElementGridRule(8, 26),
                ElementGridRule(14, 26),
                ElementGridRule(14, 26),
            ),
            CanonicalGridRule(
                "r7-screen-heavy14-h8-a38",
                ElementGridRule(8, 38),
                ElementGridRule(14, 38),
                ElementGridRule(14, 38),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h8-a26",
                ElementGridRule(8, 26),
                ElementGridRule(20, 26),
                ElementGridRule(20, 26),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h8-a38",
                ElementGridRule(8, 38),
                ElementGridRule(20, 38),
                ElementGridRule(20, 38),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h8-heavy50-h38",
                ElementGridRule(8, 38),
                ElementGridRule(20, 50),
                ElementGridRule(20, 50),
            ),
            # Radial-capacity/pruning ladder around the 4,824-point H38
            # parent.  Symmetric rules test the total heavy-atom radial
            # requirement; asymmetric rules identify whether carbon or
            # oxygen is carrying it.
            CanonicalGridRule(
                "r7-prune-heavy18-h8-heavy50-h38",
                ElementGridRule(8, 38),
                ElementGridRule(18, 50),
                ElementGridRule(18, 50),
            ),
            CanonicalGridRule(
                "r7-prune-heavy16-h8-heavy50-h38",
                ElementGridRule(8, 38),
                ElementGridRule(16, 50),
                ElementGridRule(16, 50),
            ),
            CanonicalGridRule(
                "r7-prune-c18-o20-h8-heavy50-h38",
                ElementGridRule(8, 38),
                ElementGridRule(18, 50),
                ElementGridRule(20, 50),
            ),
            CanonicalGridRule(
                "r7-prune-c20-o18-h8-heavy50-h38",
                ElementGridRule(8, 38),
                ElementGridRule(20, 50),
                ElementGridRule(18, 50),
            ),
            CanonicalGridRule(
                "r7-prune-c16-o20-h8-heavy50-h38",
                ElementGridRule(8, 38),
                ElementGridRule(16, 50),
                ElementGridRule(20, 50),
            ),
            CanonicalGridRule(
                "r7-prune-c20-o16-h8-heavy50-h38",
                ElementGridRule(8, 38),
                ElementGridRule(20, 50),
                ElementGridRule(16, 50),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h8-heavy50-h26",
                ElementGridRule(8, 26),
                ElementGridRule(20, 50),
                ElementGridRule(20, 50),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h8-heavy50-h14",
                ElementGridRule(8, 14),
                ElementGridRule(20, 50),
                ElementGridRule(20, 50),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h8-heavy38-h50",
                ElementGridRule(8, 50),
                ElementGridRule(20, 38),
                ElementGridRule(20, 38),
            ),
            CanonicalGridRule(
                "r7-screen-heavy10-h10-a38",
                ElementGridRule(10, 38),
                ElementGridRule(10, 38),
                ElementGridRule(10, 38),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h5-a38",
                ElementGridRule(5, 38),
                ElementGridRule(20, 38),
                ElementGridRule(20, 38),
            ),
            CanonicalGridRule(
                "r7-screen-heavy14-h5-a50",
                ElementGridRule(5, 50),
                ElementGridRule(14, 50),
                ElementGridRule(14, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy14-h5-a38",
                ElementGridRule(5, 38),
                ElementGridRule(14, 38),
                ElementGridRule(14, 38),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy14a50-h5a38",
                ElementGridRule(5, 38),
                ElementGridRule(14, 50),
                ElementGridRule(14, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy14a50-h5a26",
                ElementGridRule(5, 26),
                ElementGridRule(14, 50),
                ElementGridRule(14, 50),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h5-a50",
                ElementGridRule(5, 50),
                ElementGridRule(20, 50),
                ElementGridRule(20, 50),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h6-a50",
                ElementGridRule(6, 50),
                ElementGridRule(20, 50),
                ElementGridRule(20, 50),
            ),
            CanonicalGridRule(
                "r7-screen-heavy16-h8-a50",
                ElementGridRule(8, 50),
                ElementGridRule(16, 50),
                ElementGridRule(16, 50),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h8-a50",
                ElementGridRule(8, 50),
                ElementGridRule(20, 50),
                ElementGridRule(20, 50),
            ),
            # PLAN-2026-07-30 compact point-count frontier around H50.
            # These isolate radial and angular resolution before combining
            # them in the 9,768-point balanced rule.
            CanonicalGridRule(
                "r7-frontier-heavy24-h10-a50",
                ElementGridRule(10, 50),
                ElementGridRule(24, 50),
                ElementGridRule(24, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy11-h5-a50",
                ElementGridRule(5, 50),
                ElementGridRule(11, 50),
                ElementGridRule(11, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy12-h5-a50",
                ElementGridRule(5, 50),
                ElementGridRule(12, 50),
                ElementGridRule(12, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy16-h5-a50",
                ElementGridRule(5, 50),
                ElementGridRule(16, 50),
                ElementGridRule(16, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy12-h8-a50",
                ElementGridRule(8, 50),
                ElementGridRule(12, 50),
                ElementGridRule(12, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy16-h6-a50",
                ElementGridRule(6, 50),
                ElementGridRule(16, 50),
                ElementGridRule(16, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy30-h12-a50",
                ElementGridRule(12, 50),
                ElementGridRule(30, 50),
                ElementGridRule(30, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy40-h16-a50",
                ElementGridRule(16, 50),
                ElementGridRule(40, 50),
                ElementGridRule(40, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy50-h20-a50",
                ElementGridRule(20, 50),
                ElementGridRule(50, 50),
                ElementGridRule(50, 50),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy20-h8-a74",
                ElementGridRule(8, 74),
                ElementGridRule(20, 74),
                ElementGridRule(20, 74),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy24-h10-a74",
                ElementGridRule(10, 74),
                ElementGridRule(24, 74),
                ElementGridRule(24, 74),
            ),
            CanonicalGridRule(
                "r7-frontier-heavy20-h8-a110",
                ElementGridRule(8, 110),
                ElementGridRule(20, 110),
                ElementGridRule(20, 110),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h8-heavy50-h74",
                ElementGridRule(8, 74),
                ElementGridRule(20, 50),
                ElementGridRule(20, 50),
            ),
            CanonicalGridRule(
                "r7-screen-heavy20-h10-a50",
                ElementGridRule(10, 50),
                ElementGridRule(20, 50),
                ElementGridRule(20, 50),
            ),
            # Point-efficient upgrades from the accepted 4,248-point
            # heavy20/H8/heavy50/H26 rule.  The first three isolate one
            # additional radial degree of freedom on oxygen, all heavy
            # atoms, or hydrogen.  The shell-promoted rules spend angular
            # points only on the intermediate/valence radial band, where
            # the force residual is expected to be most sensitive.
            CanonicalGridRule(
                "r7-upgrade-o22-h8-heavy50-h26",
                ElementGridRule(8, 26),
                ElementGridRule(20, 50),
                ElementGridRule(22, 50),
            ),
            CanonicalGridRule(
                "r7-upgrade-heavy21-h8-heavy50-h26",
                ElementGridRule(8, 26),
                ElementGridRule(21, 50),
                ElementGridRule(21, 50),
            ),
            CanonicalGridRule(
                "r7-upgrade-heavy20-h9-heavy50-h26",
                ElementGridRule(9, 26),
                ElementGridRule(20, 50),
                ElementGridRule(20, 50),
            ),
            CanonicalGridRule(
                "r7-upgrade-o22-h8-heavy50-h50",
                ElementGridRule(8, 50),
                ElementGridRule(20, 50),
                ElementGridRule(22, 50),
            ),
            CanonicalGridRule(
                "r7-upgrade-heavy21-h8-heavy50-h50",
                ElementGridRule(8, 50),
                ElementGridRule(21, 50),
                ElementGridRule(21, 50),
            ),
            CanonicalGridRule(
                "r7-upgrade-o-mid74-h8-heavy50-h26",
                ElementGridRule(8, 26),
                ElementGridRule(20, 50),
                ElementGridRule(20, 74),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=(50, 50, 50, 50),
                hydrogen_shell_angular_counts=(26, 26, 26, 26),
                oxygen_shell_angular_counts=(50, 50, 74, 50),
            ),
            CanonicalGridRule(
                "r7-upgrade-heavy-mid74-h8-heavy50-h26",
                ElementGridRule(8, 26),
                ElementGridRule(20, 74),
                ElementGridRule(20, 74),
                pruning="shell",
                shell_angular_fractions=(0.20, 0.45, 0.75),
                shell_angular_counts=(50, 50, 74, 50),
                hydrogen_shell_angular_counts=(26, 26, 26, 26),
            ),
        )
    )
    return rules


def complementary_orientation_rotations(count: int) -> tuple[np.ndarray, ...]:
    """Prospective proper rotations for C6 scalar orientation averages."""

    identity = np.eye(3)
    half_turn_x = np.diag([1.0, -1.0, -1.0])
    quarter_turn_z = np.asarray(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    quarter_turn_y = np.asarray(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    if count == 1:
        return (identity,)
    if count == 2:
        return (identity, half_turn_x)
    if count == 4:
        return (identity, half_turn_x, quarter_turn_z, quarter_turn_y)
    raise ValueError("complementary orientation count must be 1, 2, or 4")
