"""Static shell-subset quadrature plans for the component-separated QM9 B97 (= ML-J) grid.

The learned B97 grid is a radial-spoke grid: every (atom, Lebedev direction) spoke
carries its own learned radial CDF.  On a chosen radial shell the 146 directions can
be replaced by a lower-order Lebedev rule that is *contained* in the 146-point rule
(6, 14 or 26 points).  The retained spokes are re-weighted by w_n / w_146, so that
shell is integrated by the exact n-point rule on the very same learned radii; order 0
removes the shell.  The selection depends on the composition only and is applied
before AO evaluation through the grid's ``_apply_point_plan_before_ao`` hook, which
every feature path uses (prepare_density_batch, build_features, factor features).
ColdComponentBoundary.topology builds the planned clone, so training, ColdJ, the
cached runtime, TDA and the excited-state forces all integrate on the same points.

Zero-shot audit (12 validation molecules, deltas against the unplanned model):
  s0_26    heavy shell 0 (r ~ 0.003 bohr) -> 26 points: -4.6 % points,
           dF_B97 0.09 meV/A, dOV 0.0000 mHa, teacher errors unchanged
  s0_drop  heavy shell 0 removed: -5.6 % points, dF_B97 0.12 meV/A, dOO 0.019 mHa
Non-subset orders (e.g. shell 1 -> 110) need a second controller evaluation and are
not offered here.

Radial ranks (--heavy-shells/--hydrogen-shells) change the shape of template-derived
controller buffers; ``load_module_state`` lets a checkpoint of another rank initialize
the learned tensors while those buffers keep their freshly built values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from model.pbe_operator.adaptive_quadrature_v3 import (
    DifferentiableGeometryAdaptiveXCFunctional,
)
from model.functional_spec import semilocal_functional
from model.xc.wb97xd_torch import WB97XDLocalFunctional  # noqa: F401 (re-export)
from scripts.qm9_cs_contract import _PreparedB97

PRESETS = {
    "none": "",
    "s0_26": "heavy0=26",
    "s0_drop": "heavy0=0",
}
SUBSET_ORDERS = (0, 6, 14, 26)            # contained in the 146-point rule; 0 removes the shell
GROUPS = ("heavy", "hydrogen")
DEFAULT_RADIAL_SHELLS = (12, 5)


def parse_shell_plan(spec) -> tuple[tuple[str, int, int], ...]:
    """Canonical ((group, shell, order), ...) from a preset name or tokens such as
    "heavy0=26,hydrogen0=26".  The empty tuple is the historical full grid."""
    if spec is None:
        return ()
    if isinstance(spec, tuple):
        spec = plan_name(spec)
    text = PRESETS.get(str(spec).strip(), str(spec).strip())
    entries = {}
    for token in filter(None, (t.strip() for t in text.split(","))):
        key, _, value = token.partition("=")
        group = next((g for g in GROUPS if key.startswith(g)), None)
        if group is None or not key[len(group):].isdigit() or not value.strip().isdigit():
            raise ValueError(f"bad shell-plan token {token!r} (expected e.g. heavy0=26)")
        order = int(value)
        if order not in SUBSET_ORDERS:
            raise ValueError(f"shell order {order} is not a subset of the 146-point rule {SUBSET_ORDERS}")
        entries[(group, int(key[len(group):]))] = order
    return tuple((g, s, o) for (g, s), o in sorted(entries.items()))


def plan_name(entries) -> str:
    """Inverse of parse_shell_plan ("none" for the full grid)."""
    entries = tuple(entries)
    if not entries:
        return "none"
    text = ",".join(f"{g}{s}={o}" for g, s, o in entries)
    return next((name for name, value in PRESETS.items() if value == text), text)


def _arg(args, key, default=None):
    value = args.get(key, default) if isinstance(args, dict) else getattr(args, key, default)
    return default if value is None or value == "None" else value


def grid_options_from_args(args) -> dict:
    """ColdComponentBoundary keyword arguments for the B97 grid recorded in checkpoint
    ``args``.  Empty for the historical grid, so old checkpoints rebuild unchanged."""
    out = {}
    if parse_shell_plan(_arg(args, "b97_shell_plan", "none")):
        out["b97_shell_plan"] = plan_name(parse_shell_plan(_arg(args, "b97_shell_plan")))
    ranks = (int(_arg(args, "heavy_shells", 12)), int(_arg(args, "hydrogen_shells", 5)))
    if ranks != DEFAULT_RADIAL_SHELLS:
        out.update(heavy_shells=ranks[0], hydrogen_shells=ranks[1])
    if int(_arg(args, "k_inner_drop", 0)):         # K chart inner-shell drop (ColdComponentBoundary.k_inner_drop)
        out["k_inner_drop"] = int(_arg(args, "k_inner_drop"))
    return out


@dataclass(frozen=True)
class ShellSubsetPlan:
    """Retained template points (ascending, so atom-contiguous) and their weight scale."""

    name: str
    indices: torch.Tensor      # [kept] long
    scale: torch.Tensor        # [kept] float64, w_n / w_146 on reduced shells, 1 elsewhere
    sizes: torch.Tensor        # [atoms] long
    points_before: int

    @property
    def points_after(self) -> int:
        return int(self.indices.numel())


def _lebedev(order):
    from pyscf.dft import LebedevGrid
    grid = np.asarray(LebedevGrid.MakeAngularGrid(int(order)), dtype=np.float64)
    return torch.as_tensor(grid[:, :3]), torch.as_tensor(grid[:, 3] / grid[:, 3].sum())


def subset_directions(directions, weights, order):
    """Indices of the order-n Lebedev directions inside ``directions`` and the weight
    ratios w_n / w; raises unless the n-point rule is an exact subset."""
    small, small_w = _lebedev(order)
    big = directions.detach().double().cpu()
    gap, match = (small[:, None] - big[None]).norm(dim=-1).min(-1)
    if float(gap.max()) > 1e-10:
        raise ValueError(f"the {order}-point Lebedev rule is not contained in the {len(big)}-point rule")
    return match, small_w / weights.detach().double().cpu()[match]


def build_shell_subset_plan(template, entries, *, allow_identity=False) -> ShellSubsetPlan | None:
    """Plan on a ConsistentLebedevGridTemplate (one complete rule on every shell)."""
    entries = parse_shell_plan(entries)
    if not entries and not allow_identity:
        return None
    point_index = template.point_index.detach().cpu()             # [atom, direction, shell]
    elements = template.atom_element_indices.detach().cpu()
    numbers = template.atomic_numbers.detach().cpu()
    parent = template.parent_atoms.detach().cpu()
    keep = torch.ones(int(template.points), dtype=torch.bool)
    scale = torch.ones(int(template.points), dtype=torch.float64)
    cache = {}
    for atom in range(point_index.shape[0]):
        group = "hydrogen" if int(numbers[atom]) == 1 else "heavy"
        element = int(elements[atom])
        directions = int(template.element_direction_counts[element])
        shells = int(template.element_shell_counts[element])
        for g, shell, order in entries:
            if g != group:
                continue
            if shell >= shells:
                raise ValueError(f"shell {shell} does not exist for Z={int(numbers[atom])} ({shells} shells)")
            keep[point_index[atom, :directions, shell]] = False
            if order == 0:
                continue
            if (element, order) not in cache:
                cache[(element, order)] = subset_directions(
                    template.lebedev_directions[element, :directions],
                    template.lebedev_weights[element, :directions], order)
            match, ratio = cache[(element, order)]
            selected = point_index[atom, match, shell]
            keep[selected] = True
            scale[selected] = ratio
    indices = torch.nonzero(keep, as_tuple=False).flatten()
    owners = parent[indices]
    if bool((owners[1:] < owners[:-1]).any()):
        raise RuntimeError("template points are not atom-contiguous")
    sizes = torch.bincount(owners, minlength=point_index.shape[0]).to(template.atomic_grid_sizes.dtype)
    if bool((sizes == 0).any()):
        raise ValueError("a shell plan may not remove every point of an atom")
    device = template.offsets.device
    return ShellSubsetPlan(plan_name(entries), indices.to(device), scale[indices].to(device),
                           sizes.to(device), int(template.points))


class ShellPlannedXC(DifferentiableGeometryAdaptiveXCFunctional):
    """The accepted B97 grid functional with a static shell-subset plan before AO evaluation."""

    def __init__(self, *args, shell_plan: ShellSubsetPlan, **kwargs):
        super().__init__(*args, **kwargs)
        self.shell_plan_name = shell_plan.name
        self.register_buffer("shell_plan_indices", shell_plan.indices.clone(), persistent=False)
        self.register_buffer("shell_plan_scale", shell_plan.scale.clone(), persistent=False)
        self.register_buffer("shell_plan_sizes", shell_plan.sizes.clone(), persistent=False)
        # Size bound of the packed atomic grids (unused by the pointwise B97 functional).
        self._atomic_grid_size_bound_shape = torch.zeros(
            int(shell_plan.sizes.max()), 0, dtype=torch.long, device=shell_plan.sizes.device)

    def _apply_point_plan_before_ao(self, coordinates, weights, atomic_weights):
        if self.context_integration_plan is not None:
            raise ValueError("a shell-subset plan cannot be combined with a context integration plan")
        index = self.shell_plan_indices
        scale = self.shell_plan_scale.to(weights)
        return (coordinates.index_select(-2, index), weights.index_select(-1, index) * scale,
                atomic_weights.index_select(-1, index) * scale.to(atomic_weights), self.shell_plan_sizes)


class ShellPlannedPreparedB97(_PreparedB97):
    """_PreparedB97 (same functional, measure and forward) on a shell-subset plan."""

    def __init__(self, controller, template, plan: ShellSubsetPlan):
        torch.nn.Module.__init__(self)
        self.grid = ShellPlannedXC(
            semilocal_functional(evaluation_dtype=torch.float64), template, controller,
            measure_mode="complete", atomic_measure_mode="pushforward", shell_plan=plan,
        )


def make_b97(controller, template, entries):
    """The B97 clone for one composition: the historical _PreparedB97 without a plan."""
    plan = build_shell_subset_plan(template, entries)
    if plan is None:
        return _PreparedB97(controller, template)
    return ShellPlannedPreparedB97(controller, template, plan)


def load_module_state(module, state):
    """module.load_state_dict(state), except that template-shaped *buffers* whose shape
    differs (a B97 grid of another radial rank) keep their freshly built values.
    Identical to the strict load whenever every shape matches."""
    own = module.state_dict()
    mismatched = [k for k, v in state.items() if k in own and tuple(own[k].shape) != tuple(v.shape)]
    if not mismatched:
        return module.load_state_dict(state)
    buffers = {name for name, _ in module.named_buffers()}
    learned = [k for k in mismatched if k not in buffers]
    if learned:
        raise ValueError(f"learned tensors change shape between grids: {learned[:4]}")
    result = module.load_state_dict({k: v for k, v in state.items() if k not in mismatched}, strict=False)
    if set(result.missing_keys) - set(mismatched) or result.unexpected_keys:
        raise ValueError(f"incompatible state: missing {result.missing_keys[:4]}, "
                         f"unexpected {result.unexpected_keys[:4]}")
    return result
