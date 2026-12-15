"""Cold-start, component-separated QM9 B97 + K boundary (no aspirin weights).

* every learned tensor starts cold: random EquiformerV3 trunk, zero-output
  radial CDF heads (exactly the Treutler-M4 radial grid), analytic K core;
  only architecture hyperparameters are read from the historical checkpoints;
* B97 integrates the second-order remainder E[P] - E[P0] - <P-P0, V(P0)> on
  its small grid; the exact affine reference E[P0] + <P-P0, V(P0)> is external
  (teacher-grid bank from scripts/generate_qm9_sl0_reference_bank.py);
* angular grids may be lab-fixed Lebedev (no learned frame, no C12 mixture);
* B97 and K are separate scalars with separate exact targets.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.func import functional_call

from model.hybrid.learned_thc_exchange import (
    AtomLocalDualTHCContext, EnvironmentSO3RadialAngularDualizer, apply_low_rank_dualization,
)
from model.hybrid.overlap_moment import fixed_residual_overlap_moment_weights
from model.hybrid.xc_quantile_k_grid import XCQuantileKGridController
from model.pbe_operator.classical_grid_rules import CanonicalGridRule, ElementGridRule
from model.pbe_operator.hub_spoke_grid import (
    EquiformerV3HubAdapter, HubSpokeGridConfig, HubSpokeGridController,
)
from model.pbe_operator.radial_attention_grid import ConsistentLebedevGridTemplate
from model.grids.ao import eval_ao_values
from model.grids.becke import becke_partition_weights_radius
from model.integrals.one_electron import build_mol, overlap_of_positions
from scripts.qm9_cs_contract import (
    ACCEPTED_XCK, BOHR_ANG, GRID_ARCHITECTURE, SPECIES, accepted_contract, load_architecture, native_grid_arguments,
)
from scripts.qm9_cs_grid_plans import make_b97, parse_shell_plan, plan_name
from scripts.qm9_cs_thc_kernel import _analytic_blocks, _c2_cutoff

ROOT = Path(__file__).resolve().parents[1]
K_WEIGHTS = ("dual", "quadrature")


def _check_k_weights(mode):
    mode = str(mode).strip().lower()
    if mode not in K_WEIGHTS:
        raise ValueError(f"K weights must be one of {K_WEIGHTS}, got {mode!r}")
    return mode


class LebedevChartSource:
    """Composition-cached templates for one fixed (radial, Lebedev) rule."""

    def __init__(self, device, rule: CanonicalGridRule, angular: int, capacity: int = 8, basis: str = "def2-svpd"):
        self.device, self.rule, self.angular, self.capacity = device, rule, angular, capacity
        self.basis = basis      # the AO basis of the templates (B97/J grid and dense K chart collocation)
        self.cache: OrderedDict[tuple[int, ...], ConsistentLebedevGridTemplate] = OrderedDict()

    def prepare(self, row):
        numbers = tuple(int(v) for v in row["numbers"])
        template = self.cache.get(numbers)
        if template is None:
            positions = np.asarray(row["positions_ang"], dtype=np.float64) / BOHR_ANG
            # the grid depends on the nuclei only; spin = parity keeps odd-electron neutral compositions
            # (closed-shell anions/cations, e.g. OH-) constructible
            template = ConsistentLebedevGridTemplate(
                build_mol(numbers, positions, self.basis, spin=sum(numbers) % 2), self.rule, device=self.device)
            if template.maximum_directions != self.angular or not bool(
                    (template.element_direction_counts == self.angular).all()):
                raise ValueError("incomplete angular design")
            self.cache[numbers] = template
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(numbers)
        # the atomic numbers on the device once per composition (a host list -> device copy synchronizes the host
        # with the device; read-only downstream)
        zs = self.__dict__.setdefault("_z", {})
        z = zs.get(numbers)
        if z is None:
            if len(zs) > 2 * self.capacity:
                zs.clear()
            z = zs[numbers] = torch.as_tensor(numbers, device=self.device, dtype=torch.long)
        return template, z


def b97_rule(angular, heavy=12, hydrogen=5, extra=None):
    """H/C/N/O/F rule; ``extra`` {symbol: radial shells} adds further elements (transition-metal model)."""
    h, x = ElementGridRule(hydrogen, angular), ElementGridRule(heavy, angular)
    if not extra:
        return CanonicalGridRule(f"qm9-cs-b97-h{heavy}-h{hydrogen}-a{angular}", h, x, x,
                                 nitrogen=x, fluorine=x)
    tag = "-".join(f"{k}{v}" for k, v in sorted(extra.items()))
    return CanonicalGridRule(f"qm9-cs-b97-h{heavy}-h{hydrogen}-a{angular}-{tag}", h, x, x, nitrogen=x, fluorine=x,
                             extra_elements=tuple((k, ElementGridRule(int(v), angular))
                                                  for k, v in sorted(extra.items())))


class ColdComponentBoundary:
    """Shared cold trunk; B97 remainder scalar and THC K scalar kept separate."""

    def __init__(self, manifest, *, device="cuda", b97_angular=110, heavy_shells=12,
                 hydrogen_shells=5, lab_frame=True, seed=20261007, pair_adapter=False, k_shells=6,
                 k_angular=50, k_gram_iterations=4, b97_mode="remainder",
                 core_radius_heavy=0.7, core_radius_h=0.35, cell_saturation=0.0,
                 b97_shell_plan="none", irrep_norm_mode="c1", irrep_norm_floor=0.05,
                 architecture=GRID_ARCHITECTURE, accepted_checkpoint=ACCEPTED_XCK,
                 species=SPECIES, basis="def2-svpd", element_shells=None, k_weights="dual", k_inner_drop=0):
        # species / basis / element_shells: the transition-metal model (scripts/train_tm_cs.py) extends the
        # element set beyond H/C/N/O/F, uses def2-TZVP, and gives the new elements their own B97 radial shell counts
        # ({symbol: shells}; K keeps k_shells for every element, its 12/5 source chart uses 12 for them).
        self.device = torch.device(device)
        self.manifest = manifest
        self.species, self.basis = tuple(int(z) for z in species), str(basis)
        self.element_shells = {str(k): int(v) for k, v in (element_shells or {}).items()}
        self.b97_angular, self.lab_frame = int(b97_angular), bool(lab_frame)
        payload = load_architecture(accepted_checkpoint)
        self.config = accepted_contract(payload)            # THC hyperparameters only
        architecture_payload = load_architecture(architecture)
        grid_config = dict(architecture_payload["adaptive_config"])
        if grid_config.get("quantile_direct_parameters") is not True or grid_config.get("l_max") != 6:
            raise ValueError("expected the direct-CDF l=6 grid architecture")
        grid_config.update(elements=self.species, protected_core_shells=(0,) * len(self.species),
                           enable_frame_rotation=not self.lab_frame,
                           enable_frame_id_embedding=False, seed=int(seed),
                           # irrep normalization of the spoke heads (B97 grid, K chart, J grid): C1 clamp at 0.05.
                           # Identical to the trained (historical) function wherever an atom's irrep RMS >= 0.05 (every
                           # QM9 test atom); finite forces at sites without an invariant of some degree (Td, inversion
                           # centres), where the historical 1e-6 clamp gives 1e2-1e3 eV/A (control C1, 2026-10-12).
                           irrep_norm_mode=irrep_norm_mode, irrep_norm_floor=float(irrep_norm_floor),
                           cell_saturation=bool(cell_saturation > 0),
                           cell_saturation_margin=float(cell_saturation) if cell_saturation > 0 else 1.4)
        self.grid_config = HubSpokeGridConfig(**grid_config)
        self.backbone_options = native_grid_arguments(manifest, device, architecture).backbone_options
        torch.manual_seed(int(seed))
        backbone = EquiformerV3HubAdapter(
            source_root=ROOT / "third_party/equiformer_v3", **self.backbone_options,
        ).to(device=self.device, dtype=torch.float32)
        self.b97_source = LebedevChartSource(
            self.device, b97_rule(self.b97_angular, heavy_shells, hydrogen_shells, self.element_shells),
            self.b97_angular, basis=self.basis)
        # B97 (= ML-J) point set: radial ranks and an optional static shell-subset plan
        # (scripts/qm9_cs_grid_plans.py); "none" is the historical full grid.
        self.radial_shells = (int(heavy_shells), int(hydrogen_shells))
        self.b97_shell_plan = parse_shell_plan(b97_shell_plan)
        if b97_mode not in ("remainder", "full", "core"):
            raise ValueError("b97_mode must be remainder, full or core")
        self.b97_mode = b97_mode
        self.core_grid = CoreReferenceGrid(core_radius_heavy, core_radius_h) if b97_mode == "core" else None
        self.k_shells, self.k_angular = int(k_shells), int(k_angular)
        self.k_gram_iterations = int(k_gram_iterations)
        # K point weights: "dual" (production) = the product-Gram overlap duals of fixed_residual_overlap_moment_weights
        # (k_gram_iterations Richardson steps, 0 = exact solve); "quadrature" = the chart's own quadrature weights,
        # a_p = w_p |phi(p)|^2 (the Richardson initial iterate: a_p c_p c_p^T = w_p phi_p phi_p^T), no overlap fit.
        # A checkpoint trained with "quadrature" carries it in its model state (load_state_dict); MLES_K_WEIGHTS
        # overrides both (diagnostics).
        self.k_weights = _check_k_weights(k_weights)
        k_rule = ElementGridRule(self.k_shells, self.k_angular)
        k_extra = tuple((k, k_rule) for k in sorted(self.element_shells)) or None
        # K chart inner-shell drop: the chart's k_shells radial nodes are the outer k_shells
        # of the (k_shells + drop)-node quantile rule, so a 5-shell chart with drop 1 keeps the 6-shell chart's shells
        # 1-5 at their quantiles (the r ~ 0.01 bohr shell 0 carries nothing)
        self.k_inner_drop = int(k_inner_drop)
        if self.k_inner_drop and k_extra:
            raise ValueError("k_inner_drop covers H/C/N/O/F only")
        k_drops = (self.k_inner_drop,) * 3 if self.k_inner_drop else None
        self.k_source = LebedevChartSource(self.device, CanonicalGridRule(
            f"qm9-cs-k{self.k_shells}-a{self.k_angular}" + ("-x" + "".join(k for k, _ in k_extra) if k_extra else "")
            + (f"-d{self.k_inner_drop}" if self.k_inner_drop else ""),
            k_rule, k_rule, k_rule, nitrogen=k_rule, fluorine=k_rule, extra_elements=k_extra,
            inner_shell_drop_counts=k_drops), self.k_angular, basis=self.basis)
        # The K CDF resampler needs an unchanged angular rule between its
        # 12/5 source chart and its 6-shell target, so K owns a 12/5x50 chart.
        # K samples only the per-spoke CDF, so its chart keeps 12/5 whatever the B97 rank.
        self.k_chart = LebedevChartSource(
            self.device, b97_rule(self.k_angular, 12, 5, {k: 12 for k in self.element_shells}), self.k_angular,
            basis=self.basis)
        anchor = self._anchor(manifest, self.species)
        source_template, _ = self.b97_source.prepare(anchor)
        k_chart_template, _ = self.k_chart.prepare(anchor)
        target_template, _ = self.k_source.prepare(anchor)
        self.master = HubSpokeGridController(source_template, self.grid_config,
                                             backbone=backbone).to(self.device)
        self._b97_source_template = source_template
        self.transport_config = None      # learned spherical-density (Moser-flow) transport of the B97 directions
        k_controller = HubSpokeGridController(k_chart_template, self.grid_config,
                                              backbone=backbone).to(self.device)
        self.k_master = XCQuantileKGridController(
            k_controller, k_chart_template, target_template).to(self.device)
        del k_controller
        core = {name: payload["model_config"][name] for name in (
            "radial_channels", "maximum_angular", "radial_scale_bohr",
            "environment_radial_channels", "environment_hidden_channels",
            "environment_layers", "environment_cutoff_bohr", "environment_maximum_angular")}
        core["species_atomic_numbers"] = torch.tensor(self.species)
        self.core = EnvironmentSO3RadialAngularDualizer(**core).to(self.device)
        # The pair-conditioned tensor-core adapter (an exploratory K option) was removed: no trained model uses it
        # (pair_adapter=False in every M1 / M3 checkpoint); the attribute stays None for the callers that test it.
        if pair_adapter:
            raise ValueError("the pair-conditioned tensor-core adapter is not supported (no trained model uses it)")
        self.adapter = None
        self.clones: OrderedDict[tuple[int, ...], tuple] = OrderedDict()
        self.grid = SimpleNamespace(master=self.master)   # NativeQM9J attachment shim
        self.j = None
        self.j_cell = None      # optional parameter-free Gaussian-cell Hartree (qm9_gaussian_cell_j)
        # Optional learned J grid (scripts/train_qm9_j_grid.py): the cell J's own points from a second B97-template
        # controller on the shared trunk; None = the cell J reads the B97 points.
        self.j_grid_master = None
        self.j_grid_template = "b97"   # "b97" (the B97 rule) or "kchart" (the K chart's 12/5-shell x 50 Lebedev rule)
        self.j_execution = None        # TiledOptions of the J grid (None: the B97 grid's)
        self.j_shell_plan = None       # J grid shell-subset plan on the b97 template (None: the B97 plan)
        self._j_clones: OrderedDict[tuple[int, ...], tuple] = OrderedDict()
        # B97 execution: None = dense AO collocation; a scripts.qm9_b97_tiled.TiledOptions = tiled,
        # linear-memory execution of the same quadrature (set_b97_execution).
        self.b97_execution = None
        # K execution: None = dense AtomLocalDualTHCContext; a scripts.qm9_k_thc_linear.LinearKOptions =
        # linear-scaling local chart / streamed THC (set_k_execution).  The linear path reads the live
        # overlap through a block provider and accepts the block-sparse LocalOverlap in the ip_s slot.
        self.k_execution = None

    def attach_j(self, free_atoms, *, grid_gradients=False, overrides=None, own_trunk=False):
        self.j = ColdJ(self, free_atoms, grid_gradients=grid_gradients, overrides=overrides,
                       own_trunk=own_trunk)
        return self.j

    @staticmethod
    def _anchor(manifest, species=SPECIES):
        """A molecule holding every species (it fixes the master controllers' template buffers).  No real molecule
        holds the transition-metal model's 19 elements: then a synthetic, widely spaced chain is used."""
        import json
        rows = json.loads(Path(manifest).read_text())["records"]
        found = next((r for r in rows if set(species).issubset(r["numbers"])), None)
        if found is not None:
            return found
        numbers = sorted(set(int(z) for z in species))
        return dict(numbers=numbers, positions_ang=[[4.0 * i, 0.0, 0.0] for i in range(len(numbers))])

    @property
    def trunk(self):
        return self.master.backbone

    def enable_spherical_transport(self, options=None):
        """Promote the B97 grid controller to the learned spherical-density transport (Moser flow of the
        laboratory-fixed Lebedev directions; model/pbe_operator/spherical_density_transport.py).
        Call after loading weights and before building the optimizer: the head starts at zero, so the promoted
        grid reproduces its parent, and the composition controllers are rebuilt with the same transport."""
        from model.pbe_operator.spherical_density_transport import (
            SphericalTransportConfig, promote_to_spherical_transport)
        self.transport_config = SphericalTransportConfig(**(options or {}))
        promote_to_spherical_transport(self.master, self._b97_source_template, self.transport_config)
        self.clones.clear()
        return self.transport_config

    def parameter_groups(self, rates):
        groups = [
            dict(name="trunk", params=list(self.trunk.parameters()), lr=rates["trunk"]),
            dict(name="b97_cdf", params=[p for n, p in self.master.named_parameters()
                                         if not n.startswith(("backbone.", "spherical_density_head."))],
                 lr=rates["b97_cdf"]),
            dict(name="k_cdf", params=[p for p in self.k_master.parameters() if p.requires_grad],
                 lr=rates["k_cdf"]),
            dict(name="core", params=list(self.core.parameters()), lr=rates["core"]),
        ]
        if self.transport_config is not None:
            groups.append(dict(name="transport", params=list(self.master.spherical_density_head.parameters()),
                               lr=rates.get("transport", rates["b97_cdf"])))
        if self.j is not None:
            groups.append(dict(name="j_readout", params=list(self.j.parameters().values()),
                               lr=rates["j"]))
            if self.j.trunk is not None:
                groups.append(dict(name="j_trunk", params=list(self.j.trunk.parameters()),
                                   lr=rates.get("j_trunk", rates["j"])))
        ids = [id(p) for g in groups for p in g["params"]]
        if len(ids) != len(set(ids)) or any(not g["params"] for g in groups):
            raise RuntimeError("duplicate or empty optimizer group")
        return groups

    def modules(self):
        modules = OrderedDict(master=self.master, k_master=self.k_master, core=self.core)
        if self.j is not None:
            modules["j"] = self.j.readout
            if self.j.trunk is not None:
                modules["j_trunk"] = self.j.trunk
        return modules

    def state_dict(self):
        state = {name: module.state_dict() for name, module in self.modules().items()}
        if self.j is not None and self.j.scales is not None:
            state["j_scales"] = [s.cpu() for s in self.j.scales]
        if self.b97_shell_plan or self.radial_shells != (12, 5):
            state["b97_grid"] = dict(shell_plan=plan_name(self.b97_shell_plan),
                                     heavy_shells=self.radial_shells[0], hydrogen_shells=self.radial_shells[1])
        if self._element_contract():
            state["elements"] = self._element_contract()
        if self.k_weights != "dual":
            state["k_weights"] = self.k_weights
        return state

    def _element_contract(self):
        """Element set, basis and per-element shells when they differ from the organic model's (else {})."""
        if self.species == tuple(SPECIES) and self.basis == "def2-svpd" and not self.element_shells:
            return {}
        from model.functional_spec import current
        return dict(species=list(self.species), basis=self.basis, element_shells=dict(self.element_shells),
                    functional=current().name)

    def load_state_dict(self, state):
        elements = state.get("elements", {})
        mine = self._element_contract()
        if {k: v for k, v in elements.items() if k != "functional"} != {
                k: v for k, v in mine.items() if k != "functional"}:
            raise ValueError(f"checkpoint elements {elements} differ from the model's {mine}")
        if elements.get("functional", mine.get("functional")) != mine.get("functional"):
            raise ValueError(f"checkpoint functional {elements.get('functional')} differs from MLES_FUNCTIONAL "
                             f"({mine.get('functional')})")
        grid = state.get("b97_grid", dict(shell_plan="none", heavy_shells=12, hydrogen_shells=5))
        if (int(grid["heavy_shells"]), int(grid["hydrogen_shells"])) != self.radial_shells:
            raise ValueError(f"checkpoint B97 radial ranks {grid['heavy_shells']}/{grid['hydrogen_shells']} "
                             f"differ from the model's {self.radial_shells}; build the model with "
                             "scripts.qm9_cs_grid_plans.grid_options_from_args(args)")
        for name, module in self.modules().items():
            if name == "j" and "j" not in state:
                # checkpoints trained without the ML-J head (e.g. the A4 B97 + K controls): the runtime uses
                # the learned J grid with MLES_ML_J=0, so the head stays at its initialization
                import warnings
                warnings.warn("checkpoint has no ML-J head state; the ML-J head is left at initialization")
                continue
            module.load_state_dict(state[name])
        if self.j is not None and "j_scales" in state:
            self.j.scales = tuple(s.to(self.device) for s in state["j_scales"])
        # the K weights the heads were trained with (absent: the production overlap duals)
        self.k_weights = _check_k_weights(state.get("k_weights", "dual"))
        if "b97_grid" in state and parse_shell_plan(grid["shell_plan"]) != self.b97_shell_plan:
            # A checkpoint integrates on the point set it was trained on.
            self.set_b97_shell_plan(grid["shell_plan"])

    def set_b97_shell_plan(self, spec):
        """Install a shell-subset plan ("none", "s0_26", "s0_drop", "heavy0=26,...")."""
        self.b97_shell_plan = parse_shell_plan(spec)
        self.clones.clear()

    def topology(self, row):
        if self.b97_execution is not None:
            # Tiled execution never reads PySCF's molecular Becke partition of the templates (O(P N^2) on
            # the CPU); qm9_b97_tiled.fast_composition_templates builds bitwise-identical templates without it.
            from scripts.qm9_b97_tiled import fast_composition_templates
            with fast_composition_templates():
                return self._topology(row)
        return self._topology(row)

    def _topology(self, row):
        numbers = tuple(int(v) for v in row["numbers"])
        source, z = self.b97_source.prepare(row)
        k_chart, _ = self.k_chart.prepare(row)
        target, _ = self.k_source.prepare(row)
        entry = self.clones.get(numbers)
        if entry is None:
            if self.transport_config is not None:
                from model.pbe_operator.spherical_density_transport import (
                    SphericalTransportHubSpokeGridController)
                controller = SphericalTransportHubSpokeGridController(
                    source, self.grid_config, transport_config=self.transport_config,
                    backbone=self.master.backbone).to(self.device)
            else:
                controller = HubSpokeGridController(source, self.grid_config,
                                                    backbone=self.master.backbone).to(self.device)
            if {n: p.shape for n, p in controller.named_parameters()} != {
                    n: p.shape for n, p in self.master.named_parameters()}:
                raise ValueError("composition-specific B97 controller shapes differ")
            b97 = make_b97(controller, source, self.b97_shell_plan).to(self.device)
            k_controller = HubSpokeGridController(k_chart, self.grid_config,
                                                  backbone=self.master.backbone).to(self.device)
            k = XCQuantileKGridController(k_controller, k_chart, target).to(self.device)
            if {n: p.shape for n, p in k.named_parameters()} != {
                    n: p.shape for n, p in self.k_master.named_parameters()}:
                raise ValueError("K grid contains molecule-dependent learned parameters")
            entry = (b97, k)
            self.clones[numbers] = entry
            if len(self.clones) > 8:
                self.clones.popitem(last=False)
        else:
            self.clones.move_to_end(numbers)
        return source, z, entry

    def features(self, row, positions, *, detach_parameters=False):
        """Shared trunk features and edge scalars, computed once per molecule.

        detach_parameters keeps every coordinate derivative but stops parameter
        gradients from reaching the trunk (a component that may read, not train, it).
        """
        _, z, _ = self.topology(row)
        if self.b97_execution is not None and not self._shared_edges_needed() and not detach_parameters:
            # Linear runtime: the dense [N, N, C] attention-edge scalars (O(N^2) memory) are read only by an
            # ML-J readout that shares this trunk; B97/K controllers read the node features alone.
            return self.trunk.hub_features_batch(positions.float()[None], z), None
        if not detach_parameters:
            return self.trunk.hub_features_and_edges_batch(positions.float()[None], z)
        frozen = {n: p.detach() for n, p in self.trunk.named_parameters()}
        return _call_detached(self.trunk, frozen, positions.float()[None], z)

    def _shared_edges_needed(self):
        """Edge scalars of the shared trunk feed only an ML-J readout without its own trunk."""
        j = self.j
        return j is not None and hasattr(j, "inner") and getattr(j, "trunk", None) is None

    def b97(self, row, positions, density, reference, shared, *, create_graph, remainder=True):
        """B97 energy and its P derivative (operator): the H2 remainder by default,
        or (remainder=False, for the A/B control) the full semilocal integrand."""
        features = shared[0]
        if self.b97_mode == "core":
            return self.b97_core(row, positions, density, reference, shared, create_graph=create_graph)
        if self.b97_mode == "full":
            remainder = False
        _, _, (b97, _) = self.topology(row)
        if not remainder:
            return functional_call(
                b97, {"grid.controller." + n: p for n, p in self.master.named_parameters()},
                (positions, features, density, True, create_graph), strict=False)
        half = (0.5 * reference).to(positions)
        previous = b97.grid.set_reference_center_densities(half, half)
        try:
            return functional_call(
                b97, {"grid.controller." + n: p for n, p in self.master.named_parameters()},
                (positions, features, density, True, create_graph), strict=False)
        finally:
            b97.grid.set_reference_center_densities(*previous)

    def set_b97_execution(self, mode="dense", options=None):
        """'dense' (historical [points, nao] AO collocation) or 'tiled' (scripts/qm9_b97_tiled.py:
        spatial tiles, screened local AOs, neighbour-list Becke/saturation, closed-form adjoints).
        Same learned quadrature and integrand; validated against dense in
        runs/audits/qm9_cs_20261007/scaling/b97_tiled_validation_*.json."""
        if mode == "dense":
            self.b97_execution = None
        elif mode == "tiled":
            from scripts.qm9_b97_tiled import TiledOptions
            if self.b97_mode != "full":
                raise ValueError("tiled B97 executes the full integrand (b97_mode='full') only")
            self.b97_execution = options if options is not None else TiledOptions()
        else:
            raise ValueError("B97 execution must be 'dense' or 'tiled'")

    def b97_tiled(self, row, positions, shared, *, live=True):
        """Tiled B97 grid (scripts.qm9_b97_tiled.TiledB97Grid): no dense AO tensors; live in the
        positions and trunk features unless live=False (fixed-geometry SCF)."""
        from scripts.qm9_b97_tiled import TiledOptions, tiled_b97_grid
        return tiled_b97_grid(self, row, positions, shared, self.b97_execution or TiledOptions(), live=live)

    def new_j_grid_master(self, template="b97", shell_plan=None):
        """A J grid controller on ``template`` ("b97" or "kchart") sharing the trunk, initialized from the B97
        CDF heads (parameter shapes are template-independent; buffers are the template's own).  ``shell_plan``
        (b97 template only): the J grid's own shell-subset plan (scripts/qm9_cs_grid_plans.py; None = B97's)."""
        if shell_plan is not None and template != "b97":
            raise ValueError("shell-subset plans refine the 146-point b97 template only")
        source = {"b97": self.b97_source, "kchart": self.k_chart}[template]
        anchor, _ = source.prepare(self._anchor(self.manifest, self.species))
        master = HubSpokeGridController(anchor, self.grid_config, backbone=self.master.backbone).to(self.device)
        master.load_state_dict({n: v for n, v in self.master.named_parameters()}, strict=False)
        self.j_grid_template = template
        self.j_shell_plan = None if shell_plan is None else parse_shell_plan(shell_plan)
        self._j_clones.clear()
        return master

    def attach_j_grid(self, path):
        """Load a learned J grid (train_qm9_j_grid.py best.pt): CDF heads only, the backbone is the shared trunk."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        state = checkpoint["j_master"]
        if any(name.startswith("backbone.") for name in state):
            raise ValueError("a J grid checkpoint holds the CDF heads only")
        # a J-grid run's args, or a joint stage-1 checkpoint's j_grid entry (train_tm_cs.py with component j)
        args = checkpoint.get("j_grid") or checkpoint.get("args", {})
        master = self.new_j_grid_master(args.get("template", "b97"), args.get("shell_plan"))
        result = master.load_state_dict(state, strict=False)
        parameters = {n for n, _ in master.named_parameters() if not n.startswith("backbone.")}
        if parameters & set(result.missing_keys):
            raise ValueError(f"J grid checkpoint is missing {sorted(parameters & set(result.missing_keys))[:4]}")
        for name, parameter in master.named_parameters():
            if not name.startswith("backbone."):       # the shared trunk keeps its own flags
                parameter.requires_grad_(False)
        self.j_grid_master = master
        return master

    def j_topology(self, row):
        """(template, z, (grid module, None)) of the learned J grid for this composition (B97 or K-chart rule)."""
        plan = self.j_shell_plan
        if self.j_grid_template == "b97" and (plan is None or plan == self.b97_shell_plan):
            return self.topology(row)
        from contextlib import nullcontext
        from scripts.qm9_b97_tiled import fast_composition_templates
        source = self.b97_source if self.j_grid_template == "b97" else self.k_chart
        with fast_composition_templates() if self.b97_execution is not None else nullcontext():
            chart, z = source.prepare(row)
        numbers = tuple(int(v) for v in row["numbers"])
        entry = self._j_clones.get(numbers)
        if entry is None:
            controller = HubSpokeGridController(chart, self.grid_config, backbone=self.master.backbone).to(self.device)
            entry = (make_b97(controller, chart, () if plan is None else plan).to(self.device), None)
            self._j_clones[numbers] = entry
            if len(self._j_clones) > 8:
                self._j_clones.popitem(last=False)
        else:
            self._j_clones.move_to_end(numbers)
        return chart, z, entry

    def j_tiled(self, row, positions, shared, *, live=True):
        """Tiled learned J grid (the cell J's points), or None when the cell J reads the B97 points."""
        if self.j_grid_master is None:
            return None
        from scripts.qm9_b97_tiled import TiledOptions, tiled_b97_grid
        proxy = SimpleNamespace(topology=self.j_topology, master=self.j_grid_master)
        return tiled_b97_grid(proxy, row, positions, shared, self.j_execution or self.b97_execution or TiledOptions(),
                              live=live)

    def b97_grid(self, row, positions, shared):
        """Live prepared B97 grid (positions differentiable), shared by B97, ML-J and cell J at runtime.
        With tiled execution this is a TiledB97Grid (point quantities + tiled AO execution)."""
        if self.b97_execution is not None:
            return self.b97_tiled(row, positions, shared)
        from scripts.qm9_cs_ml_j import _GridPreparation
        _, _, (b97, _) = self.topology(row)
        params = {"grid.controller." + n: v for n, v in self.master.named_parameters() if not n.startswith("backbone.")}
        return functional_call(_GridPreparation(b97.grid), params, (positions, shared[0]), strict=False)

    def b97_energy_from_grid(self, row, density, prepared):
        """Full-integrand B97 energy on a prepared grid (b97_mode == "full")."""
        if self.b97_mode != "full":
            raise ValueError("a shared prepared grid is only valid for the full B97 integrand")
        if hasattr(prepared, "point_features"):          # TiledB97Grid
            return prepared.energy(density)
        _, _, (b97, _) = self.topology(row)
        b97.grid.set_reference_center_densities(None, None)
        return b97.grid.xc_energies_from_prepared_batch(density[None] * 0.5, density[None] * 0.5, prepared).sum()

    def b97_small_core(self, row, positions, shared):
        """Prepared small grid plus the per-point core taper f(r) = sum_A c_A(|r-R_A|)."""
        from torch.nn.utils.stateless import _reparametrize_module
        template, z, (b97, _) = self.topology(row)
        params = {"grid.controller." + n: p for n, p in self.master.named_parameters()}
        with _reparametrize_module(b97, params):
            prepared = b97.grid.prepare_density_batch(
                positions[None], detach_geometry=False, evaluate_ao=True,
                precomputed_controller_features=shared[0])
        coords = prepared.coordinates.reshape(-1, 3).to(positions)
        taper = self.core_grid.taper(coords, positions, z)
        return b97.grid, prepared, taper, template, z

    def b97_core(self, row, positions, density, reference, shared, *, create_graph):
        """Core-localized H2: E = sum_A int_core f_A lin + Q_small[e - f lin]."""
        from dataclasses import replace
        grid, prepared, taper, template, z = self.b97_small_core(row, positions, shared)
        grid.set_reference_center_densities(None, None)
        physical = grid.xc_energies_from_prepared_batch(density[None] * 0.5, density[None] * 0.5, prepared).sum()
        weighted = replace(prepared, grid_weights=prepared.grid_weights * taper.to(prepared.grid_weights)[None],
                           atomic_grid_weights=prepared.atomic_grid_weights * taper.to(
                               prepared.atomic_grid_weights).reshape_as(prepared.atomic_grid_weights))
        half = (0.5 * reference).to(positions)
        previous = grid.set_reference_center_densities(half, half)
        try:
            # (e - e0 - lin) weighted by f, so  e*f - remainder_f = f*(e0 + lin).
            remainder_f = grid.xc_energies_from_prepared_batch(density[None] * 0.5, density[None] * 0.5, weighted).sum()
        finally:
            grid.set_reference_center_densities(*previous)
        grid.set_reference_center_densities(None, None)
        physical_f = grid.xc_energies_from_prepared_batch(density[None] * 0.5, density[None] * 0.5, weighted).sum()
        small = physical - physical_f + remainder_f
        core = self.core_grid.energy(template.basis, positions, z, density, reference)
        energy = small + core
        operator, = torch.autograd.grad(energy, density, create_graph=create_graph, retain_graph=True)
        return energy, operator

    def k(self, row, positions, density, reference, overlap, ip_s, ao_owner, shared):
        """THC deformation exchange energy and its analytic P derivative."""
        context = self.k_context(row, positions, overlap, ip_s, ao_owner, shared)
        delta = ((density - reference) * 0.5)
        delta = delta.to(self.k_execution.dtype) if self.k_execution is not None else delta.float()
        spin_energy, k_operator = context._single_operator_energy(delta, operator=True)
        return 2.0 * spin_energy, k_operator

    def k_points(self, row, positions, overlap, ip_s, ao_owner, shared, *, detach_parameters=False):
        """Live K chart: points, normalised AO chart (uncut), product-Gram dual weights.

        Shared by the THC exchange and the Gaussian-cell Hartree, which see the same
        points and the same overlap-metric duals.  detach_parameters keeps every
        coordinate derivative but no K-CDF parameter gradient (a reader, not a trainer).
        """
        features = shared[0]
        template, z, (_, k) = self.topology(row)
        parameters = {n: (v.detach() if detach_parameters else v) for n, v in self.k_master.named_parameters()}
        evaluation = functional_call(
            k, parameters,
            (positions.float(), z, [value[0] for value in features]), strict=False)
        coords = evaluation.coordinates.double()
        weights = evaluation.raw_weights.double() * becke_partition_weights_radius(
            coords, positions, evaluation.point_owners, template.a_matrix.double(),
            cutoff_bohr=self.config["becke_cutoff_ang"] / BOHR_ANG)
        ao = eval_ao_values(template.basis, positions, coords).float()
        norm = ao.square().sum(-1).clamp_min(1e-24)
        chart = ao / norm.sqrt()[:, None]
        owner = torch.as_tensor(ao_owner, device=self.device, dtype=torch.long)
        live_s = overlap_of_positions(positions[None], overlap[None], ip_s[None], owner, len(z))[0]
        if self.k_weight_mode == "quadrature":
            # the chart's quadrature weights: exactly the Richardson map's initial iterate, no overlap fit
            dual = weights.float() * norm
        elif self.k_gram_iterations > 0:
            dual, _ = fixed_residual_overlap_moment_weights(
                chart, live_s.float(), evaluation.point_owners, iterations=self.k_gram_iterations,
                ridge=self.config["overlap_ridge"], initial_weights=weights.float() * norm)
        else:
            # Converged limit of the Richardson map: solve M a = b exactly, with
            # M = (C C^T)o(C C^T) + ridge I and b_p = c_p^T S c_p (dense, FP64).
            c64 = chart.double()
            gram = c64 @ c64.mT
            system = gram.square() + self.config["overlap_ridge"] * torch.eye(
                gram.shape[0], dtype=gram.dtype, device=gram.device)
            right = torch.einsum("pi,ij,pj->p", c64, live_s.double(), c64)
            dual = torch.linalg.solve(system, right).float()
        return SimpleNamespace(evaluation=evaluation, coordinates=evaluation.coordinates, chart=chart,
                               dual=dual, raw_weights=evaluation.raw_weights, live_overlap=live_s)

    @staticmethod
    def k_overlap_residual(points_, *, floor=1.0e-6, cut=None):
        """Residual of the K chart's overlap fit in the orthonormalised AO basis (no labels, no orbitals).

        The dual weights a_p fit S ~ sum_p a_p c_p c_p^T (c_p: the normalised chart row).  With X^T S X = 1 the
        matrix X^T (sum_p a_p c_p c_p^T - S) X is the error with which the points and weights reproduce the
        orthonormality of every orthonormal orbital set spanning the basis; its Frobenius norm is the same for
        all such sets.  Returns the mean squared element.  X is a constant of the geometry; the gradient reaches
        the points and weights only.

        ``cut`` None: X = S^-1/2 with the overlap eigenvalues clamped at ``floor`` (the full basis).  ``cut`` > 0:
        the overlap eigenvectors below ``cut`` are left out (X = U s^-1/2 on the others), for models whose runtime
        removes them as linearly dependent."""
        chart, dual = points_.chart.double(), points_.dual.double()
        with torch.no_grad():
            overlap = points_.live_overlap.double()
            values, vectors = torch.linalg.eigh(overlap)
            if cut is None:
                x = (vectors * values.clamp_min(floor).rsqrt()) @ vectors.mT
            else:
                keep = values >= float(cut)
                x = vectors[:, keep] * values[keep].rsqrt()
            target = x.mT @ overlap @ x
        local = chart @ x
        return (local.mT @ (local * dual[:, None]) - target).square().mean()

    def seed_k_heads_from_b97(self):
        """Copy the B97 grid's CDF-head parameters into the K chart's source controller (the same direct-CDF head
        architecture; the K chart's own 12/5 x 50 template buffers and its 6-shell resampling are kept).  The B97
        heads place a plain-weight volume quadrature (they integrate the density and the semilocal energy with their
        own weights), the K heads were trained against the overlap duals: a starting point for K with quadrature
        weights.  Returns the number of tensors copied."""
        target = dict(self.k_master.portable.source_controller.named_parameters())
        copied = 0
        with torch.no_grad():
            for name, value in self.master.named_parameters():
                if name.startswith(("backbone.", "spherical_density_head.")):
                    continue
                if target[name].shape != value.shape:
                    raise ValueError(f"B97 / K head parameter {name} shapes differ")
                target[name].copy_(value)
                copied += 1
        self.clones.clear()
        return copied

    @property
    def k_weight_mode(self):
        """The K point weights in effect: MLES_K_WEIGHTS (dual | quadrature) if set, else the model's k_weights."""
        override = os.environ.get("MLES_K_WEIGHTS", "").strip().lower()
        return _check_k_weights(override) if override else self.k_weights

    def _identity_dualizer(self):
        """True for a frozen core whose couplings and environment output are exactly zero (T = I)."""
        parameters = list(self.core.parameters())
        if any(p.requires_grad for p in parameters):
            return False
        key = tuple((p.data_ptr(), p._version) for p in parameters)
        cached = getattr(self, "_identity_cache", None)
        if cached is None or cached[0] != key:
            last = self.core.environment_network[-1]
            zero = all(int(t.count_nonzero()) == 0 for t in (self.core.radial_couplings, last.weight, last.bias))
            self._identity_cache = (key, zero)
        return self._identity_cache[1]

    @property
    def accepts_local_overlap(self):
        return self.k_execution is not None

    def set_k_execution(self, mode="dense", options=None):
        """'dense' (AtomLocalDualTHCContext) or 'linear' (scripts/qm9_k_thc_linear.py, T = I only)."""
        if mode == "dense":
            self.k_execution = None
        elif mode == "linear":
            from scripts.qm9_k_thc_linear import LinearKOptions
            if self.adapter is not None or not self._identity_dualizer():
                raise ValueError("the linear THC K implements the accepted T = I scheme only")
            self.k_execution = options if options is not None else LinearKOptions()
        else:
            raise ValueError("K execution must be 'dense' or 'linear'")

    def _linear_k_context(self, row, positions, overlap, ip_s, ao_owner, shared):
        from scripts.qm9_k_thc_linear import DenseLiveOverlap, linear_k_context, live_overlap_provider
        options = self.k_execution
        if hasattr(ip_s, "overlap_of_positions"):          # block-sparse LocalOverlap
            provider = DenseLiveOverlap(ip_s.overlap_of_positions(positions, overlap), dtype=options.dtype)
        else:
            provider = live_overlap_provider(self, positions, overlap, ip_s, ao_owner, len(row["numbers"]),
                                             dtype=options.dtype)
        return linear_k_context(self, row, positions, provider, shared, options=options)

    def k_context(self, row, positions, overlap, ip_s, ao_owner, shared):
        """Geometry-only THC context (chart, dual weights, dualized pair blocks).

        Depends on positions and parameters only, never on the density: an SCF
        builds it once per geometry and re-contracts only the deformation density.
        """
        if self.k_execution is not None:
            return self._linear_k_context(row, positions, overlap, ip_s, ao_owner, shared)
        features = shared[0]
        _, z, _ = self.topology(row)
        points_ = self.k_points(row, positions, overlap, ip_s, ao_owner, shared)
        self._k_points_last = points_       # the chart of this context (k_overlap_residual reads it)
        evaluation, chart, dual = points_.evaluation, points_.chart, points_.dual
        owner = torch.as_tensor(ao_owner, device=self.device, dtype=torch.long)
        atoms, points = len(z), self.k_angular * self.k_shells
        chart = chart.reshape(atoms, points, -1)
        distance = (positions[:, None] - positions.index_select(0, owner)[None]).norm(dim=-1)
        chart = chart * _c2_cutoff(
            distance.float(), self.config["thc_chart_cutoff_angstrom"] / BOHR_ANG,
            self.config["thc_chart_onset_fraction"])[:, None, :]
        coords = evaluation.coordinates.reshape(atoms, points, 3)
        identity = self.adapter is None and self._identity_dualizer()
        if not identity:
            left, right = self.core.modes(z, coords, positions.float())
        pairs = torch.triu_indices(atoms, atoms, device=self.device)
        distances = (positions[pairs[0]] - positions[pairs[1]]).norm(dim=-1)
        cutoff = self.config["thc_pair_cutoff_angstrom"] / BOHR_ANG
        retained = distances < cutoff
        pairs = pairs[:, retained]
        taper = _c2_cutoff(distances[retained], cutoff, self.config["thc_pair_onset_fraction"]).float()
        base = _analytic_blocks(coords, evaluation.raw_weights.reshape(atoms, points),
                                pairs, self.config["width_scale"])
        dual = dual.reshape(atoms, points)
        if identity:   # T = I: the low-rank update is exactly zero, only the dual weights remain
            blocks = dual[pairs[0]][:, :, None] * base * dual[pairs[1]][:, None, :]
        else:
            blocks = apply_low_rank_dualization(base, pairs[0], pairs[1], left, right, dual)
        return AtomLocalDualTHCContext(chart, blocks * taper[:, None, None], pairs[0], pairs[1],
                                       high_precision_energy_reduction=True)

    def contract(self):
        return dict(
            schema="qm9-cold-component-boundary-v1",
            b97=dict(angular=self.b97_angular, lab_frame=self.lab_frame, mode=self.b97_mode,
                     **({} if not self.b97_shell_plan else dict(shell_plan=plan_name(self.b97_shell_plan))),
                     **({} if self.radial_shells == (12, 5) else dict(radial_shells=self.radial_shells)),
                     core=None if self.core_grid is None else self.core_grid.contract(),
                     integrand={"remainder": "remainder at neutral P0; exact affine reference external",
                                "full": "full semilocal integrand on the small grid",
                                "core": "core-localized H2: exact P0-linearization inside nuclear cores on a "
                                        "fixed radial core grid; small grid integrates e - f*lin"}[self.b97_mode]),
            k=dict(radial_shells=self.k_shells, angular=self.k_angular,
                   product_gram_iterations=self.k_gram_iterations, core="analytic-kernel cold init",
                   pair_adapter=self.adapter is not None,
                   **({} if self.k_weights == "dual" else dict(weights=self.k_weights))),
            grid_config=asdict(self.grid_config), backbone_options=self.backbone_options,
            initialization="cold: random trunk, zero CDF heads (Treutler M4), analytic K core",
            **({"elements": self._element_contract()} if self._element_contract() else {}),
        )


def _call_detached(module, parameters, positions, numbers):
    """module.hub_features_and_edges_batch with parameter tensors replaced by detached copies.

    The Equiformer block checkpoints are off for this call: a checkpointed block recomputes its forward in the
    backward, after the reparametrization has ended, i.e. with the trainable parameters, whose autograd graph saves
    other tensors than the detached forward did, and the backward then unpacks mismatched tensors (train_qm9_cs
    --components jgrid under NAO_EQUIFORMER_CHECKPOINT_BLOCKS=1: "Expected size for first two dimensions of batch2
    tensor to be: [49, 64] but got: [27, 384]").  The same values; the call keeps its tape."""
    from torch.nn.utils.stateless import _reparametrize_module
    planned = [(m, m.gradient_checkpointing_block_list) for m in module.modules()
               if isinstance(getattr(m, "gradient_checkpointing_block_list", None), list)]
    for m, plan in planned:
        m.gradient_checkpointing_block_list = [0] * len(plan)
    try:
        with _reparametrize_module(module, parameters):
            return module.hub_features_and_edges_batch(positions, numbers)
    finally:
        for m, plan in planned:
            m.gradient_checkpointing_block_list = plan


class ColdJ:
    """Cold ML-J readout (exact affine J0 external) on the shared trunk and B97 grid.

    By default its parameter gradient does not reach the B97 radial CDF: J uses
    the B97 grid as a measure but may not move the B97 quadrature.  Coordinate
    derivatives through the grid stay live, and the shared trunk is trained.
    """

    def __init__(self, boundary, free_atoms, *, grid_gradients=False, overrides=None, own_trunk=False):
        from dataclasses import replace
        from model.learned_hartree.density_space_operator import DensitySpaceLearnedHartree
        from scripts.qm9_cs_ml_j import NativeQM9J
        self.inner = NativeQM9J(boundary, free_atoms)
        self.trunk = None
        if own_trunk:
            # A J-only geometry encoder: J adapts its features without moving the
            # B97/K trunk.  The B97 grid (placed by the shared trunk) is still the measure.
            self.trunk = EquiformerV3HubAdapter(
                source_root=ROOT / "third_party/equiformer_v3", **boundary.backbone_options,
            ).to(device=boundary.device, dtype=torch.float32)
        if overrides or own_trunk:
            # Readout configuration experiments (e.g. analytic Coulomb baselines, rank).
            self.inner.config = replace(self.inner.config, **overrides)
            self.inner.master = DensitySpaceLearnedHartree(
                self.trunk if own_trunk else boundary.trunk, torch.tensor([1, 6, 7, 8, 9]),
                self.inner.config, free_atom_reference=self.inner.free_atoms).to(boundary.device)
            self.inner.master.backbone = boundary.trunk if not own_trunk else self.trunk
            self.inner.cache.clear()
        self.overrides = dict(overrides or {})
        boundary.trunk.train().requires_grad_(True)       # NativeQM9J freezes it
        self.boundary, self.grid_gradients = boundary, bool(grid_gradients)
        self.readout = self.inner.master

    @property
    def scales(self):
        return self.inner.scales

    @scales.setter
    def scales(self, value):
        self.inner.scales = value

    def parameters(self):
        return self.inner.parameters()

    def _prepare(self, row, positions, shared):
        from scripts.qm9_cs_ml_j import _GridPreparation
        features, edges = shared
        _t, z, (b97, _k) = self.boundary.topology(row)
        if self.boundary.b97_execution is not None:
            from scripts.qm9_b97_tiled import tiled_b97_grid
            prepared = tiled_b97_grid(self.boundary, row, positions, shared, self.boundary.b97_execution,
                                      detach_parameters=not self.grid_gradients)
        else:
            params = {"grid.controller." + n: (p if self.grid_gradients else p.detach())
                      for n, p in self.boundary.master.named_parameters() if not n.startswith("backbone.")}
            prepared = functional_call(_GridPreparation(b97.grid), params, (positions, features), strict=False)
        if self.trunk is not None:
            # Readout geometry features come from J's own encoder (live in R and its parameters).
            features, edges = self.trunk.hub_features_and_edges_batch(positions.float()[None], z)
        return prepared, self.inner._clone(row["numbers"]), features, edges

    def geometry(self, row, positions, shared, prepared=None):
        """(B97 grid, clone, readout features, edges) for energy(); a supplied prepared B97 grid
        (same points, live geometry) is reused instead of being re-collocated."""
        if prepared is None:
            return self._prepare(row, positions, shared)
        features, edges = shared
        _t, z, _ = self.boundary.topology(row)
        if self.trunk is not None:
            features, edges = self.trunk.hub_features_and_edges_batch(positions.float()[None], z)
        return prepared, self.inner._clone(row["numbers"]), features, edges

    def raw_features(self, row, positions, density, reference, shared):
        prepared, clone, _f, _e = self._prepare(row, positions, shared)
        if hasattr(prepared, "point_features"):          # TiledB97Grid
            delta = prepared.point_features((density - reference).double()).float()[None]
            return clone.pool(delta, prepared.prepared)[0]
        ao = prepared.ao.float()
        delta = torch.einsum("bpi,ij,bpj->bp", ao, (density - reference).float(), ao)
        return clone.pool(delta, prepared)[0]

    def energy(self, row, positions, density, reference, shared, geometry=None):
        if self.inner.scales is None:
            raise ValueError("J requires training-only all-species calibration")
        prepared, clone, features, edges = geometry if geometry is not None else self._prepare(row, positions, shared)
        if hasattr(prepared, "point_features"):          # TiledB97Grid: tiled point densities, AO-free batch
            rows = prepared.point_features([density.double(), reference.double().to(density.device)])
            rho, rho0 = rows[0].float()[None], rows[1].float()[None]
            prepared = prepared.prepared
        else:
            ao = prepared.ao.float()
            rho = torch.einsum("bpi,ij,bpj->bp", ao, density.float(), ao)
            rho0 = torch.einsum("bpi,ij,bpj->bp", ao, reference.float(), ao)
        result = functional_call(clone, self.inner.parameters(), (rho, prepared), dict(
            reference_density=rho0, total_electron_count=rho.new_tensor([sum(row["numbers"]) - int(row.get("charge", 0))]),
            compute_potential=False, create_potential_graph=False,
            precomputed_features=features, precomputed_edge_scalars=edges), strict=False)
        return result.energy.sum()


class CoreReferenceGrid:
    """Fixed spherical core grids for the core-localized H2 reference (no learned parameters).

    Inside a smooth sphere c_A(r) (1 below r_in = r_c/2, C2 taper to 0 at r_c) the
    first-order expansion lin = e(rho0) + e'(rho0).(rho-rho0) of the wB97X-D
    semilocal energy density around the free-atom density is integrated on a
    radial-heavy grid; spheres never overlap for covalent bond lengths.
    """

    def __init__(self, radius_heavy=0.7, radius_h=0.35, radial=32, angular=50, radial_h=16, angular_h=26):
        from pyscf.dft import LebedevGrid
        self.radius = {1: float(radius_h)}
        self.default_radius = float(radius_heavy)
        self.spec = {1: (int(radial_h), int(angular_h))}
        self.default_spec = (int(radial), int(angular))
        self._lebedev = {n: torch.as_tensor(LebedevGrid.MakeAngularGrid(n), dtype=torch.float64)
                         for n in {int(angular), int(angular_h)}}

    def contract(self):
        return dict(radius_heavy=self.default_radius, radius_h=self.radius[1],
                    heavy_grid=self.default_spec, h_grid=self.spec[1], taper="C2, 1 below r_c/2")

    def _rc(self, z):
        return self.radius.get(int(z), self.default_radius)

    @staticmethod
    def _c2(d, rc):
        rin = 0.5 * rc
        x = ((d - rin) / (rc - rin)).clamp(0.0, 1.0)
        return 1.0 - x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)

    def taper(self, coords, positions, z):
        total = coords.new_zeros(coords.shape[0])
        for a in range(len(z)):
            rc = self._rc(int(z[a]))
            d = (coords - positions[a]).norm(dim=-1)
            total = total + self._c2(d, rc)
        return total

    def points(self, positions, z):
        """Core points/weights/owner; radial r = r_c t^3 with Gauss-Legendre t, Lebedev angles."""
        xs, ws, owners = [], [], []
        for a in range(len(z)):
            nr, na = self.spec.get(int(z[a]), self.default_spec)
            rc = self._rc(int(z[a]))
            t, wt = np.polynomial.legendre.leggauss(nr)
            t = 0.5 * (t + 1.0); wt = 0.5 * wt
            r = torch.as_tensor(rc * t ** 3, device=positions.device, dtype=torch.float64)
            dr = torch.as_tensor(3.0 * rc * t ** 2 * wt, device=positions.device, dtype=torch.float64)
            ang = self._lebedev[na].to(positions.device)
            direction, wa = ang[:, :3], ang[:, 3]
            radial_w = 4.0 * np.pi * r * r * dr * self._c2(r, rc)
            xs.append(positions[a][None, None, :] + r[:, None, None] * direction[None])
            ws.append((radial_w[:, None] * wa[None]).reshape(-1))
            owners.append(torch.full((nr * na,), a, device=positions.device, dtype=torch.long))
            xs[-1] = xs[-1].reshape(-1, 3)
        return torch.cat(xs), torch.cat(ws), torch.cat(owners)

    def energy(self, basis, positions, z, density, reference):
        from model.grids.ao import eval_ao_and_grad
        from model.xc.wb97xd_torch import wb97xd_energy_density
        coords, weights, _ = self.points(positions.double(), z)
        ao, grad = eval_ao_and_grad(basis, positions.double(), coords)
        ao, grad = ao.double(), grad.double()

        def features(p):
            prod = ao @ p.double()
            rho = (prod * ao).sum(-1)
            g = 2.0 * torch.einsum("gk,xgk->xg", prod, grad)
            return rho, g

        rho0, g0 = features(reference)
        drho, dg = features(density - reference)

        def e(rho, g):
            return wb97xd_energy_density(rho.clamp_min(1e-30), (g * g).sum(0))

        value, linear = torch.func.jvp(e, (rho0, g0), (drho, dg))
        return ((value + linear) * weights).sum()
