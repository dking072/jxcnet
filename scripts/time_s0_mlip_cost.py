#!/usr/bin/env python3
"""Wall time of one ground-state (S0) energy + force evaluation: the organic JXCNet model against two machine-learned
interatomic potentials, on the frames of Fig. 1c (test-suite/controls/timing_organic/inputs: s1_frames_upto76.json,
s1_frames_large.json, s1_frames_droplets.json; 10-802 atoms).  One engine per process.

Engines:
  jxcnet      an organic JXCNet checkpoint (M1; settings of scripts/runtime_model.py) on the production runtime: the
              geometry context, the SCF from the free-atom guess (tolerance 5e-7, the runtime's solver and near-null
              treatment) and the analytic S0 force (the S0 Lagrangian of scripts/qm9_cs_excited_force.py: no TDA
              roots, the SCF caches released before the force pass as in an MD step).  --warm-repeat n adds n calls
              per frame whose SCF starts from the converged density of the same frame (an MD-like warm start),
              recorded separately from the cold calls.
  equiformer  an EquiformerV3 interatomic potential with the architecture of the JXCNet trunk: the checkpoint's
              trunk options (contract.backbone_options: 4 layers, l_max 6, m_max 2, 64 channels per degree, 10 A
              cutoff, 48 radial functions, 4 heads) built by model.pbe_operator.hub_spoke_grid.EquiformerV3HubAdapter
              (the class of the JXCNet trunk) with random weights (--seed), plus the official EquiformerV3 energy head
              (its ScalarFeedForwardNetwork on the l = 0 features after the final norm) per atom, summed over atoms;
              forces -dE/dR by autograd.  The checkpoint's runtime settings are applied first, so the trunk runs as in
              the JXCNet runtime: FP32 weights and activations, torch.compile of the edge geometry, the embedding and
              the transformer blocks (MLES_TRUNK_COMPILE), block tapes below NAO_EQUIFORMER_CHECKPOINT_MIN_NODES atoms
              and target-chunked checkpointed blocks (NAO_EQUIFORMER_TARGET_CHUNK_NODES) above, frozen weights.
              A potential needs no memory for an SCF, so the timing keeps the block tapes at
              every size (NAO_EQUIFORMER_CHECKPOINT_MIN_NODES=1000000: no recomputation in the backward).
  mace        MACE-POLAR-1 (scripts.mace_load.load_polar; --model polar-1-s / -m / -l) through mace-torch's
              MACECalculator (model_type PolarMACE, --dtype float32 as in the water MD runs), neutral singlet, no
              external field.  The whole calculator call is timed (neighbour list, GPU evaluation, results on the
              host).  Needs the MACE environment (e3nn 0.4.4; scripts/mace_load.py).

Protocol (that of Fig. 1c): frames in file order, one process; per atom count one untimed warm-up call (compilation,
composition tables), then --repeat timed calls (--large-repeat from --large-atoms atoms on), each between device
synchronizations; per frame the minimum and the median, the peak allocated GPU memory of each call, the energy of
each call and the force of the first timed call.

Usage (repository root; the jxcnet and equiformer engines after `source test-suite/common/env.sh`):
  python -m scripts.time_s0_mlip_cost jxcnet $M1_CKPT FRAMES.json [...] --output jxcnet.json --repeat 3 \\
      --large-atoms 300 --large-repeat 2 --warm-repeat 2
  python -m scripts.time_s0_mlip_cost equiformer $M1_CKPT FRAMES.json [...] --output equiformer.json --repeat 3
  python -m scripts.time_s0_mlip_cost mace FRAMES.json [...] --model polar-1-l --output mace_l.json --repeat 3
  python -m scripts.time_s0_mlip_cost summarize jxcnet.json equiformer.json mace_l.json
--tags a,b runs the frames whose tag contains one of the substrings; --device cpu for code-path checks only.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BOHR_ANG = 0.529177210903
GIB = 2 ** 30


def _gpu4pyscf_first():
    """GPU4PySCF before torch (shared cuSOLVER), as scripts/profile_m1_frames.py."""
    try:
        from gpu4pyscf import dft as _gpu  # noqa: F401
    except ImportError:
        import torch  # noqa: F401
        try:
            from gpu4pyscf import dft as _gpu  # noqa: F401,F811
        except ImportError:
            pass


class Device:
    """Synchronization and peak-memory helpers that are no-ops on the CPU."""

    def __init__(self, name):
        import torch
        self.torch, self.device = torch, torch.device(name)
        self.cuda = self.device.type == "cuda"

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize(self.device)

    def reset_peak(self):
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def peak_gib(self):
        return round(self.torch.cuda.max_memory_allocated(self.device) / GIB, 3) if self.cuda else None

    def release(self):
        gc.collect()
        if self.cuda:
            self.torch.cuda.empty_cache()

    def header(self):
        torch = self.torch
        if not self.cuda:
            return dict(gpu=None, gpu_total_gib=None, cpu=platform.processor() or platform.machine())
        props = torch.cuda.get_device_properties(self.device)
        return dict(gpu=props.name, gpu_total_gib=round(props.total_memory / GIB, 2))


# ---------------------------------------------------------------------------------------------------- engines
class JXCNetS0:
    """S0 energy + analytic force of an organic JXCNet checkpoint on the production runtime (scripts/nonadiabatic_ktsh
    ModelEngine without the TDA solve)."""

    energy_unit, force_unit = "Ha", "Ha/bohr"

    def __init__(self, checkpoint, dev):
        import torch
        from scripts.runtime_model import load_runtime_model
        self.torch, self.dev = torch, dev
        self.model, self.settings, self.options = load_runtime_model(checkpoint, device=str(dev.device))
        self.last_density, self.last_timing = None, {}
        self.info = dict(checkpoint=str(checkpoint), solver=str(self.options.get("solver")),
                         one_electron=self.options.get("one_electron"), k0_mode=self.options.get("k0_mode"),
                         scf_tolerance=5e-7)

    def __call__(self, numbers, positions_ang, guess=None, keep_density=False):
        # the runtime's frame policy: Python's cyclic collector paused during the frame (MLES_FRAME_GC=0 keeps it on)
        if os.environ.get("MLES_FRAME_GC", "1") == "0" or not gc.isenabled():
            return self._call(numbers, positions_ang, guess, keep_density)
        gc.disable()
        try:
            return self._call(numbers, positions_ang, guess, keep_density)
        finally:
            gc.enable()

    def _call(self, numbers, positions_ang, guess, keep_density):
        from scripts.qm9_cs_excited_force import ground_and_excited_forces
        from scripts.qm9_cs_runtime import GeometryContext, force_graph_max_atoms, lindep_mode
        from scripts.qm9_cs_tda import QM9TDA
        torch, dev = self.torch, self.dev
        dev.sync(); t0 = time.perf_counter()
        keep = os.environ.get("MLES_FORCE_GRAPH", "1") == "1" and len(numbers) <= force_graph_max_atoms()
        ctx = GeometryContext(self.model, list(numbers), positions_ang, k0_mode=self.options["k0_mode"],
                              one_electron=self.options["one_electron"], keep_force_graph=keep, charge=0)
        dev.sync(); t1 = time.perf_counter()
        scf = ctx.scf(tolerance=5e-7, solver=self.options["solver"], lindep_threshold=self.options.get("lindep"),
                      guess=guess)
        if keep_density:
            self.last_density = scf.density.detach().clone()
        dev.sync(); t2 = time.perf_counter()
        # no roots: the S0 Lagrangian (QM9TDA builds its response kernels only on use; restrict=False skips the TDA
        # near-null virtual space, which an S0 force never reads)
        tda = QM9TDA(ctx, scf, restrict=False)
        out, timing = ground_and_excited_forces(ctx, scf, tda, torch.zeros(0, 1, 1, device=ctx.device),
                                                release_caches=True)
        energy = float(out[0]["ground_energy_ha"])
        force = np.asarray(out[0]["force"], dtype=np.float64)          # Ha/bohr, total S0 force
        dev.sync(); t3 = time.perf_counter()
        self.last_timing = dict(context_s=round(t1 - t0, 4), scf_s=round(t2 - t1, 4), force_s=round(t3 - t2, 4),
                                nao=int(ctx.mol.nao), fock_builds=int(ctx.timings.get("fock_builds", 0)),
                                lindep_mode=lindep_mode(),
                                lindep=ctx.timings.get("lindep_threshold"),
                                lindep_removed=int(ctx.timings.get("lindep_removed", 0)),
                                smooth_tau=ctx.timings.get("smooth_tau"),
                                smooth_softened=ctx.timings.get("smooth_softened"),
                                scf_restarts=int(ctx.timings.get("smooth_restarts", 0)
                                                 + ctx.timings.get("smooth_fresh_restarts", 0)
                                                 + ctx.timings.get("lindep_restarts", 0)),
                                kept_force_graph=bool(keep), warm=guess is not None)
        del ctx, scf, tda, out
        return energy, force


class EquiformerMLIP:
    """EquiformerV3 energy + autograd force with the JXCNet trunk's class, options and execution settings."""

    energy_unit, force_unit = "arbitrary (random weights)", "arbitrary/bohr"

    def __init__(self, checkpoint, dev, seed=0):
        import torch
        from scripts.runtime_model import prepare_runtime
        self.torch, self.dev = torch, dev
        settings = prepare_runtime(checkpoint)     # the runtime's environment (trunk compile, tapes, plain linears)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        options = dict(state["contract"]["backbone_options"])
        del state
        from model.pbe_operator.hub_spoke_grid import EquiformerV3HubAdapter
        torch.manual_seed(int(seed))
        trunk = EquiformerV3HubAdapter(source_root=ROOT / "third_party/equiformer_v3", **options)
        trunk = trunk.to(device=dev.device, dtype=torch.float32)
        trunk.requires_grad_(False)                # frozen weights, as the runtime's trunk
        trunk.eval()
        self.trunk, self.readout = trunk, trunk.model.energy_block
        self.channels = int(trunk.feature_widths[0])
        heads = ("energy_block", "force_block", "stress_block")
        readout = sum(p.numel() for p in self.readout.parameters())
        other_heads = sum(p.numel() for name, p in trunk.model.named_parameters()
                          if name.split(".")[0] in heads[1:])
        total = sum(p.numel() for p in trunk.parameters())
        self.info = dict(checkpoint=str(checkpoint), backbone_options=options, seed=int(seed),
                         trunk_parameters=int(total - readout - other_heads), readout_parameters=int(readout),
                         unused_head_parameters=int(other_heads),
                         readout="official EquiformerV3 energy_block (ScalarFeedForwardNetwork "
                                 f"{self.channels}->{int(self.readout.num_hidden_channels)}->1) on the l=0 features, "
                                 "summed over atoms",
                         dtype=str(next(trunk.parameters()).dtype).removeprefix("torch."),
                         trunk_compile=os.environ.get("MLES_TRUNK_COMPILE"),
                         family=settings.get("family"))
        self._z = {}
        self.last_timing = {}

    def __call__(self, numbers, positions_ang, **_):
        # block tapes where they fit; a frame that runs out of memory with them (and every larger one after it) runs
        # with the JXCNet runtime's checkpointed blocks (NAO_EQUIFORMER_CHECKPOINT_MIN_NODES, read per call)
        torch = self.torch
        try:
            out = self._call(numbers, positions_ang)
        except torch.OutOfMemoryError:
            tapes = int(os.environ.get("NAO_EQUIFORMER_CHECKPOINT_MIN_NODES", "0") or 0)
            fallback = self.info.setdefault("checkpoint_fallback_min_nodes", 129)
            if tapes <= fallback:
                raise
            self.dev.release()
            os.environ["NAO_EQUIFORMER_CHECKPOINT_MIN_NODES"] = str(fallback)
            print(f"[time_s0_mlip_cost] equiformer: out of memory with block tapes at {len(numbers)} atoms, "
                  f"checkpointed blocks from {fallback} nodes on", file=sys.stderr, flush=True)
            out = self._call(numbers, positions_ang)
        self.last_timing = dict(block_tapes=len(numbers) < int(os.environ.get("NAO_EQUIFORMER_CHECKPOINT_MIN_NODES",
                                                                              "0") or 0))
        return out

    def _call(self, numbers, positions_ang):
        torch, dev = self.torch, self.dev
        key = tuple(int(z) for z in numbers)
        z = self._z.get(key)
        if z is None:
            z = self._z[key] = torch.as_tensor(key, device=dev.device, dtype=torch.long)
        positions = torch.as_tensor(np.asarray(positions_ang) / BOHR_ANG, device=dev.device, dtype=torch.float32)
        positions.requires_grad_(True)
        with torch.enable_grad():
            # the runtime's trunk call (scripts/qm9_cs_boundary.ColdComponentBoundary.features): bohr, FP32, batch of 1
            features = self.trunk.hub_features_batch(positions[None], z)
            scalars = features[0].reshape(len(key), self.channels)
            energy = self.readout(scalars).sum()
            gradient, = torch.autograd.grad(energy, positions)
        e = float(energy.detach())
        force = (-gradient).double().cpu().numpy()
        return e, force


class MACEPolar:
    """MACE-POLAR-1 energy + forces through mace-torch's ASE calculator."""

    energy_unit, force_unit = "eV", "eV/A"

    def __init__(self, name, dev, dtype="float32"):
        import torch
        import mace
        from mace.calculators import MACECalculator
        from scripts.mace_load import POLAR_CACHE, POLAR_FILES, load_polar
        self.torch, self.dev = torch, dev
        torch_dtype = dict(float32=torch.float32, float64=torch.float64)[dtype]
        torch.set_default_dtype(torch_dtype)        # a float64 default breaks the float32 PolarMACE forward
        model = load_polar(name, device=str(dev.device), dtype=torch_dtype)
        self.calc = MACECalculator(models=[model], model_type="PolarMACE", default_dtype=dtype,
                                   device=str(dev.device))
        path = name if os.path.exists(name) else os.path.join(POLAR_CACHE, POLAR_FILES[name])
        self.info = dict(model=name, file=str(path), dtype=dtype, mace_version=getattr(mace, "__version__", None),
                         parameters=int(sum(p.numel() for p in model.parameters())),
                         r_max_angstrom=float(getattr(model, "r_max", torch.tensor(float("nan"))).item()),
                         call="MACECalculator.calculate(atoms, ['energy', 'forces'])")
        self.last_timing = {}

    def __call__(self, numbers, positions_ang, **_):
        from ase import Atoms
        from ase.calculators.calculator import all_changes
        atoms = Atoms(numbers=list(numbers), positions=np.asarray(positions_ang))
        atoms.info.update(charge=0.0, spin=1.0, external_field=[0.0, 0.0, 0.0])
        self.calc.calculate(atoms, ["energy", "forces"], all_changes)
        e = float(self.calc.results["energy"])
        force = np.asarray(self.calc.results["forces"], dtype=np.float64)
        self.last_timing = {}
        return e, force


# ---------------------------------------------------------------------------------------------------- run
def load_frames(paths, tags):
    frames = []
    for path in paths:
        for fr in json.loads(Path(path).read_text()):
            frames.append(dict(fr, source=Path(path).name))
    if tags:
        wanted = [t for t in tags.split(",") if t]
        frames = [f for f in frames if any(w == f["tag"] or w in f["tag"] for w in wanted)]
    return frames


def run_cmd(a):
    if a.engine == "jxcnet" and a.device.startswith("cuda"):
        _gpu4pyscf_first()
    dev = Device(a.device)
    torch = dev.torch
    if a.engine == "jxcnet":
        engine = JXCNetS0(a.checkpoint, dev)
    elif a.engine == "equiformer":
        engine = EquiformerMLIP(a.checkpoint, dev, seed=a.seed)
    else:
        engine = MACEPolar(a.model, dev, dtype=a.dtype)
    frames = load_frames(a.frames, a.tags)
    git = os.popen(f"git -C {ROOT} log --oneline -1 2>/dev/null").read().strip()
    header = dict(engine=a.engine, engine_info=engine.info, energy_unit=engine.energy_unit,
                  force_unit=engine.force_unit, frames=[str(p) for p in a.frames], git=git,
                  host=platform.node(), torch=torch.__version__, python=sys.version.split()[0],
                  cpu_threads=torch.get_num_threads(), **dev.header(),
                  protocol=dict(warmup="one untimed call per atom count", repeat=a.repeat,
                                large_atoms=a.large_atoms, large_repeat=a.large_repeat,
                                warm_repeat=a.warm_repeat if a.engine == "jxcnet" else 0,
                                statistic="minimum over the timed calls (median also recorded)"),
                  environment={k: v for k, v in sorted(os.environ.items())
                               if k.startswith(("MLES_", "NAO_", "PYTORCH_", "OMP_", "CUDA_VISIBLE"))},
                  rows=[])

    def save():
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(header, indent=1))
    warmed = set()
    for fr in frames:
        numbers = [int(z) for z in fr["numbers"]]
        x = np.asarray(fr["positions_ang"], dtype=np.float64)
        n = len(numbers)
        row = dict(tag=fr["tag"], source=fr["source"], atoms=n, calls=[])
        try:
            if n not in warmed:
                dev.sync(); tick = time.perf_counter()
                engine(numbers, x)
                dev.sync()
                row["warmup_s"] = round(time.perf_counter() - tick, 3)
                warmed.add(n)
            dev.release()
            repeat = a.large_repeat if n >= a.large_atoms else a.repeat
            warm = a.warm_repeat if a.engine == "jxcnet" else 0
            force0 = None
            for i in range(repeat):
                dev.reset_peak()
                print(f"[time_s0_mlip_cost] {a.engine} {row['tag']} call {i + 1}/{repeat}", file=sys.stderr,
                      flush=True)
                dev.sync(); tick = time.perf_counter()
                if a.engine == "jxcnet":
                    e, f = engine(numbers, x, keep_density=warm > 0 and i == repeat - 1)
                else:
                    e, f = engine(numbers, x)
                dev.sync(); seconds = time.perf_counter() - tick
                call = dict(seconds=round(seconds, 4), peak_gib=dev.peak_gib(), energy=e,
                            force_max=float(np.abs(f).max()), finite=bool(np.isfinite(f).all() and np.isfinite(e)),
                            **engine.last_timing)
                if force0 is None:
                    force0 = f
                else:
                    call["force_rms_vs_first"] = float(np.sqrt(np.mean((f - force0) ** 2)))
                row["calls"].append(call)
            row["force_first_call"] = np.round(force0, 8).tolist()
            for i in range(warm):          # jxcnet: SCF from the converged density of this frame
                guess = engine.last_density
                dev.reset_peak()
                print(f"[time_s0_mlip_cost] {a.engine} {row['tag']} warm-start call {i + 1}/{warm}", file=sys.stderr,
                      flush=True)
                dev.sync(); tick = time.perf_counter()
                e, f = engine(numbers, x, guess=guess)
                dev.sync(); seconds = time.perf_counter() - tick
                row.setdefault("warm_calls", []).append(dict(
                    seconds=round(seconds, 4), peak_gib=dev.peak_gib(), energy=e,
                    force_rms_vs_cold=float(np.sqrt(np.mean((f - force0) ** 2))), **engine.last_timing))
            if warm:
                engine.last_density = None
        except Exception as error:          # noqa: BLE001  (a failed frame, e.g. out of memory, is a result)
            row["error"] = f"{type(error).__name__}: {str(error)[:400]}"
            print(json.dumps(dict(tag=row["tag"], atoms=n, error=row["error"])), flush=True)
            if hasattr(engine, "last_density"):
                engine.last_density = None
            dev.release()
        secs = [c["seconds"] for c in row["calls"]]
        if secs:
            row["seconds_min"], row["seconds_median"] = min(secs), float(np.median(secs))
        if row.get("warm_calls"):
            ws = [c["seconds"] for c in row["warm_calls"]]
            row["warm_seconds_min"], row["warm_seconds_median"] = min(ws), float(np.median(ws))
        header["rows"].append(row)
        save()
        dev.release()
        if secs:
            print(json.dumps(dict(tag=row["tag"], atoms=n, seconds=secs, warm=[c["seconds"] for c in
                                                                                row.get("warm_calls", [])],
                                  peak_gib=max((c["peak_gib"] or 0) for c in row["calls"]),
                                  stages={k: row["calls"][int(np.argmin(secs))].get(k)
                                          for k in ("context_s", "scf_s", "force_s", "fock_builds")
                                          if k in row["calls"][0]})), flush=True)
    save()


def summarize_cmd(a):
    data = [json.loads(Path(p).read_text()) for p in a.files]
    names = []
    for d in data:
        name = d["engine"] + (f":{d['engine_info'].get('model')}" if d["engine"] == "mace" else "")
        names.append(name)
    tags = []
    for d in data:
        for r in d["rows"]:
            if (r["tag"], r["atoms"]) not in tags:
                tags.append((r["tag"], r["atoms"]))
    print(f"{'frame':32s} {'atoms':>5s} " + " ".join(f"{n:>18s}" for n in names))
    for tag, atoms in tags:
        cells = []
        for d in data:
            r = next((r for r in d["rows"] if r["tag"] == tag), None)
            if r is None:
                cells.append("-")
            elif "seconds_min" not in r:
                cells.append("failed")
            else:
                c = f"{r['seconds_min']:.4g}"
                if "warm_seconds_min" in r:
                    c += f" (warm {r['warm_seconds_min']:.3g})"
                cells.append(c)
        print(f"{tag:32s} {atoms:5d} " + " ".join(f"{c:>18s}" for c in cells))
    for d, name in zip(data, names):
        print(f"{name}: {d.get('gpu')} | git {d.get('git')} | {json.dumps(d['engine_info'])[:300]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="engine", required=True)
    for name in ("jxcnet", "equiformer", "mace"):
        q = sub.add_parser(name)
        if name != "mace":
            q.add_argument("checkpoint", type=Path, help="organic JXCNet checkpoint (M1), e.g. $M1_CKPT")
        q.add_argument("frames", type=Path, nargs="+", help="F4-format frame files (tag, numbers, positions_ang)")
        q.add_argument("--output", type=Path, required=True)
        q.add_argument("--tags", default="", help="comma-separated tags (or substrings) of the frames to run")
        q.add_argument("--repeat", type=int, default=3, help="timed calls per frame")
        q.add_argument("--large-atoms", type=int, default=10 ** 9, help="frames with at least this many atoms run "
                       "--large-repeat timed calls")
        q.add_argument("--large-repeat", type=int, default=2)
        q.add_argument("--device", default="cuda")
        if name == "jxcnet":
            q.add_argument("--warm-repeat", type=int, default=0, help="extra calls per frame with the SCF started "
                           "from the converged density of the same frame")
        else:
            q.set_defaults(warm_repeat=0)
        if name == "equiformer":
            q.add_argument("--seed", type=int, default=0)
        if name == "mace":
            q.add_argument("--model", default="polar-1-l", help="polar-1-s | polar-1-m | polar-1-l or a model file")
            q.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    q = sub.add_parser("summarize")
    q.add_argument("files", nargs="+")
    a = p.parse_args()
    if a.engine == "summarize":
        summarize_cmd(a)
    else:
        run_cmd(a)


if __name__ == "__main__":
    main()
