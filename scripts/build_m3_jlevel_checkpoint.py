#!/usr/bin/env python3
"""Merged runtime checkpoint of the transition-metal model: a base checkpoint with its learned-J-grid heads
(``j_master``) replaced by those of a J-loss fine-tune (scripts/train_tm_cs.py with component j only: trunk, B97 and
K heads frozen, so the fine-tune's ``model`` state must equal the base's, which is checked).  Everything else (model
state, args, contract, validation list, J-grid rule) is the base's, without optimizer state; ``j_heads`` records the
source run.  The base (step 6,000 of the joint training run) is checked against --base-sha256.

Usage: build_m3_jlevel_checkpoint.py <fine-tune checkpoint> --base <run>/last.pt --base-sha256 <hash> \
           --output m3_joint_jlevel_w3.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        elif torch.is_tensor(v):
            out[prefix + k] = v
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("finetune", type=Path)
    p.add_argument("--base", type=Path, required=True, help="the base checkpoint")
    p.add_argument("--base-sha256", required=True, help="expected sha256 of --base")
    p.add_argument("--note", default="")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    base_path = a.base
    if not base_path.is_file():
        raise SystemExit(f"base checkpoint {base_path} not found")
    base_sha = sha256(base_path)
    expected, base_name = a.base_sha256, base_path.name
    if base_sha != expected:
        raise SystemExit(f"{base_path}: sha256 {base_sha} is not {base_name}'s {expected}")
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    tune = torch.load(a.finetune, map_location="cpu", weights_only=False)
    fb, ft = flat(base["model"]), flat(tune["model"])
    if set(fb) != set(ft) or any(not torch.equal(fb[k], ft[k]) for k in fb):
        raise SystemExit("the fine-tune's model state differs from the base's: not a J-heads-only fine-tune")
    jb, jt = flat(base["j_master"]), flat(tune["j_master"])
    if set(jb) != set(jt):
        raise SystemExit("J-grid head sets differ")
    if base.get("j_grid") != tune.get("j_grid"):
        raise SystemExit(f"J-grid rules differ: {base.get('j_grid')} vs {tune.get('j_grid')}")
    args = tune.get("args", {})
    merged = dict(base)
    merged.pop("optimizer", None)
    merged["j_master"] = tune["j_master"]
    merged["j_heads"] = dict(
        source=str(a.finetune), source_sha256=sha256(a.finetune), source_step=int(tune.get("step", -1)),
        base=base_name, base_sha256=base_sha, changed_tensors=sum(not torch.equal(jb[k], jt[k]) for k in jb),
        loss={k: str(args.get(k)) for k in ("j_level_weight", "j_level_mha", "j_level_set", "j_window_ev",
                                             "j_dp_weight", "j_dp_scale_mha", "j_force_weight", "lr_jgrid",
                                             "steps", "warmup", "cosine", "init_registry", "init_sha256")
              if k in args},
        note=a.note)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, a.output)
    print(json.dumps(dict(output=str(a.output), sha256=sha256(a.output), **merged["j_heads"]), indent=1))


if __name__ == "__main__":
    main()
