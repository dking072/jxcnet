"""Locate the runtime data files distributed with the model checkpoints (pair-RI K0 tables, free-atom banks).

A file is looked up by its basename in the directories of ``MLES_DATA_ROOTS`` (colon-separated) and in ``CKPT_DIR``
(test-suite/common/env.sh), in that order; if none holds it, the path as given (relative to the
repository root, where the project machines keep them under runs/) is returned.  The basenames are the "filename"
fields of test-suite/checkpoints.json.
"""
from __future__ import annotations

import os
from pathlib import Path


def data_roots():
    roots = [r for r in os.environ.get("MLES_DATA_ROOTS", "").split(":") if r]
    if os.environ.get("CKPT_DIR"):
        roots.append(os.environ["CKPT_DIR"])
    return roots


def data_file(path):
    """``path`` found by basename in the data roots, else ``path`` itself (a string)."""
    name = Path(path).name
    for root in data_roots():
        candidate = Path(root).expanduser() / name
        if candidate.exists():
            return str(candidate)
    return str(path)
