"""Load the MACE-POLAR-1 checkpoints.

The checkpoints were pickled with e3nn 0.4.x.  Under e3nn 0.5 the codegen state shim below lets them unpickle,
but other pickled modules (SphericalHarmonics) still miss 0.5 attributes, so run in a separate
environment: an overlay of the main one with only e3nn 0.4.4 installed (pip --no-deps; the main site-packages via a .pth)."""
from __future__ import annotations

import io
import os

import torch

POLAR_CACHE = os.path.expanduser("~/.cache/mace")
POLAR_FILES = {"polar-1-s": "MACEPOLAR1Smodel", "polar-1-m": "MACEPOLAR1Mmodel", "polar-1-l": "MACEPOLAR1Lmodel"}


def _patch_e3nn_codegen():
    import e3nn
    from e3nn.util.codegen import _mixin

    if tuple(int(v) for v in e3nn.__version__.split(".")[:2]) < (0, 5):
        return                     # native format
    cls = _mixin.CodeGenMixin
    if getattr(cls, "_legacy_state_patch", False):
        return
    original = cls.__setstate__

    def __setstate__(self, d):
        state = d.get("__codegen__")
        if state is not None and any(not isinstance(v, tuple) for v in state.values()):
            d = d.copy()
            d["__codegen__"] = {k: (v if isinstance(v, tuple) else ("torchscript", v)) for k, v in state.items()}
        return original(self, d)

    cls.__setstate__ = __setstate__
    cls._legacy_state_patch = True


def load_polar(name="polar-1-m", device="cpu", dtype=torch.float64):
    """The raw PolarMACE module (eval mode, parameters frozen) in ``dtype`` on ``device``."""
    _patch_e3nn_codegen()
    path = name if os.path.exists(name) else os.path.join(POLAR_CACHE, POLAR_FILES[name])
    model = torch.load(path, map_location=device, weights_only=False)
    model = model.to(device=device, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
