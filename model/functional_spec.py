"""Which teacher functional the ML-B97K+J runtime and trainers integrate (process-wide selection).

The learned pieces of the runtime (quadrature, exchange chart, J grid) are numerics; the teacher functional enters
only through exactly known pieces:

* the semilocal integrand evaluated on the learned quadrature;
* the exchange kernel of the THC deformation exchange and the K0 reference: ``full * K_full + long_range * K_erf(omega)``
  (the scalar is ``-1/4 dP:K_w[dP]``);
* the dispersion add-on.

``MLES_FUNCTIONAL`` selects the functional for the whole process (default ``wb97xd``, the organic model M1; the
transition-metal model uses ``b3lyp5``).  It is read when a consumer asks, so set it before the process starts:
compiled kernels (scripts/qm9_k_thc_linear.py) capture the coefficients at import.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import os

__all__ = ["FunctionalSpec", "SPECS", "current", "is_semilocal_functional", "semilocal_functional",
           "spin_functional_for"]


@dataclass(frozen=True)
class FunctionalSpec:
    name: str
    libxc: str                     # PySCF/LibXC name of the whole functional (teacher)
    restricted: str                # "module:Class" of the restricted Torch adapter
    spin: str                      # "module:Class" of the spin-resolved adapter
    exchange_full: float           # coefficient of full-range K in the exchange kernel
    exchange_long_range: float     # coefficient of erf(omega r)/r K
    omega: float                   # bohr^-1 (unused when exchange_long_range == 0)
    dispersion: str                # "chg" (wB97X-D) or "d3bj" (B3LYP5-D3(BJ), simple-dftd3 B3LYP parameters)

    def _load(self, path):
        module, name = path.split(":")
        return getattr(importlib.import_module(module), name)

    @property
    def restricted_class(self):
        return self._load(self.restricted)

    @property
    def spin_class(self):
        return self._load(self.spin)

    @property
    def hf_fraction(self):
        """Exact-exchange fraction at r -> infinity (full + long range); short-range fraction is ``exchange_full``."""
        return self.exchange_full + self.exchange_long_range


SPECS = {
    "wb97xd": FunctionalSpec("wb97xd", "wb97xd", "model.xc.wb97xd_torch:WB97XDLocalFunctional",
                             "model.xc.wb97xd_torch:WB97XDSpinLocalFunctional", 0.222036, 0.777964, 0.2, "chg"),
    "b3lyp5": FunctionalSpec("b3lyp5", "b3lyp5", "model.xc.b3lyp5_torch:B3LYP5LocalFunctional",
                             "model.xc.b3lyp5_torch:B3LYP5SpinLocalFunctional", 0.2, 0.0, 0.0, "d3bj"),
}


def current() -> FunctionalSpec:
    name = os.environ.get("MLES_FUNCTIONAL", "wb97xd").strip().lower()
    if name not in SPECS:
        raise ValueError(f"MLES_FUNCTIONAL={name!r}: expected one of {sorted(SPECS)}")
    return SPECS[name]


def semilocal_functional(**kwargs):
    """The restricted Torch adapter of the selected functional (e.g. ``evaluation_dtype=torch.float64``)."""
    return current().restricted_class(**kwargs)


def is_semilocal_functional(functional) -> bool:
    """True for the restricted analytic adapter of any registered functional."""
    return any(isinstance(functional, spec.restricted_class) and not isinstance(functional, spec.spin_class)
               for spec in SPECS.values())


def spin_functional_for(functional):
    """The spin-resolved counterpart of a restricted adapter (same evaluation dtype)."""
    for spec in SPECS.values():
        if isinstance(functional, spec.spin_class):
            return functional
        if isinstance(functional, spec.restricted_class):
            dtype = functional.evaluation_dtype_marker.dtype
            out = spec.spin_class(evaluation_dtype=dtype)
            return out.to(functional.evaluation_dtype_marker.device)
    raise TypeError(f"no spin-resolved counterpart for {type(functional).__name__}")
