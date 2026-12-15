"""Explicit, checkpoint-owned regularity of direct-CDF quadrature charts.

Joining inverse-CDF knots changes the scalar quadrature, not just autograd.
Legacy checkpoints therefore mean fraction=0; opt-in campaigns must serialize
both the join width and order and restore them before using the model.
"""
from __future__ import annotations

import math

from model.pbe_operator.radial_grid_charts import MonotoneRQSCDF


def radial_regularity_contract(fraction=0.0, order=3):
    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0 <= fraction <= .25:
        raise ValueError("CDF inverse join fraction must be finite and in [0,0.25]")
    if order not in (2, 3, 4):
        raise ValueError("CDF inverse join order must be 2, 3 or 4")
    # Inactive join order is immaterial to legacy checkpoint semantics.
    if fraction == 0:
        return {"policy": "legacy-rqs-c1"}
    return {"policy": "inverse-cdf-hermite-v1", "inverse_join_fraction": fraction,
            "inverse_join_order": int(order)}


def configure_radial_regularity(controller, fraction=0.0, order=3):
    contract = radial_regularity_contract(fraction, order)
    charts = [m for m in controller.modules() if isinstance(m, MonotoneRQSCDF)]
    if fraction and not charts:
        raise ValueError("CDF regularity requested for a controller with no direct CDF")
    for chart in charts:
        chart.inverse_join_fraction = float(fraction)
        chart.inverse_join_order = int(order)
    return contract
