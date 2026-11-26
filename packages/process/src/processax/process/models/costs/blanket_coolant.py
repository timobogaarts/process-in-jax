"""The blanket coolants, each the value a machine states at `.costs.blanket_coolant`: the costs that depend on it."""

import numpy as np

from processax.schema import BlanketCoolant


def _coolant(heat_transport_per_loop, turbine_plant):
    return BlanketCoolant(uchts_blkt_coolant=np.asarray(heat_transport_per_loop), ucturb_blkt_coolant=np.asarray(turbine_plant))


HELIUM = _coolant(15.3, 230.0e6)
WATER  = _coolant(19.1, 245.0e6)  # pressurised

__all__ = ["HELIUM", "WATER"]
