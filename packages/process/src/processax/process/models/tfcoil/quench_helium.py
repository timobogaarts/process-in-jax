"""The helium of the TF quench integral, each value a machine states at `.tfcoil.quench_helium`.

Density and specific heat of helium at the 75 nodes of the integral between the coil's helium temperature (`tftmp`, the temperature
the conductor starts at) and the conductor's maximum temperature in a quench (`temp_tf_conductor_quench_max`), computed with CoolProp
before a run (`processax.data` `quench_helium.json`; `4.75|150.0` is `tests/reference/fixtures.json`'s, `20.0|150.0` was computed with the old
repository's `helium_properties_at_quench_nodes`, CoolProp 8.0.0). A machine whose temperatures are not here has no such value.
"""

import json

import numpy as np

from processax.data import path as data_path
from processax.schema import QuenchHelium

_TABLE = json.loads(data_path("quench_helium.json").read_text())


def _at(tftmp: float, temp_tf_conductor_quench_max: float) -> QuenchHelium:
    entry = _TABLE[f"{tftmp}|{temp_tf_conductor_quench_max}"]
    return QuenchHelium(den_helium_at_nodes=np.asarray(entry["den"], dtype=float), cp_helium_at_nodes=np.asarray(entry["cp"], dtype=float))


AT_4P75K_150K = _at(4.75, 150.0)  # helium from 4.75 K, conductor to 150 K
AT_20K_150K   = _at(20.0, 150.0)  # helium from 20 K, conductor to 150 K

TEMPERATURES = {  # name -> (tftmp, temp_tf_conductor_quench_max) in K, of each value above (not leaves of the value)
    "AT_4P75K_150K": (4.75, 150.0),
    "AT_20K_150K":   (20.0, 150.0),
}

__all__ = ["AT_4P75K_150K", "AT_20K_150K", "TEMPERATURES"]
