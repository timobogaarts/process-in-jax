"""PF coil power-supply nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    pf_power,
)
from processax.process.models.power.pf_coil_power import (
    calculate_pf_coil_power_supplies,
)

# Keeps the imported names public.


# PF coil power supplies, for the topology at `.pf_coil.topology`.


PfCoilPowerSupplies = pf_power.function(
    calculate_pf_coil_power_supplies,
    "srcktpm",
    "poloidalpower",
    "ensxpfm",
    "peakpoloidalpower",
    V.heat_transport.peakmva,
    "vpfskv",
    "pfckts",
    "spfbusl",
    "acptmax",
    "spsmva",
    V.pf_coil.p_pf_electric_supplies_mw,
)
