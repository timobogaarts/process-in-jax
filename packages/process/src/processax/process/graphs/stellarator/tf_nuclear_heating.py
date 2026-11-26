"""Stellarator TF coil nuclear heating node."""


from processax.process.graphs.paths import (
    fwbs,
)
from processax.process.models.stellarator.tf_nuclear_heating import (
    calculate_sc_tf_coil_nuclear_heating,
)

ScTfCoilNuclearHeating = fwbs.function(
    calculate_sc_tf_coil_nuclear_heating,
    "coilhtmx",
    "dpacop",
    "htheci",
    "flu_tf_neutron_fast_peak",
    "pheci",
    "pheco",
    "ptfiwp",
    "ptfowp",
    "raddose",
    "p_tf_nuclear_heat_mw",
)
