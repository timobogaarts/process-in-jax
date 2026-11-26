"""Stellarator first-wall and blanket S4 component-mass nodes."""

from processax.process.graphs.paths import (
    fwbs,
)
from processax.process.models.stellarator.stellarator_fwbs_s4 import (
    calculate_blanket_component_masses,
    calculate_shield_mass,
)

BlanketComponentMasses = fwbs.function(
    calculate_blanket_component_masses,
    "m_blkt_li2o",
    "m_blkt_beryllium",
    "m_blkt_steel_total",
    "m_blkt_vanadium",
    "m_blkt_total",
)


ShieldMass = fwbs.function(calculate_shield_mass, "whtshld", "wpenshld")
