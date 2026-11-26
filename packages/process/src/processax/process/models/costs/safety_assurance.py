"""The four levels of safety assurance, each the value a machine states at `.costs.safety_assurance`: level 1 a truly
passively safe plant, 4 one that needs active safety systems (PROCESS's default), 2 and 3 in between."""

import numpy as np

from processax.process.models.costs.costs import (
    ELECTRICAL_PLANT_SAFETY,
    FIRST_WALL_BLANKET_SHIELD_SAFETY,
    HEAT_REJECTION_SAFETY,
    HEAT_TRANSPORT_SAFETY,
    MAGNETS_SAFETY,
    MISC_PLANT_SAFETY,
    REACTOR_STRUCTURE_SAFETY,
    STRUCTURES_SAFETY,
)
from processax.schema import SafetyAssurance

INDIRECT_COST_FACTOR       = (0.244, 0.244, 0.244, 0.29)  # cfind
OPERATION_MAINTENANCE_COST = (68.8, 68.8, 68.8, 74.4)     # ucoam, MUSD/year per 1200 MW**0.5
WASTE_DISPOSAL_COST        = (0.0, 3.94, 5.91, 7.88)      # ucwst, MUSD/year per 1200 MW


def _level(i: int) -> SafetyAssurance:
    """The level `i + 1`: entry `i` of each table."""
    tables = {
        "cmlsa_structures":                STRUCTURES_SAFETY,
        "cmlsa_reactor_structure":         REACTOR_STRUCTURE_SAFETY,
        "cmlsa_first_wall_blanket_shield": FIRST_WALL_BLANKET_SHIELD_SAFETY,
        "cmlsa_magnets":                   MAGNETS_SAFETY,
        "cmlsa_heat_transport":            HEAT_TRANSPORT_SAFETY,
        "cmlsa_electrical_plant":          ELECTRICAL_PLANT_SAFETY,
        "cmlsa_misc_plant":                MISC_PLANT_SAFETY,
        "cmlsa_heat_rejection":            HEAT_REJECTION_SAFETY,
        "cfind_lsa":                       INDIRECT_COST_FACTOR,
        "ucoam_lsa":                       OPERATION_MAINTENANCE_COST,
        "ucwst_lsa":                       WASTE_DISPOSAL_COST,
    }
    return SafetyAssurance(**{name: np.asarray(table[i], dtype=float) for name, table in tables.items()})


LEVEL_1 = _level(0)
LEVEL_2 = _level(1)
LEVEL_3 = _level(2)
LEVEL_4 = _level(3)

__all__ = ["LEVEL_1", "LEVEL_2", "LEVEL_3", "LEVEL_4"]
