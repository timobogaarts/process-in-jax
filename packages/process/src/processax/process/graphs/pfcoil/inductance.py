"""Mutual and self inductances of the PF coils, the CS and the plasma."""

from processax.process.graphs.paths import pf_coil
from processax.process.models.pfcoil.inductance import (
    calculate_pf_cs_plasma_inductances,
    calculate_pf_plasma_inductances_no_central_solenoid,
)

NPLAS = 1  # the plasma is one filament at `(rmajor, 0)`


# Inductance with and without a central solenoid.
PFCoilInductance = pf_coil.function(
    calculate_pf_cs_plasma_inductances,
    "ind_pf_cs_plasma_mutual",
)


PFCoilInductanceNoCentralSolenoid = pf_coil.function(
    calculate_pf_plasma_inductances_no_central_solenoid,
    "ind_pf_cs_plasma_mutual",
)
