"""The PF/CS volt-second accounting: per-turn current waveforms and `PFCoil.vsec`."""

from processax.process.graphs.paths import pf_coil
from processax.process.models.pfcoil.volt_seconds import (
    calculate_pf_coil_turn_currents,
    calculate_pf_cs_volt_seconds,
    calculate_pf_volt_seconds_no_central_solenoid,
)

# Turn currents: one node for either topology.
PFCoilTurnCurrents = pf_coil.function(
    calculate_pf_coil_turn_currents,
    "c_pf_coil_turn",
)


# Volt-seconds, with and without a central solenoid.
PFCoilVoltSeconds = pf_coil.function(
    calculate_pf_cs_volt_seconds, "vs_cs_pf_total_burn", "vs_cs_pf_total_pulse"
)


PFCoilVoltSecondsNoCentralSolenoid = pf_coil.function(
    calculate_pf_volt_seconds_no_central_solenoid,
    "vs_cs_pf_total_burn",
    "vs_cs_pf_total_pulse",
)
