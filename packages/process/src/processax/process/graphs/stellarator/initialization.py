"""Stellarator initialisation node."""

from processax.process.graphs.paths import (
    times,
)
from processax.process.models.stellarator.initialization import (
    calculate_pulse_durations,
)

PulseDurations = times.function(
    calculate_pulse_durations,
    "t_plant_pulse_plasma_present",
    "t_plant_pulse_no_burn",
    "t_plant_pulse_total",
)
