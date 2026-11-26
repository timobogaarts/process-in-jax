"""Pulse burn time node."""

from processax.process.graphs.paths import times
from processax.process.models.pulse import calculate_burn_time

PulseBurnTime = times.function(
    calculate_burn_time,
    "t_plant_pulse_burn",
)
