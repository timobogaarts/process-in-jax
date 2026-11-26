"""L-H transition threshold-power and power-threshold nodes."""

from processax.process.graphs.paths import physics
from processax.process.models.physics.l_h_transition import (
    calculate_martin08_aspect_lower_threshold_power,
    calculate_martin08_aspect_nominal_threshold_power,
    calculate_martin08_aspect_upper_threshold_power,
    calculate_martin08_lower_threshold_power,
    calculate_martin08_nominal_threshold_power,
    calculate_martin08_upper_threshold_power,
)


# L-H threshold power, one variant per scaling.


Martin08NominalLHThresholdPower = physics.function(
    calculate_martin08_nominal_threshold_power, "p_l_h_threshold_mw"
)


Martin08UpperLHThresholdPower = physics.function(
    calculate_martin08_upper_threshold_power, "p_l_h_threshold_mw"
)


Martin08LowerLHThresholdPower = physics.function(
    calculate_martin08_lower_threshold_power, "p_l_h_threshold_mw"
)


Martin08AspectNominalLHThresholdPower = physics.function(
    calculate_martin08_aspect_nominal_threshold_power, "p_l_h_threshold_mw"
)


Martin08AspectUpperLHThresholdPower = physics.function(
    calculate_martin08_aspect_upper_threshold_power, "p_l_h_threshold_mw"
)


Martin08AspectLowerLHThresholdPower = physics.function(
    calculate_martin08_aspect_lower_threshold_power, "p_l_h_threshold_mw"
)
