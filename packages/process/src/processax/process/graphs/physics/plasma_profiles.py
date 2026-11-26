"""Plasma profile factors, volume averages and pedestal reset nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import physics
from processax.process.models.physics.plasma_profiles import (
    calculate_ion_vol_avg_temperature_from_ratio,
    calculate_parabolic_gradient_lengths,
    calculate_parabolic_profile_values,
    calculate_pedestal_profile_values,
    calculate_profile_factors,
    lmode_profile_values,
)


ProfileFactors = physics.function(
    calculate_profile_factors,
    "pres_plasma_thermal_on_axis",
    "pres_plasma_electron_profile",
    "pres_plasma_ion_total_profile",
    "pres_plasma_thermal_total_profile",
    "pres_plasma_fuel_profile",
    "alphap",
    "pres_plasma_thermal_vol_avg",
    "j_plasma_on_axis",
    reads={
        "ne_profile_y": "nd_plasma_electron_profile",
        "te_profile_y": "temp_plasma_electron_profile_kev",
    },
)


ParabolicGradientLengths = physics.function(
    calculate_parabolic_gradient_lengths, "gradient_length_te", "gradient_length_ne"
)


# The ion temperature follows the electron temperature at the stated ratio. The other choice is no node: the ion temperature is
# then an input, stated at `.physics.temp_plasma_ion_vol_avg_kev`.
IonVolAvgTemperatureFromRatio = physics.function(
    calculate_ion_vol_avg_temperature_from_ratio,
    "temp_plasma_ion_vol_avg_kev",
)


ParabolicProfileValues = physics.function(
    calculate_parabolic_profile_values,
    "f_temp_plasma_electron_density_vol_avg",
    "nd_plasma_electron_line",
    "temp_plasma_electron_line_avg_kev",
    "temp_plasma_electron_density_weighted_kev",
    "temp_plasma_ion_density_weighted_kev",
)


LModeProfileReset = physics.function(
    lmode_profile_values,
    "radius_plasma_pedestal_temp_norm",
    "radius_plasma_pedestal_density_norm",
    "temp_plasma_pedestal_kev",
    "temp_plasma_separatrix_kev",
    "nd_plasma_pedestal_electron",
    "nd_plasma_separatrix_electron",
    "tbeta",
)


PedestalProfileValues = physics.function(
    calculate_pedestal_profile_values,
    "temp_plasma_electron_density_weighted_kev",
    "temp_plasma_ion_density_weighted_kev",
    "f_temp_plasma_electron_density_vol_avg",
    "nd_plasma_electron_line",
    "temp_plasma_electron_line_avg_kev",
    V.divertor.prn1,
    reads={
        "profile_x": "radius_plasma_profile_norm",
        "ne_profile_y": "nd_plasma_electron_profile",
        "te_profile_y": "temp_plasma_electron_profile_kev",
        "ne_profile_integ": "nd_plasma_electron_profile_integral",
        "te_profile_integ": "temp_plasma_electron_profile_integral_kev",
    },
)
