"""Plasma profile shape and integral nodes."""

from processax.process.graphs.paths import physics
from processax.process.models.physics.profiles import (
    calculate_density_profile,
    calculate_greenwald_density_fractions,
    calculate_parabolic_on_axis_densities,
    calculate_parabolic_on_axis_temperatures,
    calculate_parabolic_temperature_profile,
    calculate_pedestal_on_axis_densities,
    calculate_pedestal_on_axis_temperatures,
    calculate_pedestal_separatrix_densities,
    calculate_pedestal_temperature_profile,
    calculate_profile_grid,
    integrate_profile_y,
)


ProfileGrid = physics.function(
    calculate_profile_grid,
    "radius_plasma_profile_norm",
    "dradius_plasma_profile_norm",
)


NeProfileIntegral = physics.function(
    integrate_profile_y,
    "nd_plasma_electron_profile_integral",
    reads={
        "profile_y": "nd_plasma_electron_profile",
        "profile_x": "radius_plasma_profile_norm",
    },
)


TeProfileIntegral = physics.function(
    integrate_profile_y,
    "temp_plasma_electron_profile_integral_kev",
    reads={
        "profile_y": "temp_plasma_electron_profile_kev",
        "profile_x": "radius_plasma_profile_norm",
    },
)


DensityProfile = physics.function(
    calculate_density_profile,
    "nd_plasma_electron_profile",
    reads={"rho": "radius_plasma_profile_norm"},
)


ParabolicTemperatureProfile = physics.function(
    calculate_parabolic_temperature_profile,
    "temp_plasma_electron_profile_kev",
    reads={"rho": "radius_plasma_profile_norm"},
)


PedestalTemperatureProfile = physics.function(
    calculate_pedestal_temperature_profile,
    "temp_plasma_electron_profile_kev",
    reads={"rho": "radius_plasma_profile_norm"},
)


ParabolicOnAxisDensities = physics.function(
    calculate_parabolic_on_axis_densities,
    "nd_plasma_electron_on_axis",
    "nd_plasma_ions_on_axis",
)


PedestalOnAxisDensities = physics.function(
    calculate_pedestal_on_axis_densities,
    "nd_plasma_electron_on_axis",
    "nd_plasma_ions_on_axis",
)


ParabolicOnAxisTemperatures = physics.function(
    calculate_parabolic_on_axis_temperatures,
    "temp_plasma_electron_on_axis_kev",
    "temp_plasma_ion_on_axis_kev",
)


PedestalOnAxisTemperatures = physics.function(
    calculate_pedestal_on_axis_temperatures,
    "temp_plasma_electron_on_axis_kev",
    "temp_plasma_ion_on_axis_kev",
)


GreenwaldDensityFractions = physics.function(
    calculate_greenwald_density_fractions,
    "f_nd_plasma_pedestal_greenwald",
    "f_nd_plasma_separatrix_greenwald",
)


PedestalSeparatrixDensities = physics.function(
    calculate_pedestal_separatrix_densities,
    "nd_plasma_pedestal_electron",
    "nd_plasma_separatrix_electron",
)
