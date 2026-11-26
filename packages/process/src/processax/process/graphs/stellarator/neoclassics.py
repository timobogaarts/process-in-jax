"""Stellarator neoclassical transport nodes."""


from processax.process.graphs.paths import (
    neoclassics,
)
from processax.process.models.stellarator.neoclassics import (
    calculate_effective_thermal_diffusivity,
    calculate_profile_values,
)

ProfileValues = neoclassics.function(
    calculate_profile_values,
    "densities",
    "temperatures",
    "dr_densities",
    "dr_temperatures",
)


EffectiveThermalDiffusivity = neoclassics.function(
    calculate_effective_thermal_diffusivity,
    "chi_process_e",
)
