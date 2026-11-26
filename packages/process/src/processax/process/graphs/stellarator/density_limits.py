"""Stellarator density-limit nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    physics,
    stellarator,
)
from processax.process.models.stellarator.density_limits import (
    calculate_ecrh_density_limit_parabolic,
    calculate_sudo_density_limit,
)

SudoDensityLimit = physics.function(
    calculate_sudo_density_limit, "nd_plasma_electrons_max"
)


EcrhDensityLimit = stellarator.function(
    calculate_ecrh_density_limit_parabolic,
    "dlimit_ecrh",
    "bt_max_ecrh",
    reads={"gyro_frequency_max": V.stellarator.max_gyrotron_frequency},
)
