"""Stellarator coil force node."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    tfcoil,
)
from processax.process.models.stellarator.coils.forces import (
    calculate_max_force_density,
    calculate_maximum_stress,
)

MaxForceDensity = tfcoil.function(
    calculate_max_force_density,
    "max_force_density",
    reads={
        "max_force_density_ref": V.stellarator_config.max_force_density,
        "a_tf_wp_no_insulation": V.tfcoil.a_tf_wp_no_insulation,
    },
)


MaximumStress = tfcoil.function(calculate_maximum_stress, "sig_tf_wp")
