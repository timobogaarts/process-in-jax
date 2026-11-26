"""Stellarator coil mass node."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    tfcoil,
)
from processax.process.models.stellarator.coils.mass import (
    calculate_coils_mass,
)

# The superconductor's density is the TF coils' superconductor's; one occupant for every material.


_COILS_MASS_OUTPUTS = (
    "m_tf_coil_case",
    "m_tf_coil_wp_insulation",
    "m_tf_coil_superconductor",
    "m_tf_coil_copper",
    "m_tf_wp_steel_conduit",
    "m_tf_coil_wp_turn_insulation",
    "m_tf_coil_conductor",
    "m_tf_coils_total",
)


CoilsMass = tfcoil.function(
    calculate_coils_mass,
    *_COILS_MASS_OUTPUTS,
    reads={
        "den_tf_sc_material": V.tfcoil.superconductor.den_superconductor,
        "a_tf_wp_with_insulation": V.tfcoil.a_tf_wp_with_insulation,
        "a_tf_wp_no_insulation": V.tfcoil.a_tf_wp_no_insulation,
    },
)
