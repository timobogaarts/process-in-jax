"""Stellarator coil quench-protection node."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    superconducting_tfcoil,
)
from processax.process.models.stellarator.coils.quench import (
    calculate_quench_protection,
)

QuenchProtection = superconducting_tfcoil.function(
    calculate_quench_protection,
    "f_vv_actual",
    "vv_stress_quench",
    V.tfcoil.j_tf_wp_quench_heat_max,
    V.rebco.coppera_m2,
    V.tfcoil.v_tf_coil_dump_quench_kv,
)


# Helpers folded into `calculate_quench_protection`, which needs their intermediates.
