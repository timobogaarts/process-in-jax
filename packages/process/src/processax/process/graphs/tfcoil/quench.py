"""TF quench heat-protection current density and dump voltage nodes."""

from processax.process.graphs.paths import tfcoil
from processax.process.models.tfcoil.quench import (
    calculate_tf_coil_quench_heat_current_density,
    v_tf_coil_dump_quench_kv,
)

TfCoilQuenchHeatCurrentDensity = tfcoil.function(
    calculate_tf_coil_quench_heat_current_density,
    "j_tf_wp_quench_heat_max",
)


TfCoilDumpQuenchVoltage = tfcoil.function(
    v_tf_coil_dump_quench_kv, "v_tf_coil_dump_quench_kv"
)
