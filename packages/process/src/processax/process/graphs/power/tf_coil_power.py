"""TF coil power-supply nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import tfcoil
from processax.process.models.power.tf_coil_power import (
    calculate_tf_power_resistive,
    calculate_tf_power_superconducting,
)

# Keeps the imported names public.


TfPowerResistive = tfcoil.function(
    calculate_tf_power_resistive,
    "m_tf_bus",
    "vtfkv",
    "p_cp_resistive_mw",
    "p_tf_leg_resistive_mw",
    "p_tf_joints_resistive_mw",
    "tfcmw",
    V.heat_transport.p_tf_electric_supplies_mw,
)


TfPowerSuperconducting = tfcoil.function(
    calculate_tf_power_superconducting,
    "tfckw",
    "len_tf_bus",
    "drarea",
    V.buildings.tfcbv,
    V.heat_transport.p_tf_electric_supplies_mw,
)
