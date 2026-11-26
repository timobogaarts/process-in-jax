"""AC power and electric-production nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    heat_transport,
    power,
)
from processax.process.models.power.electric_production import (
    calculate_acpow_line,
    calculate_acpow_motor_generator_flywheel,
    calculate_plant_electric_production,
    centrepost_coolant_pump_power_absent,
    centrepost_coolant_pump_power_resistive,
    gross_electric_power_liquid_breeder,
    gross_electric_power_single_coolant,
    power_profiles_over_time,
)


# AC power: from the line, or through a motor-generator flywheel.
AcpowLine = heat_transport.function(
    calculate_acpow_line,
    "pacpmw",
    "tlvpmw",
)


AcpowMotorGeneratorFlywheel = heat_transport.function(
    calculate_acpow_motor_generator_flywheel,
    "pacpmw",
    "tlvpmw",
)


PowerProfilesOverTime = power.function(
    power_profiles_over_time,
    "e_plant_net_electric_pulse_kwh",
    "e_plant_net_electric_pulse_mj",
    "p_plant_electric_base_total_profile_mw",
    "p_plant_electric_gross_profile_mw",
    "p_plant_electric_net_profile_mw",
    "p_hcd_electric_total_profile_mw",
    "p_coolant_pump_elec_total_profile_mw",
    "p_tf_electric_supplies_profile_mw",
    "p_pf_electric_supplies_profile_mw",
    "vachtmw_profile_mw",
    "p_tritium_plant_electric_profile_mw",
    "p_cryo_plant_electric_profile_mw",
    "p_fusion_total_profile_mw",
)


# Gross electric power, by the blanket's coolant.
GrossElectricPowerSingleCoolant = heat_transport.function(
    gross_electric_power_single_coolant,
    "p_plant_electric_gross_mw",
)


GrossElectricPowerLiquidBreeder = heat_transport.function(
    gross_electric_power_liquid_breeder,
    "p_plant_electric_gross_mw",
)


# Centrepost coolant pump power, by whether the centrepost is resistive.
CentrepostCoolantPumpPowerAbsent = power.function(
    centrepost_coolant_pump_power_absent,
    "p_cp_coolant_pump_elec_mw",
)


CentrepostCoolantPumpPowerResistive = power.function(
    centrepost_coolant_pump_power_resistive,
    "p_cp_coolant_pump_elec_mw",
)


# Plant electric production, reading the two powers above.
PlantElectricProduction = power.function(
    calculate_plant_electric_production,
    V.heat_transport.p_plant_electric_base_total_mw,
    V.heat_transport.fachtmw,
    "p_plant_core_systems_elec_mw",
    V.heat_transport.p_plant_secondary_heat_mw,
    "p_turbine_loss_mw",
    V.heat_transport.p_plant_electric_recirc_mw,
    V.heat_transport.p_plant_electric_net_mw,
    V.heat_transport.f_p_plant_electric_recirc,
    "e_plant_net_electric_pulse_kwh",
    "e_plant_net_electric_pulse_mj",
    "p_plant_electric_base_total_profile_mw",
    "p_plant_electric_gross_profile_mw",
    "p_plant_electric_net_profile_mw",
    "p_hcd_electric_total_profile_mw",
    "p_coolant_pump_elec_total_profile_mw",
    "p_tf_electric_supplies_profile_mw",
    "p_pf_electric_supplies_profile_mw",
    "vachtmw_profile_mw",
    "p_tritium_plant_electric_profile_mw",
    "p_cryo_plant_electric_profile_mw",
    "p_fusion_total_profile_mw",
)
