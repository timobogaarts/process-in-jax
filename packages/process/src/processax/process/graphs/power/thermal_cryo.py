"""Thermal power balance and cryogenics nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import fwbs, heat_transport, power, primary_pumping
from processax.process.models.power.thermal_cryo import (
    blanket_heat_dual_coolant,
    blanket_heat_liquid_breeder,
    blanket_heat_solid_breeder,
    calculate_cryo_plant_loads_active,
    calculate_cryo_plant_loads_inactive,
    calculate_cryo_q_loads_resistive_tf,
    calculate_cryo_q_loads_superconducting_tf,
    calculate_cryo_qnuc_when_computed,
    calculate_p_fw_blkt_coolant_pump_mw_summed,
    calculate_p_fw_div_heat_deposited_mw_summed,
    component_heat_deposited,
    coolant_pump_powers,
    divertor_efficiency_correction,
    eta_turbine_ccfe_hcpb_value,
    eta_turbine_ccfe_hcpb_value_with_divertor,
    eta_turbine_steam_rankine_cycle,
    eta_turbine_supercritical_co2,
    etath_liq_supercritical_co2,
    primary_heat_divertor_primary,
    primary_heat_divertor_secondary,
    secondary_heat,
    shield_heat_primary,
    shield_heat_secondary,
    temp_turbine_coolant_in_from_blanket_coolant,
    temp_turbine_coolant_in_from_liquid_breeder,
)


# Coolant pump electric powers; the first-wall and blanket pump power comes from the pumping model.
CoolantPumpPowers = power.function(
    coolant_pump_powers,
    "p_fw_blkt_coolant_pump_elec_mw",
    "p_shld_coolant_pump_elec_mw",
    "p_div_coolant_pump_elec_mw",
    "p_blkt_breeder_pump_elec_mw",
    "p_coolant_pump_total_mw",
    V.heat_transport.p_coolant_pump_elec_total_mw,
    V.heat_transport.p_coolant_pump_loss_total_mw,
    V.heat_transport.p_hcd_electric_loss_mw,
)


# First-wall and blanket heat, by blanket coolant.
BLANKET_HEAT             = ("p_blkt_liquid_breeder_heat_deposited_mw", "p_fw_blkt_heat_deposited_mw")
BlanketHeatSolidBreeder  = power.function(blanket_heat_solid_breeder,  *BLANKET_HEAT)
BlanketHeatLiquidBreeder = power.function(blanket_heat_liquid_breeder, *BLANKET_HEAT)
BlanketHeatDualCoolant   = power.function(blanket_heat_dual_coolant,   *BLANKET_HEAT)


ComponentHeatDeposited = power.function(
    component_heat_deposited,
    "p_fw_heat_deposited_mw",
    "p_blkt_heat_deposited_mw",
    "p_shld_heat_deposited_mw",
    "p_div_heat_deposited_mw",
)


# Shield heat: the primary circuit takes all of it, or the shield has its own circuit and none is converted.
SHIELD_HEAT         = (V.heat_transport.p_shld_primary_heat_mw, V.heat_transport.p_shld_secondary_heat_mw)
ShieldHeatPrimary   = power.function(shield_heat_primary,   *SHIELD_HEAT)
ShieldHeatSecondary = power.function(shield_heat_secondary, *SHIELD_HEAT)


# Primary heat, by whether the conversion takes the divertor heat.
PRIMARY_HEAT                 = (V.heat_transport.p_plant_primary_heat_mw, V.heat_transport.p_div_secondary_heat_mw)
PrimaryHeatDivertorSecondary = power.function(primary_heat_divertor_secondary, *PRIMARY_HEAT)
PrimaryHeatDivertorPrimary   = power.function(primary_heat_divertor_primary,   *PRIMARY_HEAT)


SecondaryHeat = power.function(
    secondary_heat,
    "f_p_div_primary_heat",
    V.heat_transport.p_hcd_secondary_heat_mw,
    V.heat_transport.n_primary_heat_exchangers,
)


DivertorEfficiencyCorrection = power.function(divertor_efficiency_correction, "delta_eta")


# Turbine efficiency, by thermal conversion and blanket type.
EtaTurbineCcfeHcpbValue = heat_transport.function(
    eta_turbine_ccfe_hcpb_value, "eta_turbine"
)


EtaTurbineCcfeHcpbValueWithDivertor = heat_transport.function(
    eta_turbine_ccfe_hcpb_value_with_divertor,
    "eta_turbine",
)


EtaTurbineSteamRankineCycle = heat_transport.function(
    eta_turbine_steam_rankine_cycle,
    "eta_turbine",
)


EtaTurbineSupercriticalCo2 = heat_transport.function(
    eta_turbine_supercritical_co2,
    "eta_turbine",
)


# Liquid-breeder turbine efficiency, by secondary cycle.
EtathLiqSupercriticalCo2 = heat_transport.function(
    etath_liq_supercritical_co2,
    "etath_liq",
)


# Turbine coolant inlet temperature, by thermal conversion, blanket and secondary cycle.
TempTurbineCoolantInFromLiquidBreeder = heat_transport.function(
    temp_turbine_coolant_in_from_liquid_breeder,
    "temp_turbine_coolant_in",
)


TempTurbineCoolantInFromBlanketCoolant = heat_transport.function(
    temp_turbine_coolant_in_from_blanket_coolant,
    "temp_turbine_coolant_in",
)


# First-wall divertor heat deposited, by coolant pumping.
PFwDivHeatDepositedMwSummed = heat_transport.function(
    calculate_p_fw_div_heat_deposited_mw_summed,
    "p_fw_div_heat_deposited_mw",
)


PFwBlktCoolantPumpMw = primary_pumping.function(
    calculate_p_fw_blkt_coolant_pump_mw_summed,
    "p_fw_blkt_coolant_pump_mw",
)


# The raw `calculate_cryo` node is not registered; the three cryo families below replace it.
CryoQNuc = fwbs.function(calculate_cryo_qnuc_when_computed, "qnuc")


# Cryogenic loads on the TF and PF circuits, by conductor type.
CryoQLoadsSuperconductingTf = power.function(
    calculate_cryo_q_loads_superconducting_tf,
    "qss",
    "qac",
    "qcl",
    "qmisc",
)


CryoQLoadsResistiveTf = power.function(
    calculate_cryo_q_loads_resistive_tf,
    "qss",
    "qac",
    "qcl",
    "qmisc",
)


# Plant cryogenic loads, by TF and PF conductor type.
CryoLoadsActive = heat_transport.function(
    calculate_cryo_plant_loads_active,
    "helpow",
    "p_cryo_plant_electric_mw",
    "helpow_cryal",
    V.tfcoil.cryo_cool_req,
)


CryoLoadsInactive = heat_transport.function(
    calculate_cryo_plant_loads_inactive,
    "helpow",
    "p_cryo_plant_electric_mw",
    "helpow_cryal",
    V.tfcoil.cryo_cool_req,
)
