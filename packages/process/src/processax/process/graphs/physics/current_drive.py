"""Tokamak heating and current-drive nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import current_drive, heat_transport
from processax.process.models.physics.current_drive import (
    electron_cyclotron_primary_powers,
    freethy_electron_cyclotron_efficiency_o_mode,
    freethy_electron_cyclotron_efficiency_x_mode,
    fusion_gain,
    hcd_electric_total_mw,
    hcd_electric_total_mw_ignited,
    hcd_injected_power_total_mw,
    hcd_primary_injected_power_mw,
    hcd_secondary_driven_current,
    user_input_electron_cyclotron_efficiency,
)


# The primary heating efficiency: one node per heating model.
HcdPrimaryEfficiencyUserInputEcrh = current_drive.function(
    user_input_electron_cyclotron_efficiency,
    "eta_cd_hcd_primary",
)


HcdPrimaryEfficiencyFreethyEcrhOMode = current_drive.function(
    freethy_electron_cyclotron_efficiency_o_mode,
    "eta_cd_hcd_primary",
)


HcdPrimaryEfficiencyFreethyEcrhXMode = current_drive.function(
    freethy_electron_cyclotron_efficiency_x_mode,
    "eta_cd_hcd_primary",
)


HcdSecondaryDrivenCurrent = current_drive.function(
    hcd_secondary_driven_current,
    "c_hcd_secondary_driven",
    "f_c_plasma_hcd_secondary",
)


HcdPrimaryInjectedPower = current_drive.function(
    hcd_primary_injected_power_mw,
    "p_hcd_primary_injected_mw",
)


# The primary heating powers: one node per heating model.
HcdPrimaryPowersElectronCyclotronNoSecondary = current_drive.function(
    electron_cyclotron_primary_powers,
    "p_hcd_ecrh_injected_total_mw",
    "p_hcd_ecrh_electric_mw",
    "eta_hcd_primary_injector_wall_plug",
    V.heat_transport.p_hcd_primary_electric_mw,
    reads={"p_hcd_ecrh_injected_secondary_mw": 0.0},
)


HcdInjectedPowerTotal = current_drive.function(
    hcd_injected_power_total_mw, "p_hcd_injected_total_mw"
)


# Total heating electric power: zero when ignited, else both systems' wall plugs.
HcdElectricTotalNonIgnited = heat_transport.function(hcd_electric_total_mw, "p_hcd_electric_total_mw")

HcdElectricTotalIgnited = heat_transport.function(hcd_electric_total_mw_ignited, "p_hcd_electric_total_mw")


FusionGain = current_drive.function(
    fusion_gain,
    "big_q_plasma",
)
