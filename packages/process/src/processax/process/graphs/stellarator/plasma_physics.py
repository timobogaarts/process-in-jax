"""Stellarator plasma-physics nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    physics,
)
from processax.process.models.stellarator.plasma_physics import (
    calculate_clipped_radiation_powers,
    calculate_fusion_power_totals_mw,
    calculate_fusion_totals_no_beam,
    calculate_heating_and_radiation_power_ignited,
    calculate_heating_and_radiation_power_non_ignited,
    calculate_neutron_wall_load_first_wall_area_comprehensive_2014,
    calculate_neutron_wall_load_first_wall_area_pre_2014,
    calculate_neutron_wall_load_scaled_plasma_surface,
    calculate_poloidal_field_from_rotational_transform,
    calculate_radiated_wall_load_first_wall_area_comprehensive_2014,
    calculate_radiated_wall_load_first_wall_area_pre_2014,
    calculate_radiated_wall_load_scaled_plasma_surface,
    calculate_stellarator_beta_and_rho_star,
    calculate_thermal_energy_totals,
    calculate_total_field,
    select_stellarator_beta_and_stored_energy,
)

TotalField = physics.function(calculate_total_field, "b_plasma_total")


PoloidalFieldFromRotationalTransform = physics.function(
    calculate_poloidal_field_from_rotational_transform,
    "b_plasma_surface_poloidal_average",
)


StellaratorBetaAndRhoStar = physics.function(
    calculate_stellarator_beta_and_rho_star,
    "beta_total_vol_avg",
    "e_plasma_beta",
    "rho_star",
)


FusionPowerTotalsMw = physics.function(
    calculate_fusion_power_totals_mw,
    "p_plasma_dt_mw",
    "p_dhe3_total_mw",
    "p_dd_total_mw",
)


FusionTotalsNoBeam = physics.function(
    calculate_fusion_totals_no_beam,
    "fusden_total",
    "fusden_alpha_total",
    "p_dt_total_mw",
)


ClippedRadiationPowers = physics.function(
    calculate_clipped_radiation_powers,
    "pden_plasma_core_rad_mw",
    "pden_plasma_outer_rad_mw",
    "p_plasma_inner_rad_mw",
    "p_plasma_outer_rad_mw",
)


# Neutron wall load: scaled to the plasma surface, or over the first-wall area (pre-2014 or 2014 power flow).
NeutronWallLoadScaledPlasmaSurface = physics.function(
    calculate_neutron_wall_load_scaled_plasma_surface, "pflux_fw_neutron_mw"
)


NeutronWallLoadFirstWallAreaPre2014 = physics.function(
    calculate_neutron_wall_load_first_wall_area_pre_2014,
    "pflux_fw_neutron_mw",
)


NeutronWallLoadFirstWallAreaComprehensive2014 = physics.function(
    calculate_neutron_wall_load_first_wall_area_comprehensive_2014,
    "pflux_fw_neutron_mw",
)


# Heating and radiation power: ignited or not.
HeatingAndRadiationPowerIgnited = physics.function(
    calculate_heating_and_radiation_power_ignited,
    "p_plasma_rad_mw",
    "psolradmw",
    "p_plasma_separatrix_mw",
    "p_fw_alpha_mw",
)


HeatingAndRadiationPowerNonIgnited = physics.function(
    calculate_heating_and_radiation_power_non_ignited,
    "p_plasma_rad_mw",
    "psolradmw",
    "p_plasma_separatrix_mw",
    "p_fw_alpha_mw",
)


# Radiated wall load, by the same arms as `NeutronWallLoad`.
RadiatedWallLoadScaledPlasmaSurface = physics.function(
    calculate_radiated_wall_load_scaled_plasma_surface,
    "pflux_fw_rad_mw",
    V.constraints.pflux_fw_rad_max_mw,
    "rad_fraction_total",
)


RadiatedWallLoadFirstWallAreaPre2014 = physics.function(
    calculate_radiated_wall_load_first_wall_area_pre_2014,
    "pflux_fw_rad_mw",
    V.constraints.pflux_fw_rad_max_mw,
    "rad_fraction_total",
)


RadiatedWallLoadFirstWallAreaComprehensive2014 = physics.function(
    calculate_radiated_wall_load_first_wall_area_comprehensive_2014,
    "pflux_fw_rad_mw",
    V.constraints.pflux_fw_rad_max_mw,
    "rad_fraction_total",
)


ThermalEnergyTotals = physics.function(
    calculate_thermal_energy_totals,
    "eden_plasma_thermal_vol_avg",
    "e_plasma_thermal_total",
)


StellaratorBetaAndStoredEnergy = physics.function(
    select_stellarator_beta_and_stored_energy, "beta_total_vol_avg", "e_plasma_beta"
)
