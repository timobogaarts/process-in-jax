"""CCFE HCPB blanket nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    ccfe_hcpb,
    divertor,
    fwbs,
    primary_pumping,
)
from processax.process.models.blankets.hcpb import (
    calculate_centrepost_neutronics_spherical_tokamak_superconducting,
    calculate_component_masses,
    calculate_divertor_surface_and_plate_mass_double_null,
    calculate_divertor_surface_and_plate_mass_single_null,
    calculate_first_wall_radiation_powers,
    calculate_fw_coolant_void_fractions,
    calculate_nuclear_heating_magnets_conventional,
    calculate_nuclear_heating_magnets_spherical_tokamak,
    calculate_nuclear_heating_renormalisation_double_null_conventional,
    calculate_nuclear_heating_renormalisation_double_null_spherical_tokamak,
    calculate_nuclear_heating_renormalisation_single_null_conventional,
    calculate_nuclear_heating_renormalisation_single_null_spherical_tokamak,
    calculate_pumping_power_mechanical_with_pressure_drop,
    nuclear_heating_blanket,
    nuclear_heating_fw,
    nuclear_heating_shield_conventional,
    nuclear_heating_shield_spherical_tokamak,
)


FirstWallCoolantVoidFractions = fwbs.function(
    calculate_fw_coolant_void_fractions,
    "f_a_fw_coolant_inboard",
    "f_a_fw_coolant_outboard",
)


# Divertor surface and plate mass, by `n_divertors`.


DivertorSurfaceAndPlateMassSingleNull = divertor.function(
    calculate_divertor_surface_and_plate_mass_single_null,
    "a_div_surface_total",
    "m_div_plate",
)


DivertorSurfaceAndPlateMassDoubleNull = divertor.function(
    calculate_divertor_surface_and_plate_mass_double_null,
    "a_div_surface_total",
    "m_div_plate",
)


ComponentMasses = fwbs.function(
    calculate_component_masses,
    "m_fw_blkt_div_coolant_total",
    "fwclfr",
    "whtshld",
    "wpenshld",
    "vol_fw_total",
    "m_fw_total",
    "fw_armour_vol",
    "fw_armour_mass",
    "f_vol_blkt_li4sio4",
    "f_vol_blkt_tibe12",
    "m_blkt_tibe12",
    "m_blkt_li4sio4",
    "m_blkt_beryllium",
    "m_blkt_li2o",
    "f_vol_blkt_steel",
    "m_blkt_steel_total",
    "m_blkt_total",
    "armour_fw_bl_mass",
)


# Magnet nuclear heating: conventional or spherical tokamak.


NuclearHeatingMagnetsConventional = ccfe_hcpb.function(
    calculate_nuclear_heating_magnets_conventional,
    "armour_density",
    "fw_density",
    "blanket_density",
    "shield_density",
    "vv_density",
    "x_blanket",
    "x_shield",
    "tfc_nuc_heating",
    "p_tf_nuclear_heat_mw_unnormalised",
)


NuclearHeatingMagnetsSphericalTokamak = ccfe_hcpb.function(
    calculate_nuclear_heating_magnets_spherical_tokamak,
    "armour_density",
    "fw_density",
    "blanket_density",
    "shield_density",
    "vv_density",
    "x_blanket",
    "x_shield",
    "tfc_nuc_heating",
    "p_tf_nuclear_heat_mw_unnormalised",
)


NuclearHeatingFw = ccfe_hcpb.function(
    nuclear_heating_fw,
    "p_fw_nuclear_heat_total_mw_unnormalised",
)


NuclearHeatingBlanket = ccfe_hcpb.function(
    nuclear_heating_blanket,
    "p_blkt_nuclear_heat_total_mw_unnormalised",
    "exp_blanket",
)


# Shield nuclear heating: conventional or spherical tokamak.


NuclearHeatingShieldConventional = ccfe_hcpb.function(
    nuclear_heating_shield_conventional,
    "p_shld_nuclear_heat_mw_unnormalised",
    "exp_shield1",
    "exp_shield2",
    "shld_u_nuc_heating",
)


NuclearHeatingShieldSphericalTokamak = ccfe_hcpb.function(
    nuclear_heating_shield_spherical_tokamak,
    "p_shld_nuclear_heat_mw_unnormalised",
    "exp_shield1",
    "exp_shield2",
    "shld_u_nuc_heating",
)


# Centrepost neutronics of a spherical tokamak; a machine without a centrepost states them.


CentrepostNeutronicsSphericalTokamakSuperconducting = ccfe_hcpb.function(
    calculate_centrepost_neutronics_spherical_tokamak_superconducting,
    "f_geom_cp",
    V.fwbs.neut_flux_cp,
    V.fwbs.pnuc_cp_tf,
    "p_cp_shield_nuclear_heat_mw_fit",
    V.fwbs.pnuc_cp,
)


# Renormalised nuclear heating, by `n_divertors`: conventional or spherical tokamak.


NuclearHeatingRenormalisationSingleNullConventional = ccfe_hcpb.function(
    calculate_nuclear_heating_renormalisation_single_null_conventional,
    "pnuc_tot_blk_sector",
    V.fwbs.p_fw_nuclear_heat_total_mw,
    V.fwbs.p_blkt_nuclear_heat_total_mw,
    V.fwbs.p_shld_nuclear_heat_mw,
    V.fwbs.p_tf_nuclear_heat_mw,
    V.fwbs.p_blkt_multiplication_mw,
)


NuclearHeatingRenormalisationDoubleNullConventional = ccfe_hcpb.function(
    calculate_nuclear_heating_renormalisation_double_null_conventional,
    "pnuc_tot_blk_sector",
    V.fwbs.p_fw_nuclear_heat_total_mw,
    V.fwbs.p_blkt_nuclear_heat_total_mw,
    V.fwbs.p_shld_nuclear_heat_mw,
    V.fwbs.p_tf_nuclear_heat_mw,
    V.fwbs.p_blkt_multiplication_mw,
)


NuclearHeatingRenormalisationSingleNullSphericalTokamak = ccfe_hcpb.function(
    calculate_nuclear_heating_renormalisation_single_null_spherical_tokamak,
    "pnuc_tot_blk_sector",
    V.fwbs.p_fw_nuclear_heat_total_mw,
    V.fwbs.p_blkt_nuclear_heat_total_mw,
    V.fwbs.p_shld_nuclear_heat_mw,
    V.fwbs.p_tf_nuclear_heat_mw,
    V.fwbs.p_cp_shield_nuclear_heat_mw,
    V.fwbs.p_blkt_multiplication_mw,
)


NuclearHeatingRenormalisationDoubleNullSphericalTokamak = ccfe_hcpb.function(
    calculate_nuclear_heating_renormalisation_double_null_spherical_tokamak,
    "pnuc_tot_blk_sector",
    V.fwbs.p_fw_nuclear_heat_total_mw,
    V.fwbs.p_blkt_nuclear_heat_total_mw,
    V.fwbs.p_shld_nuclear_heat_mw,
    V.fwbs.p_tf_nuclear_heat_mw,
    V.fwbs.p_cp_shield_nuclear_heat_mw,
    V.fwbs.p_blkt_multiplication_mw,
)


FirstWallRadiationPowers = fwbs.function(
    calculate_first_wall_radiation_powers,
    "p_fw_hcd_rad_total_mw",
    "p_fw_rad_total_mw",
    "psurffwo",
    "psurffwi",
)


PumpingPowerMechanicalWithPressureDrop = primary_pumping.function(
    calculate_pumping_power_mechanical_with_pressure_drop,
    "p_fw_blkt_coolant_pump_mw",
    V.heat_transport.p_shld_coolant_pump_mw,
    V.heat_transport.p_div_coolant_pump_mw,
)
