"""Thermal power balance and cryogenic loads: component thermal powers, plant thermal efficiency and cryogenic plant loads."""

import jax.numpy as jnp

from processax.process.models import constants


def eta_turbine_ccfe_hcpb_value():
    """Turbine efficiency: the CCFE HCPB reference value, a constant."""
    return 0.411e0


def eta_turbine_ccfe_hcpb_value_with_divertor(delta_eta):
    """Turbine efficiency: the CCFE HCPB reference value less the divertor-heat penalty."""
    return 0.411e0 - delta_eta


def eta_turbine_steam_rankine_cycle(temp_blkt_coolant_out, delta_eta):
    """Turbine efficiency for a steam Rankine cycle, from a log fit in the turbine inlet temperature."""
    return (
        0.1802e0
        * jnp.log(temp_turbine_coolant_in_from_blanket_coolant(temp_blkt_coolant_out))
        - 0.7823e0
        - delta_eta
    )


def eta_turbine_supercritical_co2(temp_blkt_coolant_out):
    """Turbine efficiency for a supercritical CO2 Brayton cycle, from a log fit in the blanket coolant outlet temperature."""
    return (
        0.4347e0
        * jnp.log(temp_turbine_coolant_in_from_blanket_coolant(temp_blkt_coolant_out))
        - 2.5043e0
    )


def temp_turbine_coolant_in_from_blanket_coolant(temp_blkt_coolant_out):
    """Turbine inlet temperature (K): 20 K below the blanket coolant outlet temperature."""
    return temp_blkt_coolant_out - 20.0e0


def temp_turbine_coolant_in_from_liquid_breeder(outlet_temp_liq):
    """Turbine inlet temperature (K) for the supercritical CO2 liquid-breeder secondary cycle, from the breeder outlet temperature."""
    return outlet_temp_liq - 20.0e0


def etath_liq_supercritical_co2(outlet_temp_liq):
    """Liquid-breeder thermal efficiency for a supercritical CO2 secondary cycle."""
    return (
        0.4347e0 * jnp.log(temp_turbine_coolant_in_from_liquid_breeder(outlet_temp_liq))
        - 2.5043e0
    )


def calculate_p_shld_heat_deposited_mw(
    p_cp_shield_nuclear_heat_mw, p_shld_nuclear_heat_mw, p_shld_coolant_pump_mw
):
    """Heat deposited in the shield (MW)."""
    return p_cp_shield_nuclear_heat_mw + p_shld_nuclear_heat_mw + p_shld_coolant_pump_mw


def calculate_p_div_heat_deposited_mw(
    p_plasma_separatrix_mw,
    p_div_nuclear_heat_total_mw,
    p_div_rad_total_mw,
    p_div_coolant_pump_mw,
):
    """Heat deposited in the divertor (MW)."""
    return (
        p_plasma_separatrix_mw
        + (p_div_nuclear_heat_total_mw + p_div_rad_total_mw)
        + p_div_coolant_pump_mw
    )


def calculate_p_fw_heat_deposited_mw(
    p_fw_nuclear_heat_total_mw,
    p_fw_rad_total_mw,
    p_fw_coolant_pump_mw,
    p_beam_orbit_loss_mw,
    p_fw_alpha_mw,
    p_beam_shine_through_mw,
):
    """Heat deposited in the first wall (MW)."""
    return (
        p_fw_nuclear_heat_total_mw
        + p_fw_rad_total_mw
        + p_fw_coolant_pump_mw
        + p_beam_orbit_loss_mw
        + p_fw_alpha_mw
        + p_beam_shine_through_mw
    )


def coolant_pump_powers(
    p_fw_blkt_coolant_pump_mw,
    p_shld_coolant_pump_mw,
    p_div_coolant_pump_mw,
    p_blkt_breeder_pump_mw,
    eta_coolant_pump_electric,
    p_hcd_electric_total_mw,
    p_hcd_injected_total_mw,
):
    """Coolant pump electric powers and totals, and the heating and current drive electric loss (MW)."""
    p_fw_blkt_coolant_pump_elec_mw = p_fw_blkt_coolant_pump_mw / eta_coolant_pump_electric
    p_shld_coolant_pump_elec_mw    = p_shld_coolant_pump_mw / eta_coolant_pump_electric
    p_div_coolant_pump_elec_mw     = p_div_coolant_pump_mw / eta_coolant_pump_electric
    p_blkt_breeder_pump_elec_mw    = p_blkt_breeder_pump_mw / eta_coolant_pump_electric
    p_coolant_pump_total_mw = (
        p_fw_blkt_coolant_pump_mw + p_blkt_breeder_pump_mw + p_shld_coolant_pump_mw + p_div_coolant_pump_mw
    )
    p_coolant_pump_elec_total_mw = (
        p_fw_blkt_coolant_pump_elec_mw
        + p_blkt_breeder_pump_elec_mw
        + p_shld_coolant_pump_elec_mw
        + p_div_coolant_pump_elec_mw
    )
    return (
        p_fw_blkt_coolant_pump_elec_mw,
        p_shld_coolant_pump_elec_mw,
        p_div_coolant_pump_elec_mw,
        p_blkt_breeder_pump_elec_mw,
        p_coolant_pump_total_mw,
        p_coolant_pump_elec_total_mw,
        p_coolant_pump_elec_total_mw - p_coolant_pump_total_mw,
        p_hcd_electric_total_mw - p_hcd_injected_total_mw,
    )


def _p_fw_blkt_heat_deposited_mw(
    p_fw_nuclear_heat_total_mw,
    p_fw_rad_total_mw,
    p_blkt_nuclear_heat_total_mw,
    p_fw_blkt_coolant_pump_mw,
    p_beam_orbit_loss_mw,
    p_fw_alpha_mw,
    p_beam_shine_through_mw,
):
    return (
        p_fw_nuclear_heat_total_mw
        + p_fw_rad_total_mw
        + p_blkt_nuclear_heat_total_mw
        + p_fw_blkt_coolant_pump_mw
        + p_beam_orbit_loss_mw
        + p_fw_alpha_mw
        + p_beam_shine_through_mw
    )


def blanket_heat_solid_breeder(
    p_fw_nuclear_heat_total_mw,
    p_fw_rad_total_mw,
    p_blkt_nuclear_heat_total_mw,
    p_fw_blkt_coolant_pump_mw,
    p_beam_orbit_loss_mw,
    p_fw_alpha_mw,
    p_beam_shine_through_mw,
):
    """Single-coolant solid-breeder blanket: (liquid breeder heat, first-wall and blanket heat) deposited (MW)."""
    return 0.0, _p_fw_blkt_heat_deposited_mw(
        p_fw_nuclear_heat_total_mw, p_fw_rad_total_mw, p_blkt_nuclear_heat_total_mw, p_fw_blkt_coolant_pump_mw,
        p_beam_orbit_loss_mw, p_fw_alpha_mw, p_beam_shine_through_mw)


def blanket_heat_liquid_breeder(
    p_fw_nuclear_heat_total_mw,
    p_fw_rad_total_mw,
    p_blkt_nuclear_heat_total_mw,
    p_fw_blkt_coolant_pump_mw,
    p_beam_orbit_loss_mw,
    p_fw_alpha_mw,
    p_beam_shine_through_mw,
    p_blkt_breeder_pump_mw,
):
    """Single-coolant liquid-metal-breeder blanket: (liquid breeder heat, first-wall and blanket heat) deposited (MW);
    the breeder pump power is deposited in the breeder."""
    return p_blkt_breeder_pump_mw, p_blkt_breeder_pump_mw + _p_fw_blkt_heat_deposited_mw(
        p_fw_nuclear_heat_total_mw, p_fw_rad_total_mw, p_blkt_nuclear_heat_total_mw, p_fw_blkt_coolant_pump_mw,
        p_beam_orbit_loss_mw, p_fw_alpha_mw, p_beam_shine_through_mw)


def blanket_heat_dual_coolant(
    p_fw_nuclear_heat_total_mw,
    p_fw_rad_total_mw,
    p_blkt_nuclear_heat_total_mw,
    p_fw_blkt_coolant_pump_mw,
    p_beam_orbit_loss_mw,
    p_fw_alpha_mw,
    p_beam_shine_through_mw,
    p_blkt_breeder_pump_mw,
    f_nuc_pow_bz_liq,
):
    """Dual-coolant blanket: (liquid breeder heat, first-wall and blanket heat) deposited (MW); the breeder takes its
    share `f_nuc_pow_bz_liq` of the blanket nuclear heat and the breeder pump power."""
    liquid = p_blkt_nuclear_heat_total_mw * f_nuc_pow_bz_liq + p_blkt_breeder_pump_mw
    return liquid, p_blkt_breeder_pump_mw + _p_fw_blkt_heat_deposited_mw(
        p_fw_nuclear_heat_total_mw, p_fw_rad_total_mw, p_blkt_nuclear_heat_total_mw, p_fw_blkt_coolant_pump_mw,
        p_beam_orbit_loss_mw, p_fw_alpha_mw, p_beam_shine_through_mw)


def component_heat_deposited(
    p_fw_nuclear_heat_total_mw,
    p_fw_rad_total_mw,
    p_fw_coolant_pump_mw,
    p_beam_orbit_loss_mw,
    p_fw_alpha_mw,
    p_beam_shine_through_mw,
    p_blkt_nuclear_heat_total_mw,
    p_blkt_coolant_pump_mw,
    p_cp_shield_nuclear_heat_mw,
    p_shld_nuclear_heat_mw,
    p_shld_coolant_pump_mw,
    p_plasma_separatrix_mw,
    p_div_nuclear_heat_total_mw,
    p_div_rad_total_mw,
    p_div_coolant_pump_mw,
):
    """Heat deposited in the first wall, blanket, shield and divertor (MW)."""
    return (
        calculate_p_fw_heat_deposited_mw(
            p_fw_nuclear_heat_total_mw, p_fw_rad_total_mw, p_fw_coolant_pump_mw, p_beam_orbit_loss_mw,
            p_fw_alpha_mw, p_beam_shine_through_mw),
        p_blkt_nuclear_heat_total_mw + p_blkt_coolant_pump_mw,
        calculate_p_shld_heat_deposited_mw(p_cp_shield_nuclear_heat_mw, p_shld_nuclear_heat_mw, p_shld_coolant_pump_mw),
        calculate_p_div_heat_deposited_mw(
            p_plasma_separatrix_mw, p_div_nuclear_heat_total_mw, p_div_rad_total_mw, p_div_coolant_pump_mw),
    )


def shield_heat_primary(p_shld_heat_deposited_mw):
    """(Primary, secondary) shield heat (MW) when the primary circuit cools the shield: all of it is converted."""
    return p_shld_heat_deposited_mw, 0.0


def shield_heat_secondary(p_shld_heat_deposited_mw):
    """(Primary, secondary) shield heat (MW) when the shield has its own circuit: none of it is converted."""
    return 0.0, p_shld_heat_deposited_mw


def primary_heat_divertor_secondary(p_fw_blkt_heat_deposited_mw, p_shld_primary_heat_mw, p_div_heat_deposited_mw):
    """(Primary heat, divertor secondary heat) (MW): the divertor heat is not converted."""
    return p_fw_blkt_heat_deposited_mw + p_shld_primary_heat_mw, p_div_heat_deposited_mw


def primary_heat_divertor_primary(p_fw_blkt_heat_deposited_mw, p_shld_primary_heat_mw, p_div_heat_deposited_mw):
    """(Primary heat, divertor secondary heat) (MW): the divertor heat is converted with the rest."""
    return p_fw_blkt_heat_deposited_mw + p_shld_primary_heat_mw + p_div_heat_deposited_mw, 0.0


def secondary_heat(p_plant_primary_heat_mw, p_div_heat_deposited_mw, p_fw_hcd_nuclear_heat_mw, p_fw_hcd_rad_total_mw):
    """Divertor share of the primary heat (-), heating secondary heat (MW), and the number of primary heat exchangers
    (one per GW)."""
    return (
        p_div_heat_deposited_mw / p_plant_primary_heat_mw,
        p_fw_hcd_nuclear_heat_mw + p_fw_hcd_rad_total_mw,
        jnp.ceil(p_plant_primary_heat_mw / 1000.0e0),
    )


def divertor_efficiency_correction(f_p_div_primary_heat):
    """Turbine efficiency correction for the divertor heat in the primary `delta_eta` (-)."""
    return 0.339e0 * f_p_div_primary_heat


def calculate_cryo_q_loads_superconducting_tf(
    tfcryoarea,
    coldmass,
    ensxpfm,
    t_plant_pulse_plasma_present,
    c_tf_turn,
    n_tf_coils,
    qnuc,
):
    """Cryogenic load terms (W) for a superconducting TF coil, including the TF surface and turn current."""
    qss = 4.3e-4 * coldmass + 2.0e0 * tfcryoarea
    qac = 1.0e3 * ensxpfm / t_plant_pulse_plasma_present
    qcl = 13.6e-3 * n_tf_coils * c_tf_turn
    return qss, qac, qcl, 0.45e0 * (qss + qnuc + qac + qcl)


def calculate_cryo_q_loads_resistive_tf(
    coldmass, ensxpfm, t_plant_pulse_plasma_present, qnuc
):
    """Cryogenic load terms (W) for a resistive TF coil: the cold mass alone and zero current leads."""
    qss = 4.3e-4 * coldmass
    qac = 1.0e3 * ensxpfm / t_plant_pulse_plasma_present
    qcl = 0.0e0
    return qss, qac, qcl, 0.45e0 * (qss + qnuc + qac + qcl)


def calculate_helpow(qss, qnuc, qac, qcl, qmisc):
    """Total helium heat removal at cryogenic temperature (W), clipped at zero."""
    return jnp.maximum(0.0e0, qmisc + qss + qnuc + qac + qcl)


def calculate_cryo_plant_loads_active(
    eff_tf_cryo,
    temp_tf_cryo,
    temp_cp_coolant_inlet,
    qss,
    qac,
    qcl,
    qmisc,
    qnuc,
):
    """Cryogenic plant loads when the cryogenic loads apply, for a non-aluminium TF coil."""
    helpow = calculate_helpow(qss, qnuc, qac, qcl, qmisc)
    p_cryo_plant_electric_mw = (
        1.0e-6
        * (constants.TEMP_ROOM - temp_tf_cryo)
        / (eff_tf_cryo * temp_tf_cryo)
        * helpow
    )
    return (
        helpow,
        p_cryo_plant_electric_mw,
        *_cryo_cool_req_no_aluminium(helpow, temp_tf_cryo, temp_cp_coolant_inlet),
    )


def calculate_cryo_plant_loads_inactive(temp_tf_cryo, temp_cp_coolant_inlet):
    """Cryogenic plant loads when the cryogenic loads do not apply: all zero."""
    return (
        0.0e0,
        0.0e0,
        *_cryo_cool_req_no_aluminium(0.0e0, temp_tf_cryo, temp_cp_coolant_inlet),
    )


def _cryo_cool_req_no_aluminium(helpow, temp_tf_cryo, temp_cp_coolant_inlet):
    """Aluminium-coil heat load (W) and cryogenic cooling requirement for a non-aluminium TF coil.

    Returns (helpow_cryal, cryo_cool_req).
    """
    helpow_cryal = 0.0e0
    cryo_cool_req = (
        helpow * ((293 / temp_tf_cryo) - 1) / ((293 / 4.5) - 1)
        + helpow_cryal * ((293 / temp_cp_coolant_inlet) - 1) / ((293 / 4.5) - 1)
    ) / 1.0e3
    return helpow_cryal, cryo_cool_req


def calculate_p_fw_div_heat_deposited_mw_summed(
    p_fw_nuclear_heat_total_mw,
    p_fw_rad_total_mw,
    p_fw_coolant_pump_mw,
    p_beam_orbit_loss_mw,
    p_fw_alpha_mw,
    p_beam_shine_through_mw,
    p_plasma_separatrix_mw,
    p_div_nuclear_heat_total_mw,
    p_div_rad_total_mw,
    p_div_coolant_pump_mw,
):
    """Sum of the first-wall and divertor deposited heat (MW)."""
    return calculate_p_fw_heat_deposited_mw(
        p_fw_nuclear_heat_total_mw,
        p_fw_rad_total_mw,
        p_fw_coolant_pump_mw,
        p_beam_orbit_loss_mw,
        p_fw_alpha_mw,
        p_beam_shine_through_mw,
    ) + calculate_p_div_heat_deposited_mw(
        p_plasma_separatrix_mw,
        p_div_nuclear_heat_total_mw,
        p_div_rad_total_mw,
        p_div_coolant_pump_mw,
    )


def calculate_p_fw_blkt_coolant_pump_mw_summed(
    p_fw_coolant_pump_mw, p_blkt_coolant_pump_mw
):
    """Sum of the first-wall and blanket coolant pump powers (MW)."""
    return p_fw_coolant_pump_mw + p_blkt_coolant_pump_mw


def calculate_cryo_qnuc_when_computed(p_tf_nuclear_heat_mw):
    """Nuclear heat load on the cryogenics `qnuc` (W), from the TF coil nuclear heating alone."""
    return 1.0e6 * p_tf_nuclear_heat_mw

