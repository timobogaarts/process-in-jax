"""Stellarator S2: blanket and shield nuclear heating, and detailed power flow through the first wall, blanket and shield."""

import jax.numpy as jnp


def calculate_exponential_attenuation_blanket_shield_power(
    p_neutron_total_mw,
    pnucloss,
    f_p_blkt_multiplication,
    f_a_blkt_cooling_channels,
    fblli2o,
    fblbe,
    dr_blkt_outboard,
):
    """Blanket and shield power (MW) from one exponential-attenuation formula, shield heating as the remainder.

    Returns `(p_blkt_multiplication_mw, p_blkt_nuclear_heat_total_mw, p_shld_nuclear_heat_mw)`. The `pnuc_cp` input is zero, as in PROCESS.
    """
    pnuc_cp = 0.0  # local-intermediate, see docstring
    pneut2 = (p_neutron_total_mw - pnucloss - pnuc_cp) * f_p_blkt_multiplication
    p_blkt_multiplication_mw = pneut2 - (p_neutron_total_mw - pnucloss - pnuc_cp)

    decaybl = 0.075 / (1.0 - f_a_blkt_cooling_channels - fblli2o - fblbe)
    p_blkt_nuclear_heat_total_mw = pneut2 * (1.0 - jnp.exp(-dr_blkt_outboard / decaybl))

    p_shld_nuclear_heat_mw = pneut2 - p_blkt_nuclear_heat_total_mw

    return p_blkt_multiplication_mw, p_blkt_nuclear_heat_total_mw, p_shld_nuclear_heat_mw


def _detailed_powerflow_core(
    p_neutron_total_mw,
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    pnucloss,
    a_fw_inboard,
    a_fw_outboard,
    a_fw_total,
    p_plasma_rad_mw,
    fhole,
    dr_fw_inboard,
    dr_fw_outboard,
    radius_fw_channel,
    declfw,
    dr_blkt_inboard,
    dr_blkt_outboard,
    declblkt,
    f_p_blkt_coolant_pump_total_heat,
    f_p_blkt_multiplication,
    declshld,
    dr_shld_inboard,
    dr_shld_outboard,
):
    """Power flow (MW) through the first wall, blanket and shield, shared by the coolant-pumping variants.

    Returns the twelve outputs that do not depend on the pumping model, then the eight locals the pumping formulas need.
    The CoolProp-gated coolant outlet temperature is not implemented.

    `p_div_rad_total_mw` is never written on this path, so it is read as PROCESS does, its default `0.0`. This is a known upstream defect, kept on purpose.
    """
    pnuc_cp = 0.0  # local-intermediate, see docstring
    p_div_nuclear_heat_total_mw = p_neutron_total_mw * f_ster_div_single
    p_fw_hcd_nuclear_heat_mw = p_neutron_total_mw * f_a_fw_outboard_hcd
    pnucfwbs = (
        p_neutron_total_mw
        - p_div_nuclear_heat_total_mw
        - pnucloss
        - pnuc_cp
        - p_fw_hcd_nuclear_heat_mw
    )
    pnucfwbsi = pnucfwbs * a_fw_inboard / a_fw_total
    pnucfwbso = pnucfwbs * a_fw_outboard / a_fw_total

    p_fw_hcd_rad_total_mw = p_plasma_rad_mw * f_a_fw_outboard_hcd
    pradloss = p_plasma_rad_mw * fhole

    # `p_div_rad_total_mw` is never written on this path, so it is the literal 0.0.
    p_div_rad_total_mw = 0.0
    p_fw_rad_total_mw = (
        p_plasma_rad_mw - p_div_rad_total_mw - pradloss - p_fw_hcd_rad_total_mw
    )

    bfwi = 0.5 * dr_fw_inboard
    bfwo = 0.5 * dr_fw_outboard

    f_a_fw_coolant_inboard = radius_fw_channel * radius_fw_channel / (bfwi * bfwi)
    f_a_fw_coolant_outboard = radius_fw_channel * radius_fw_channel / (bfwo * bfwo)

    decayfwi = declfw
    decayfwo = declfw

    psurffwi = p_fw_rad_total_mw * a_fw_inboard / a_fw_total
    psurffwo = p_fw_rad_total_mw * a_fw_outboard / a_fw_total

    p_fw_inboard_nuclear_heat_mw = pnucfwbsi * (1.0 - jnp.exp(-2.0 * bfwi / decayfwi))
    p_fw_outboard_nuclear_heat_mw = pnucfwbso * (1.0 - jnp.exp(-2.0 * bfwo / decayfwo))

    pnucbsi = pnucfwbsi - p_fw_inboard_nuclear_heat_mw
    pnucbso = pnucfwbso - p_fw_outboard_nuclear_heat_mw

    decaybzi = declblkt
    decaybzo = declblkt

    pnucbzi = pnucbsi * (1.0 - jnp.exp(-dr_blkt_inboard / decaybzi))
    pnucbzo = pnucbso * (1.0 - jnp.exp(-dr_blkt_outboard / decaybzo))

    p_blkt_multiplication_mw = f_p_blkt_coolant_pump_total_heat * (
        pnucbzi * f_p_blkt_multiplication + pnucbzo
    ) * (f_p_blkt_multiplication - 1.0) + (pnucbzi + pnucbzo) * (
        f_p_blkt_multiplication - 1.0
    )

    p_fw_nuclear_heat_total_mw = (
        p_fw_inboard_nuclear_heat_mw + p_fw_outboard_nuclear_heat_mw
    )
    p_blkt_nuclear_heat_total_mw = (pnucbzi + pnucbzo) * f_p_blkt_multiplication

    pnucsi = pnucbsi - pnucbzi + (pnucloss + pradloss) * a_fw_inboard / a_fw_total
    pnucso = pnucbso - pnucbzo + (pnucloss + pradloss) * a_fw_outboard / a_fw_total

    decayshldi = declshld
    decayshldo = declshld

    pnucshldi = pnucsi * (1.0 - jnp.exp(-dr_shld_inboard / decayshldi))
    pnucshldo = pnucso * (1.0 - jnp.exp(-dr_shld_outboard / decayshldo))

    p_shld_nuclear_heat_mw = pnucshldi + pnucshldo

    # SUPERCONDUCTING branch only.
    p_tf_nuclear_heat_mw = pnucsi + pnucso - pnucshldi - pnucshldo

    return (
        p_div_nuclear_heat_total_mw,
        p_fw_hcd_nuclear_heat_mw,
        p_fw_hcd_rad_total_mw,
        pradloss,
        p_fw_rad_total_mw,
        f_a_fw_coolant_inboard,
        f_a_fw_coolant_outboard,
        p_fw_nuclear_heat_total_mw,
        p_blkt_multiplication_mw,
        p_blkt_nuclear_heat_total_mw,
        p_shld_nuclear_heat_mw,
        p_tf_nuclear_heat_mw,
        p_fw_inboard_nuclear_heat_mw,
        p_fw_outboard_nuclear_heat_mw,
        psurffwi,
        psurffwo,
        pnucbzi,
        pnucbzo,
        pnucshldi,
        pnucshldo,
    )


def calculate_detailed_powerflow_blanket_shield_power(
    p_neutron_total_mw,
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    pnucloss,
    a_fw_inboard,
    a_fw_outboard,
    a_fw_total,
    p_plasma_rad_mw,
    fhole,
    dr_fw_inboard,
    dr_fw_outboard,
    radius_fw_channel,
    declfw,
    dr_blkt_inboard,
    dr_blkt_outboard,
    declblkt,
    f_p_fw_coolant_pump_total_heat,
    p_beam_orbit_loss_mw,
    f_p_blkt_coolant_pump_total_heat,
    f_p_blkt_multiplication,
    declshld,
    dr_shld_inboard,
    dr_shld_outboard,
    f_p_shld_coolant_pump_total_heat,
    p_plasma_separatrix_mw,
    f_p_div_coolant_pump_total_heat,
):
    """Power flow (MW) with fixed-fraction coolant pumping (`FRACTION_OF_HEAT`): the core plus four pumping powers."""
    (
        p_div_nuclear_heat_total_mw,
        p_fw_hcd_nuclear_heat_mw,
        p_fw_hcd_rad_total_mw,
        pradloss,
        p_fw_rad_total_mw,
        f_a_fw_coolant_inboard,
        f_a_fw_coolant_outboard,
        p_fw_nuclear_heat_total_mw,
        p_blkt_multiplication_mw,
        p_blkt_nuclear_heat_total_mw,
        p_shld_nuclear_heat_mw,
        p_tf_nuclear_heat_mw,
        p_fw_inboard_nuclear_heat_mw,
        p_fw_outboard_nuclear_heat_mw,
        psurffwi,
        psurffwo,
        pnucbzi,
        pnucbzo,
        pnucshldi,
        pnucshldo,
    ) = _detailed_powerflow_core(
        p_neutron_total_mw,
        f_ster_div_single,
        f_a_fw_outboard_hcd,
        pnucloss,
        a_fw_inboard,
        a_fw_outboard,
        a_fw_total,
        p_plasma_rad_mw,
        fhole,
        dr_fw_inboard,
        dr_fw_outboard,
        radius_fw_channel,
        declfw,
        dr_blkt_inboard,
        dr_blkt_outboard,
        declblkt,
        f_p_blkt_coolant_pump_total_heat,
        f_p_blkt_multiplication,
        declshld,
        dr_shld_inboard,
        dr_shld_outboard,
    )

    # FRACTION_OF_HEAT branch only.
    p_fw_coolant_pump_mw = f_p_fw_coolant_pump_total_heat * (
        p_fw_inboard_nuclear_heat_mw
        + p_fw_outboard_nuclear_heat_mw
        + psurffwi
        + psurffwo
        + p_beam_orbit_loss_mw
    )
    p_blkt_coolant_pump_mw = f_p_blkt_coolant_pump_total_heat * (
        pnucbzi * f_p_blkt_multiplication + pnucbzo * f_p_blkt_multiplication
    )

    p_shld_coolant_pump_mw = f_p_shld_coolant_pump_total_heat * (pnucshldi + pnucshldo)
    # Second read of `p_div_rad_total_mw`, kept at 0.0 as in PROCESS.
    p_div_rad_total_mw = 0.0
    p_div_coolant_pump_mw = f_p_div_coolant_pump_total_heat * (
        p_plasma_separatrix_mw + p_div_nuclear_heat_total_mw + p_div_rad_total_mw
    )

    return (
        p_div_nuclear_heat_total_mw,
        p_fw_hcd_nuclear_heat_mw,
        p_fw_hcd_rad_total_mw,
        pradloss,
        p_fw_rad_total_mw,
        f_a_fw_coolant_inboard,
        f_a_fw_coolant_outboard,
        p_fw_nuclear_heat_total_mw,
        p_blkt_multiplication_mw,
        p_blkt_nuclear_heat_total_mw,
        p_fw_coolant_pump_mw,
        p_blkt_coolant_pump_mw,
        p_shld_nuclear_heat_mw,
        p_shld_coolant_pump_mw,
        p_div_coolant_pump_mw,
        p_tf_nuclear_heat_mw,
    )


def calculate_detailed_powerflow_blanket_shield_power_user_input_pumping(
    p_neutron_total_mw,
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    pnucloss,
    a_fw_inboard,
    a_fw_outboard,
    a_fw_total,
    p_plasma_rad_mw,
    fhole,
    dr_fw_inboard,
    dr_fw_outboard,
    radius_fw_channel,
    declfw,
    dr_blkt_inboard,
    dr_blkt_outboard,
    declblkt,
    f_p_blkt_coolant_pump_total_heat,
    f_p_blkt_multiplication,
    declshld,
    dr_shld_inboard,
    dr_shld_outboard,
):
    """Power flow (MW) with user-input coolant pumping: the core alone.

    The four pumping powers are boundary inputs on this arm.
    """
    return _detailed_powerflow_core(
        p_neutron_total_mw,
        f_ster_div_single,
        f_a_fw_outboard_hcd,
        pnucloss,
        a_fw_inboard,
        a_fw_outboard,
        a_fw_total,
        p_plasma_rad_mw,
        fhole,
        dr_fw_inboard,
        dr_fw_outboard,
        radius_fw_channel,
        declfw,
        dr_blkt_inboard,
        dr_blkt_outboard,
        declblkt,
        f_p_blkt_coolant_pump_total_heat,
        f_p_blkt_multiplication,
        declshld,
        dr_shld_inboard,
        dr_shld_outboard,
    )[:12]
