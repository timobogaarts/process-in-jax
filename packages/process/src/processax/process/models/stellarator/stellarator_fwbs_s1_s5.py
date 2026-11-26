"""Stellarator first-wall and blanket geometry (S1), and cryostat and vacuum-vessel geometry (S5)."""

import jax.numpy as jnp


def calculate_fw_blanket_shield_geometry_no_powerflow(
    abktflnc,
    pflux_fw_neutron_mw,
    life_plant,
    a_fw_total,
    rminor,
    dr_fw_plasma_gap_inboard,
    dr_fw_inboard,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    a_plasma_surface,
    fhole,
    dr_blkt_inboard,
    dr_blkt_outboard,
    fvolsi,
    fvolso,
    dr_shld_inboard,
    dr_shld_outboard,
    p_neutron_total_mw,
    neutron_peakfactor,
):
    """First-wall and blanket geometry with no power-flow arm: the blanket area loses only the holes."""
    return _fw_blanket_shield_geometry(
        abktflnc,
        pflux_fw_neutron_mw,
        life_plant,
        a_fw_total,
        rminor,
        dr_fw_plasma_gap_inboard,
        dr_fw_inboard,
        dr_fw_plasma_gap_outboard,
        dr_fw_outboard,
        a_plasma_surface,
        fhole,
        1.0 - fhole,
        dr_blkt_inboard,
        dr_blkt_outboard,
        fvolsi,
        fvolso,
        dr_shld_inboard,
        dr_shld_outboard,
        p_neutron_total_mw,
        neutron_peakfactor,
    )


def calculate_fw_blanket_shield_geometry_with_powerflow(
    abktflnc,
    pflux_fw_neutron_mw,
    life_plant,
    a_fw_total,
    rminor,
    dr_fw_plasma_gap_inboard,
    dr_fw_inboard,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    a_plasma_surface,
    fhole,
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    dr_blkt_inboard,
    dr_blkt_outboard,
    fvolsi,
    fvolso,
    dr_shld_inboard,
    dr_shld_outboard,
    p_neutron_total_mw,
    neutron_peakfactor,
):
    """First-wall and blanket geometry with the power-flow arm: the blanket area also loses the divertor and HCD ports."""
    return _fw_blanket_shield_geometry(
        abktflnc,
        pflux_fw_neutron_mw,
        life_plant,
        a_fw_total,
        rminor,
        dr_fw_plasma_gap_inboard,
        dr_fw_inboard,
        dr_fw_plasma_gap_outboard,
        dr_fw_outboard,
        a_plasma_surface,
        fhole,
        1.0 - fhole - f_ster_div_single - f_a_fw_outboard_hcd,
        dr_blkt_inboard,
        dr_blkt_outboard,
        fvolsi,
        fvolso,
        dr_shld_inboard,
        dr_shld_outboard,
        p_neutron_total_mw,
        neutron_peakfactor,
    )


def _fw_blanket_shield_geometry(
    abktflnc,
    pflux_fw_neutron_mw,
    life_plant,
    a_fw_total,
    rminor,
    dr_fw_plasma_gap_inboard,
    dr_fw_inboard,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    a_plasma_surface,
    fhole,
    f_a_blkt_covered,
    dr_blkt_inboard,
    dr_blkt_outboard,
    fvolsi,
    fvolso,
    dr_shld_inboard,
    dr_shld_outboard,
    p_neutron_total_mw,
    neutron_peakfactor,
):
    """Body of the first-wall and blanket geometry, given the covered fraction of the blanket area."""
    life_fw_fpy = jnp.minimum(abktflnc / pflux_fw_neutron_mw, life_plant)

    a_fw_inboard = 0.5 * a_fw_total
    a_fw_outboard = 0.5 * a_fw_total

    r1 = rminor + 0.5 * (
        dr_fw_plasma_gap_inboard
        + dr_fw_inboard
        + dr_fw_plasma_gap_outboard
        + dr_fw_outboard
    )
    a_blkt_total_surface = a_plasma_surface * r1 / rminor * f_a_blkt_covered
    a_blkt_inboard_surface = 0.5 * a_blkt_total_surface
    a_blkt_outboard_surface = 0.5 * a_blkt_total_surface

    vol_blkt_inboard = a_blkt_inboard_surface * dr_blkt_inboard
    vol_blkt_outboard = a_blkt_outboard_surface * dr_blkt_outboard
    vol_blkt_total = vol_blkt_inboard + vol_blkt_outboard

    r1 = r1 + 0.5 * (dr_blkt_inboard + dr_blkt_outboard)
    a_shld_total_surface = a_plasma_surface * r1 / rminor
    a_shld_inboard_surface = 0.5 * a_shld_total_surface * fvolsi
    a_shld_outboard_surface = 0.5 * a_shld_total_surface * fvolso

    vol_shld_inboard = a_shld_inboard_surface * dr_shld_inboard
    vol_shld_outboard = a_shld_outboard_surface * dr_shld_outboard
    vol_shld_total = vol_shld_inboard + vol_shld_outboard

    pnucloss = p_neutron_total_mw * fhole
    wallpf = neutron_peakfactor

    return (
        life_fw_fpy,
        a_fw_inboard,
        a_fw_outboard,
        a_blkt_total_surface,
        a_blkt_inboard_surface,
        a_blkt_outboard_surface,
        vol_blkt_inboard,
        vol_blkt_outboard,
        vol_blkt_total,
        a_shld_total_surface,
        a_shld_inboard_surface,
        a_shld_outboard_surface,
        vol_shld_total,
        pnucloss,
        wallpf,
    )


def calculate_cryostat_and_vv_geometry(
    r_tf_outboard_mid,
    dr_tf_outboard,
    dr_pf_cryostat,
    rmajor,
    dr_cryostat,
    dr_fw_plasma_gap_inboard,
    dr_fw_inboard,
    dr_blkt_inboard,
    dr_shld_inboard,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    dr_blkt_outboard,
    dr_shld_outboard,
    rminor,
    dr_vv_inboard,
    dr_vv_outboard,
    a_plasma_surface,
    fvoldw,
    den_steel,
):
    """Cryostat and vacuum-vessel geometry (m, m^3) and vessel mass (kg): `(r_cryostat_inboard, vol_cryostat, vol_vv, m_vv, dewmkg)`."""
    r_cryostat_inboard = r_tf_outboard_mid + 0.5 * dr_tf_outboard + dr_pf_cryostat
    adewex = r_cryostat_inboard - rmajor

    vol_cryostat = 4.0 * (jnp.pi**2) * rmajor * adewex * dr_cryostat

    r1 = rminor + 0.5 * (
        dr_fw_plasma_gap_inboard
        + dr_fw_inboard
        + dr_blkt_inboard
        + dr_shld_inboard
        + dr_fw_plasma_gap_outboard
        + dr_fw_outboard
        + dr_blkt_outboard
        + dr_shld_outboard
    )
    vol_vv = (
        (dr_vv_inboard + dr_vv_outboard) / 2.0 * a_plasma_surface * r1 / rminor * fvoldw
    )

    m_vv = vol_vv * den_steel
    dewmkg = (vol_vv + vol_cryostat) * den_steel

    return r_cryostat_inboard, vol_cryostat, vol_vv, m_vv, dewmkg
