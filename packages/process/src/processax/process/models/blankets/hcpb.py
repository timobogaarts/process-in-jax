"""Tokamak blanket nuclear heating, component masses and power flow for the helium-cooled ceramic breeder (HCPB) blanket.

Only the helium-coolant path is implemented: the water-coolant branch of the power flow is unreachable and not ported.
"""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow, safe_sqrt
from processax.process.models import constants


def calculate_fw_coolant_void_fractions(radius_fw_channel, dx_fw_module, dr_fw_inboard):
    """First-wall coolant void fractions (inboard and outboard), which are equal.

    Returns (f_a_fw_coolant_inboard, f_a_fw_coolant_outboard).
    """
    f_a_fw_coolant_inboard = (
        jnp.pi * radius_fw_channel**2 / (dx_fw_module * dr_fw_inboard)
    )
    return f_a_fw_coolant_inboard, f_a_fw_coolant_inboard


def calculate_divertor_surface_and_plate_mass_single_null(
    fdiva,
    rmajor,
    rminor,
    den_div_structure,
    f_vol_div_coolant,
    dx_div_plate,
):
    """Divertor surface area (m2) and plate mass (kg), single-null divertor.

    Returns (a_div_surface_total, m_div_plate).
    """
    a_div_surface_total = fdiva * 2.0 * jnp.pi * rmajor * rminor

    m_div_plate = (
        a_div_surface_total
        * den_div_structure
        * (1.0 - f_vol_div_coolant)
        * dx_div_plate
    )

    return a_div_surface_total, m_div_plate


def calculate_divertor_surface_and_plate_mass_double_null(
    fdiva,
    rmajor,
    rminor,
    den_div_structure,
    f_vol_div_coolant,
    dx_div_plate,
):
    """Divertor surface area (m2) and plate mass (kg), double-null divertor, with two divertors.

    Returns (a_div_surface_total, m_div_plate).
    """
    a_div_surface_total = fdiva * 2.0 * jnp.pi * rmajor * rminor
    a_div_surface_total *= 2.0

    m_div_plate = (
        a_div_surface_total
        * den_div_structure
        * (1.0 - f_vol_div_coolant)
        * dx_div_plate
    )

    return a_div_surface_total, m_div_plate


def calculate_component_masses(
    a_div_surface_total,
    f_vol_div_coolant,
    dx_div_plate,
    vol_blkt_total,
    f_a_blkt_cooling_channels,
    vol_shld_total,
    vfshld,
    a_fw_inboard,
    a_fw_outboard,
    a_fw_total,
    dr_fw_inboard,
    dr_fw_outboard,
    f_a_fw_coolant_inboard,
    f_a_fw_coolant_outboard,
    den_steel,
    a_plasma_surface,
    fw_armour_thickness,
    breeder_f,
    breeder_multiplier,
    vfcblkt,
    vfpblkt,
):
    """Coolant, shield, first-wall, breeder and blanket masses and volumes, excluding the divertor pair.

    Returns eighteen values in source order.
    """
    coolvol = a_div_surface_total * f_vol_div_coolant * dx_div_plate
    coolvol += vol_blkt_total * f_a_blkt_cooling_channels
    coolvol += vol_shld_total * vfshld
    a_fw_coolant_volume = (
        a_fw_inboard * dr_fw_inboard * f_a_fw_coolant_inboard
        + a_fw_outboard * dr_fw_outboard * f_a_fw_coolant_outboard
    )
    coolvol += a_fw_coolant_volume

    m_fw_blkt_div_coolant_total = coolvol * 1.517

    fwclfr = a_fw_coolant_volume / (a_fw_total * 0.5 * (dr_fw_inboard + dr_fw_outboard))

    whtshld = vol_shld_total * den_steel * (1.0 - vfshld)
    wpenshld = whtshld

    vol_fw_total = a_fw_inboard * dr_fw_inboard * (
        1.0 - f_a_fw_coolant_inboard
    ) + a_fw_outboard * dr_fw_outboard * (1.0 - f_a_fw_coolant_outboard)
    m_fw_total = den_steel * vol_fw_total

    fw_armour_vol = a_plasma_surface * fw_armour_thickness
    fw_armour_mass = fw_armour_vol * constants.DEN_TUNGSTEN

    breeder_f_clamped = jnp.minimum(jnp.maximum(breeder_f, 1.0e-10), 1.0)

    f_vol_blkt_li4sio4 = breeder_f_clamped * breeder_multiplier
    f_vol_blkt_tibe12 = breeder_multiplier - f_vol_blkt_li4sio4

    m_blkt_tibe12 = vol_blkt_total * f_vol_blkt_tibe12 * 2260.0
    m_blkt_li4sio4 = vol_blkt_total * f_vol_blkt_li4sio4 * 2400.0

    m_blkt_beryllium = m_blkt_tibe12
    m_blkt_li2o = m_blkt_li4sio4

    f_vol_blkt_steel = 1.0 - f_vol_blkt_li4sio4 - f_vol_blkt_tibe12 - vfcblkt - vfpblkt
    m_blkt_steel_total = vol_blkt_total * f_vol_blkt_steel * den_steel

    m_blkt_total = m_blkt_tibe12 + m_blkt_li4sio4 + m_blkt_steel_total

    armour_fw_bl_mass = fw_armour_mass + m_fw_total + m_blkt_total

    return (
        m_fw_blkt_div_coolant_total,
        fwclfr,
        whtshld,
        wpenshld,
        vol_fw_total,
        m_fw_total,
        fw_armour_vol,
        fw_armour_mass,
        f_vol_blkt_li4sio4,
        f_vol_blkt_tibe12,
        m_blkt_tibe12,
        m_blkt_li4sio4,
        m_blkt_beryllium,
        m_blkt_li2o,
        f_vol_blkt_steel,
        m_blkt_steel_total,
        m_blkt_total,
        armour_fw_bl_mass,
    )


def calculate_nuclear_heating_magnets_conventional(
    radius_fw_channel,
    dx_fw_module,
    dr_fw_inboard,
    dr_fw_outboard,
    den_steel,
    m_blkt_total,
    vol_blkt_total,
    whtshld,
    vol_shld_total,
    dr_vv_inboard,
    dr_vv_outboard,
    m_vv,
    vol_vv,
    dr_blkt_outboard,
    dr_blkt_inboard,
    dr_shld_outboard,
    dr_shld_inboard,
    fw_armour_thickness,
    m_tf_coils_total,
    p_fusion_total_mw,
):
    """Nuclear heating in the magnets (MW) for a conventional-aspect-ratio machine, with the smeared densities and
    the exponent-based heating law.

    Returns (armour_density, fw_density, blanket_density, shield_density, vv_density, x_blanket, x_shield,
    tfc_nuc_heating, p_tf_nuclear_heat_mw_unnormalised).
    """
    a = 2.830  # Exponential factor (m2/tonne)
    b = 0.583  # Exponential factor (m2/tonne)
    e = 9.062  # Pre-factor (1/kg)

    vffwm = jnp.pi * radius_fw_channel**2 / (dx_fw_module * dr_fw_inboard)

    armour_density = constants.DEN_TUNGSTEN * (1.0 - vffwm)
    fw_density = den_steel * (1.0 - vffwm)
    blanket_density = m_blkt_total / vol_blkt_total
    shield_density = whtshld / vol_shld_total

    d_vv_all = jnp.maximum(dr_vv_inboard, dr_vv_outboard)
    vv_density = jnp.where(
        d_vv_all > 1.0e-6,
        m_vv / jnp.where(vol_vv == 0.0, 1.0, vol_vv),  # noqa: RUF069
        0.0,
    )

    th_blanket_av = 0.5 * (dr_blkt_outboard + dr_blkt_inboard)
    th_shield_av = 0.5 * (dr_shld_outboard + dr_shld_inboard)

    x_blanket = (
        armour_density * fw_armour_thickness
        + fw_density * (dr_fw_inboard + dr_fw_outboard) / 2.0
        + blanket_density * th_blanket_av
    ) / 1000.0

    x_shield = (
        shield_density * th_shield_av
        + vv_density * (dr_vv_inboard + dr_vv_outboard) / 2.0
    ) / 1000.0

    tfc_nuc_heating = (
        e * jnp.exp(-a * x_blanket) * jnp.exp(-b * x_shield) * m_tf_coils_total
    )

    p_tf_nuclear_heat_mw_unnormalised = (
        tfc_nuc_heating * (p_fusion_total_mw / 1000.0) / 1.0e6
    )

    return (
        armour_density,
        fw_density,
        blanket_density,
        shield_density,
        vv_density,
        x_blanket,
        x_shield,
        tfc_nuc_heating,
        p_tf_nuclear_heat_mw_unnormalised,
    )


def calculate_nuclear_heating_magnets_spherical_tokamak(
    radius_fw_channel,
    dx_fw_module,
    dr_fw_inboard,
    dr_fw_outboard,
    den_steel,
    m_blkt_total,
    vol_blkt_total,
    whtshld,
    vol_shld_total,
    dr_vv_inboard,
    dr_vv_outboard,
    m_vv,
    vol_vv,
    dr_blkt_outboard,
    dr_shld_outboard,
    fw_armour_thickness,
    whttflgs,
    p_fusion_total_mw,
):
    """Nuclear heating in the magnets (MW) for a spherical tokamak, heating only the outboard TF legs.

    Returns the same nine values as `calculate_nuclear_heating_magnets_conventional`.
    """
    a = 2.830
    b = 0.583
    e = 9.062

    vffwm = jnp.pi * radius_fw_channel**2 / (dx_fw_module * dr_fw_inboard)

    armour_density = constants.DEN_TUNGSTEN * (1.0 - vffwm)
    fw_density = den_steel * (1.0 - vffwm)
    blanket_density = m_blkt_total / vol_blkt_total
    shield_density = whtshld / vol_shld_total

    d_vv_all = jnp.maximum(dr_vv_inboard, dr_vv_outboard)
    vv_density = jnp.where(
        d_vv_all > 1.0e-6,
        m_vv / jnp.where(vol_vv == 0.0, 1.0, vol_vv),  # noqa: RUF069
        0.0,
    )

    th_blanket_av = dr_blkt_outboard
    th_shield_av = dr_shld_outboard

    x_blanket = (
        armour_density * fw_armour_thickness
        + fw_density * (dr_fw_inboard + dr_fw_outboard) / 2.0
        + blanket_density * th_blanket_av
    ) / 1000.0

    x_shield = (
        shield_density * th_shield_av
        + vv_density * (dr_vv_inboard + dr_vv_outboard) / 2.0
    ) / 1000.0

    tfc_nuc_heating = e * jnp.exp(-a * x_blanket) * jnp.exp(-b * x_shield) * whttflgs

    p_tf_nuclear_heat_mw_unnormalised = (
        tfc_nuc_heating * (p_fusion_total_mw / 1000.0) / 1.0e6
    )

    return (
        armour_density,
        fw_density,
        blanket_density,
        shield_density,
        vv_density,
        x_blanket,
        x_shield,
        tfc_nuc_heating,
        p_tf_nuclear_heat_mw_unnormalised,
    )


def nuclear_heating_fw(m_fw_total, fw_armour_u_nuc_heating, p_fusion_total_mw):
    """Nuclear heating in the first wall (MW), before renormalisation.

    Returns nan for a negative result, since a traced function cannot raise.
    """
    p_fw_nuclear_heat_total_mw = m_fw_total * fw_armour_u_nuc_heating * p_fusion_total_mw

    return jnp.where(
        p_fw_nuclear_heat_total_mw < 0.0, jnp.nan, p_fw_nuclear_heat_total_mw
    )


def nuclear_heating_blanket(m_blkt_total, p_fusion_total_mw):
    """Nuclear heating in the blanket (MW), before renormalisation.

    Returns (p_blkt_nuclear_heat_total_mw_unnormalised, exp_blanket).
    """
    a = 0.764
    b = 2.476e-3  # 1/tonne

    m_blkt_total_tonnes = m_blkt_total / 1000

    exp_blanket = 1 - jnp.exp(-b * m_blkt_total_tonnes)
    p_blkt_nuclear_heat_total_mw = p_fusion_total_mw * a * exp_blanket

    return p_blkt_nuclear_heat_total_mw, exp_blanket


def nuclear_heating_shield_conventional(
    dr_shld_outboard,
    dr_shld_inboard,
    shield_density,
    whtshld,
    x_blanket,
    p_fusion_total_mw,
):
    """Nuclear heating in the shield (MW) for a conventional-aspect-ratio machine, before renormalisation.

    Returns (p_shld_nuclear_heat_mw_unnormalised, exp_shield1, exp_shield2, shld_u_nuc_heating).
    """
    return _nuclear_heating_shield(
        dr_shld_average=0.5 * (dr_shld_outboard + dr_shld_inboard),
        shield_density=shield_density,
        whtshld=whtshld,
        x_blanket=x_blanket,
        p_fusion_total_mw=p_fusion_total_mw,
    )


def nuclear_heating_shield_spherical_tokamak(
    dr_shld_outboard,
    shield_density,
    whtshld,
    x_blanket,
    p_fusion_total_mw,
):
    """Nuclear heating in the shield (MW) for a spherical tokamak, using the outboard shield thickness only.

    Returns the same four values as `calculate_nuclear_heating_shield_conventional`.
    """
    return _nuclear_heating_shield(
        dr_shld_average=dr_shld_outboard,
        shield_density=shield_density,
        whtshld=whtshld,
        x_blanket=x_blanket,
        p_fusion_total_mw=p_fusion_total_mw,
    )


def _nuclear_heating_shield(
    dr_shld_average, shield_density, whtshld, x_blanket, p_fusion_total_mw
):
    """Shield nuclear heating (MW) shared by both shield arms, given the average shield thickness (m).

    Returns the same four values as `calculate_nuclear_heating_shield_conventional`.
    """
    f = 6.88e2  # Shield nuclear heating coefficient (W/kg/W)
    g = 2.723  # Shield nuclear heating exponent (m2/tonne)
    h = 0.798  # Shield nuclear heating exponent (m2/tonne)

    y = (shield_density / 1000) * dr_shld_average

    exp_shield1 = jnp.exp(-g * x_blanket)
    exp_shield2 = jnp.exp(-h * y)
    shld_u_nuc_heating = whtshld * f * exp_shield1 * exp_shield2

    p_shld_nuclear_heat_mw = shld_u_nuc_heating * (p_fusion_total_mw / 1000) / 1.0e6

    return p_shld_nuclear_heat_mw, exp_shield1, exp_shield2, shld_u_nuc_heating


def calculate_centrepost_neutronics_absent():
    """Centrepost neutronics for a machine without a centrepost: four zero values.

    Returns (pnuc_cp_tf, p_cp_shield_nuclear_heat_mw, pnuc_cp, neut_flux_cp), all zero.
    """
    return 0.0, 0.0, 0.0, 0.0


def calculate_centrepost_angle_fraction(z_cp_top, r_cp_mid, r_cp_top, rmajor):
    """Solid-angle fraction of the plasma neutrons intercepted by the centrepost.

    Integrates the Guest (1960) solid-angle formula with a ten-panel trapezoidal rule over the toroidal half-angle.
    The radicand is zero at the last panel, so its square root uses `safe_sqrt`.

    Returns the solid-angle fraction (-).
    """
    n_integral = 10

    rho_maj = 2.0 * rmajor / (r_cp_mid + r_cp_top)

    phy_cp = jnp.arcsin(1.0 / rho_maj)

    d_phy_cp = phy_cp / n_integral

    phy_cp_calc = 0.0
    cp_sol_angle = 0.0

    for _ in range(n_integral):
        int_calc_3 = 1.0 - rho_maj**2 * jnp.sin(phy_cp_calc) ** 2
        int_calc_3 = jnp.maximum(int_calc_3, 0.0)

        int_calc_1 = 1.0 / jnp.sqrt(
            z_cp_top**2 + (rho_maj * jnp.cos(phy_cp_calc) - safe_sqrt(int_calc_3)) ** 2
        )

        phy_cp_calc += d_phy_cp

        int_calc_3 = 1.0 - rho_maj**2 * jnp.sin(phy_cp_calc) ** 2
        int_calc_3 = jnp.maximum(int_calc_3, 0.0)

        int_calc_2 = 1.0 / jnp.sqrt(
            z_cp_top**2 + (rho_maj * jnp.cos(phy_cp_calc) - safe_sqrt(int_calc_3)) ** 2
        )

        cp_sol_angle += d_phy_cp * 0.5 * (int_calc_1 + int_calc_2)

    cp_sol_angle = cp_sol_angle * 4.0 * z_cp_top

    return 0.25 * cp_sol_angle / jnp.pi


def calculate_centrepost_fast_neutron_flux_superconducting(
    p_neutron_total_mw, sh_width, rmajor
):
    """Fast neutron flux (m^-2 s^-1, E > 0.1 MeV) reaching the superconducting TF coil at the centrepost.

    Other TF conductor types return zero, so this is not used for them.
    """
    f_neut_flux_out_wall = 1

    f_wc_density = 2

    f_steel_struct = 0.1

    sh_width_eff = sh_width * (1.0 - f_steel_struct)

    neut_flux_cp = 5.835 * jnp.exp(-15.392 * sh_width_eff) + 39.70 * (
        sh_width_eff / rmajor
    ) * jnp.exp(-24.722 * sh_width_eff)

    neut_flux_cp *= 1.0e17

    return (
        f_wc_density * f_neut_flux_out_wall * neut_flux_cp * (p_neutron_total_mw / 800)
    )


def calculate_centrepost_nuclear_heating_superconducting(pneut, sh_width, rmajor):
    """Nuclear heat (MW) deposited in a superconducting or water-cooled-copper centrepost.

    Returns (pnuc_cp_tf, p_cp_shield_nuclear_heat_mw_fit, pnuc_cp). The middle value is overwritten in the
    renormalisation on the spherical arm.
    """
    f_pnuc_cp_tf = 1

    f_pnuc_cp_sh = 1.7

    f_wc_density = 2

    f_steel_struct = 0.1

    sh_width_eff = sh_width * (1 - f_steel_struct)

    pnuc_cp_wp_gam = 16.3 * jnp.exp(-14.63 * sh_width_eff) + 143.08 * sh_width_eff * (
        sh_width / rmajor
    ) * jnp.exp(-21.747 * sh_width_eff)

    pnuc_cp_wp_n = 1.403 * jnp.exp(-16.535 * sh_width_eff) + 3.812 * sh_width_eff * (
        sh_width / rmajor
    ) * jnp.exp(-23.631 * sh_width_eff)

    pnuc_cp_case_gam = 1.802 * jnp.exp(-13.993 * sh_width_eff) + 38.592 * sh_width * (
        sh_width_eff / rmajor
    ) * jnp.exp(-27.051 * sh_width_eff)

    pnuc_cp_case_n = 0.158 * jnp.exp(-55.046 * sh_width_eff) + 2.0742 * sh_width_eff * (
        sh_width / rmajor
    ) * jnp.exp(-24.401 * sh_width_eff)

    pnuc_cp_sh_gam = sh_width_eff * (
        596 * jnp.exp(-4.130 * sh_width_eff) + 90.586 * jnp.exp(0.6837 * sh_width_eff)
    )

    pnuc_cp_sh_n = sh_width_eff * (
        202.10 * jnp.exp(-10.533 * sh_width_eff)
        + 80.510 * jnp.exp(-0.9801 * sh_width_eff)
    )

    pnuc_cp_wp_gam = (pneut / 800) * pnuc_cp_wp_gam
    pnuc_cp_wp_n = (pneut / 800) * pnuc_cp_wp_n
    pnuc_cp_case_gam = (pneut / 800) * pnuc_cp_case_gam
    pnuc_cp_case_n = (pneut / 800) * pnuc_cp_case_n
    pnuc_cp_sh_gam = (pneut / 800) * pnuc_cp_sh_gam
    pnuc_cp_sh_n = (pneut / 800) * pnuc_cp_sh_n

    pnuc_cp_wp_gam = f_pnuc_cp_tf * pnuc_cp_wp_gam
    pnuc_cp_wp_n = f_pnuc_cp_tf * pnuc_cp_wp_n
    pnuc_cp_case_gam = f_pnuc_cp_tf * pnuc_cp_case_gam
    pnuc_cp_case_n = f_pnuc_cp_tf * pnuc_cp_case_n
    pnuc_cp_sh_gam = f_pnuc_cp_sh * pnuc_cp_sh_gam
    pnuc_cp_sh_n = f_pnuc_cp_sh * pnuc_cp_sh_n

    pnuc_cp_tf = pnuc_cp_wp_gam + pnuc_cp_wp_n + pnuc_cp_case_gam + pnuc_cp_case_n

    pnuc_cp_tf *= f_wc_density

    p_cp_shield_nuclear_heat_mw = pnuc_cp_sh_gam + pnuc_cp_sh_n

    pnuc_cp = pnuc_cp_tf + p_cp_shield_nuclear_heat_mw

    return pnuc_cp_tf, p_cp_shield_nuclear_heat_mw, pnuc_cp


def calculate_centrepost_neutronics_spherical_tokamak_superconducting(
    rmajor,
    rminor,
    triang,
    dr_fw_plasma_gap_inboard,
    z_plasma_xpoint_upper,
    r_sh_inboard_out,
    p_neutron_total_mw,
    dr_shld_inboard,
):
    """Centrepost neutronics for a spherical tokamak with a superconducting TF coil.

    Returns (f_geom_cp, neut_flux_cp, pnuc_cp_tf, p_cp_shield_nuclear_heat_mw_fit, pnuc_cp).

    The maximum shield radius is taken to be at the X-point, and `r_sh_inboard_out` is read rather than recomputed.
    """
    r_sh_inboard_out_top = rmajor - rminor * triang - 3 * dr_fw_plasma_gap_inboard

    h_sh_max_r = z_plasma_xpoint_upper

    f_geom_cp = calculate_centrepost_angle_fraction(
        h_sh_max_r, r_sh_inboard_out, r_sh_inboard_out_top, rmajor
    )

    neut_flux_cp = calculate_centrepost_fast_neutron_flux_superconducting(
        p_neutron_total_mw, dr_shld_inboard, rmajor
    )

    (
        pnuc_cp_tf,
        p_cp_shield_nuclear_heat_mw_fit,
        pnuc_cp,
    ) = calculate_centrepost_nuclear_heating_superconducting(
        p_neutron_total_mw, dr_shld_inboard, rmajor
    )

    return (
        f_geom_cp,
        neut_flux_cp,
        pnuc_cp_tf,
        p_cp_shield_nuclear_heat_mw_fit,
        pnuc_cp,
    )


def calculate_nuclear_heating_renormalisation_single_null_conventional(
    p_fw_nuclear_heat_total_mw_unnormalised,
    p_blkt_nuclear_heat_total_mw_unnormalised,
    p_shld_nuclear_heat_mw_unnormalised,
    p_tf_nuclear_heat_mw_unnormalised,
    f_ster_div_single,
    f_p_blkt_multiplication,
    p_neutron_total_mw,
):
    """Renormalise the four nuclear heating powers onto the neutron power budget, single-null divertor, conventional
    machine.

    Returns (pnuc_tot_blk_sector, p_fw_nuclear_heat_total_mw, p_blkt_nuclear_heat_total_mw, p_shld_nuclear_heat_mw,
    p_tf_nuclear_heat_mw, p_blkt_multiplication_mw).
    """
    pnuc_tot_blk_sector = (
        p_fw_nuclear_heat_total_mw_unnormalised
        + p_blkt_nuclear_heat_total_mw_unnormalised
        + p_shld_nuclear_heat_mw_unnormalised
        + p_tf_nuclear_heat_mw_unnormalised
    )

    f_geom_blanket = 1 - f_ster_div_single

    normalisation = f_p_blkt_multiplication * f_geom_blanket * p_neutron_total_mw

    p_fw_nuclear_heat_total_mw = (
        p_fw_nuclear_heat_total_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation
    p_blkt_nuclear_heat_total_mw = (
        p_blkt_nuclear_heat_total_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation
    p_shld_nuclear_heat_mw = (
        p_shld_nuclear_heat_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation
    p_tf_nuclear_heat_mw = (
        p_tf_nuclear_heat_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation

    p_blkt_multiplication_mw = (
        (f_p_blkt_multiplication - 1) * f_geom_blanket * p_neutron_total_mw
    )

    return (
        pnuc_tot_blk_sector,
        p_fw_nuclear_heat_total_mw,
        p_blkt_nuclear_heat_total_mw,
        p_shld_nuclear_heat_mw,
        p_tf_nuclear_heat_mw,
        p_blkt_multiplication_mw,
    )


def calculate_nuclear_heating_renormalisation_double_null_conventional(
    p_fw_nuclear_heat_total_mw_unnormalised,
    p_blkt_nuclear_heat_total_mw_unnormalised,
    p_shld_nuclear_heat_mw_unnormalised,
    p_tf_nuclear_heat_mw_unnormalised,
    f_ster_div_single,
    f_p_blkt_multiplication,
    p_neutron_total_mw,
):
    """Renormalise the four nuclear heating powers onto the neutron power budget, double-null divertor, conventional
    machine.

    Returns the same six values as `calculate_nuclear_heating_renormalisation_single_null_conventional`.
    """
    pnuc_tot_blk_sector = (
        p_fw_nuclear_heat_total_mw_unnormalised
        + p_blkt_nuclear_heat_total_mw_unnormalised
        + p_shld_nuclear_heat_mw_unnormalised
        + p_tf_nuclear_heat_mw_unnormalised
    )

    f_geom_blanket = 1 - 2 * f_ster_div_single

    normalisation = f_p_blkt_multiplication * f_geom_blanket * p_neutron_total_mw

    p_fw_nuclear_heat_total_mw = (
        p_fw_nuclear_heat_total_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation
    p_blkt_nuclear_heat_total_mw = (
        p_blkt_nuclear_heat_total_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation
    p_shld_nuclear_heat_mw = (
        p_shld_nuclear_heat_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation
    p_tf_nuclear_heat_mw = (
        p_tf_nuclear_heat_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation

    p_blkt_multiplication_mw = (
        (f_p_blkt_multiplication - 1) * f_geom_blanket * p_neutron_total_mw
    )

    return (
        pnuc_tot_blk_sector,
        p_fw_nuclear_heat_total_mw,
        p_blkt_nuclear_heat_total_mw,
        p_shld_nuclear_heat_mw,
        p_tf_nuclear_heat_mw,
        p_blkt_multiplication_mw,
    )


def calculate_nuclear_heating_renormalisation_single_null_spherical_tokamak(
    p_fw_nuclear_heat_total_mw_unnormalised,
    p_blkt_nuclear_heat_total_mw_unnormalised,
    p_shld_nuclear_heat_mw_unnormalised,
    p_tf_nuclear_heat_mw_unnormalised,
    f_ster_div_single,
    f_p_blkt_multiplication,
    p_neutron_total_mw,
    f_geom_cp,
    pnuc_cp_tf,
):
    """Renormalise the four nuclear heating powers onto the neutron power budget, single-null divertor, spherical
    tokamak. The centrepost terms are kept, unlike the conventional arm.

    Returns (pnuc_tot_blk_sector, p_fw_nuclear_heat_total_mw, p_blkt_nuclear_heat_total_mw, p_shld_nuclear_heat_mw,
    p_tf_nuclear_heat_mw, p_cp_shield_nuclear_heat_mw, p_blkt_multiplication_mw).
    """
    return _nuclear_heating_renormalisation_spherical_tokamak(
        p_fw_nuclear_heat_total_mw_unnormalised,
        p_blkt_nuclear_heat_total_mw_unnormalised,
        p_shld_nuclear_heat_mw_unnormalised,
        p_tf_nuclear_heat_mw_unnormalised,
        f_geom_blanket=1 - f_ster_div_single - f_geom_cp,
        f_p_blkt_multiplication=f_p_blkt_multiplication,
        p_neutron_total_mw=p_neutron_total_mw,
        f_geom_cp=f_geom_cp,
        pnuc_cp_tf=pnuc_cp_tf,
    )


def calculate_nuclear_heating_renormalisation_double_null_spherical_tokamak(
    p_fw_nuclear_heat_total_mw_unnormalised,
    p_blkt_nuclear_heat_total_mw_unnormalised,
    p_shld_nuclear_heat_mw_unnormalised,
    p_tf_nuclear_heat_mw_unnormalised,
    f_ster_div_single,
    f_p_blkt_multiplication,
    p_neutron_total_mw,
    f_geom_cp,
    pnuc_cp_tf,
):
    """Renormalise the four nuclear heating powers onto the neutron power budget, double-null divertor, spherical
    tokamak.

    Returns the same seven values as `calculate_nuclear_heating_renormalisation_single_null_spherical_tokamak`.
    """
    return _nuclear_heating_renormalisation_spherical_tokamak(
        p_fw_nuclear_heat_total_mw_unnormalised,
        p_blkt_nuclear_heat_total_mw_unnormalised,
        p_shld_nuclear_heat_mw_unnormalised,
        p_tf_nuclear_heat_mw_unnormalised,
        f_geom_blanket=1 - 2 * f_ster_div_single - f_geom_cp,
        f_p_blkt_multiplication=f_p_blkt_multiplication,
        p_neutron_total_mw=p_neutron_total_mw,
        f_geom_cp=f_geom_cp,
        pnuc_cp_tf=pnuc_cp_tf,
    )


def _nuclear_heating_renormalisation_spherical_tokamak(
    p_fw_nuclear_heat_total_mw_unnormalised,
    p_blkt_nuclear_heat_total_mw_unnormalised,
    p_shld_nuclear_heat_mw_unnormalised,
    p_tf_nuclear_heat_mw_unnormalised,
    *,
    f_geom_blanket,
    f_p_blkt_multiplication,
    p_neutron_total_mw,
    f_geom_cp,
    pnuc_cp_tf,
):
    """Renormalisation shared by both spherical-tokamak arms, given the solid-angle fraction of the blanket.

    Returns the same seven values as `calculate_nuclear_heating_renormalisation_single_null_spherical_tokamak`.
    """
    pnuc_tot_blk_sector = (
        p_fw_nuclear_heat_total_mw_unnormalised
        + p_blkt_nuclear_heat_total_mw_unnormalised
        + p_shld_nuclear_heat_mw_unnormalised
        + p_tf_nuclear_heat_mw_unnormalised
    )

    normalisation = f_p_blkt_multiplication * f_geom_blanket * p_neutron_total_mw

    p_fw_nuclear_heat_total_mw = (
        p_fw_nuclear_heat_total_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation
    p_blkt_nuclear_heat_total_mw = (
        p_blkt_nuclear_heat_total_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation
    p_shld_nuclear_heat_mw = (
        p_shld_nuclear_heat_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation
    p_tf_nuclear_heat_mw = (
        p_tf_nuclear_heat_mw_unnormalised / pnuc_tot_blk_sector
    ) * normalisation + pnuc_cp_tf

    p_cp_shield_nuclear_heat_mw = f_geom_cp * p_neutron_total_mw - pnuc_cp_tf

    p_blkt_multiplication_mw = (
        (f_p_blkt_multiplication - 1) * f_geom_blanket * p_neutron_total_mw
    )

    return (
        pnuc_tot_blk_sector,
        p_fw_nuclear_heat_total_mw,
        p_blkt_nuclear_heat_total_mw,
        p_shld_nuclear_heat_mw,
        p_tf_nuclear_heat_mw,
        p_cp_shield_nuclear_heat_mw,
        p_blkt_multiplication_mw,
    )


def calculate_first_wall_radiation_powers(
    p_plasma_rad_mw,
    f_a_fw_outboard_hcd,
    p_div_rad_total_mw,
    a_fw_outboard,
    a_fw_total,
    p_beam_orbit_loss_mw,
    p_fw_alpha_mw,
):
    """Radiation power and surface heat flux incident on the first wall (MW and MW/m2).

    Returns (p_fw_hcd_rad_total_mw, p_fw_rad_total_mw, psurffwo, psurffwi).
    """
    p_fw_hcd_rad_total_mw = p_plasma_rad_mw * f_a_fw_outboard_hcd

    p_fw_rad_total_mw = p_plasma_rad_mw - p_div_rad_total_mw - p_fw_hcd_rad_total_mw

    psurffwo = (
        p_fw_rad_total_mw * a_fw_outboard / a_fw_total
        + p_beam_orbit_loss_mw
        + p_fw_alpha_mw
    )
    psurffwi = p_fw_rad_total_mw * (1 - a_fw_outboard / a_fw_total)

    return p_fw_hcd_rad_total_mw, p_fw_rad_total_mw, psurffwo, psurffwi


def calculate_pumping_power_mechanical_with_pressure_drop(
    p_he,
    dp_he,
    gamma_he,
    t_in_bb,
    t_out_bb,
    etaiso,
    f_p_fw_blkt_pump,
    p_fw_nuclear_heat_total_mw,
    psurffwi,
    psurffwo,
    p_blkt_nuclear_heat_total_mw,
    f_p_shld_coolant_pump_total_heat,
    p_shld_nuclear_heat_mw,
    p_cp_shield_nuclear_heat_mw,
    f_p_div_coolant_pump_total_heat,
    p_plasma_separatrix_mw,
    p_div_nuclear_heat_total_mw,
    p_div_rad_total_mw,
):
    """Coolant pumping powers (MW) for a combined mechanical loop with a specified pressure drop.

    Returns (p_fw_blkt_coolant_pump_mw, p_shld_coolant_pump_mw, p_div_coolant_pump_mw).
    """
    pfactor = safe_pow(p_he / (p_he - dp_he), (gamma_he - 1) / gamma_he)

    t_in_compressor = t_in_bb / pfactor
    dt_he = t_out_bb - t_in_bb
    fpump = t_in_compressor / (etaiso * dt_he) * (pfactor - 1)

    p_plasma = (
        p_fw_nuclear_heat_total_mw + psurffwi + psurffwo + p_blkt_nuclear_heat_total_mw
    )

    p_fw_blkt_coolant_pump_mw = f_p_fw_blkt_pump * fpump / (1 - fpump) * p_plasma

    p_shld_coolant_pump_mw = f_p_shld_coolant_pump_total_heat * (
        p_shld_nuclear_heat_mw + p_cp_shield_nuclear_heat_mw
    )
    p_div_coolant_pump_mw = f_p_div_coolant_pump_total_heat * (
        p_plasma_separatrix_mw + p_div_nuclear_heat_total_mw + p_div_rad_total_mw
    )

    return p_fw_blkt_coolant_pump_mw, p_shld_coolant_pump_mw, p_div_coolant_pump_mw
