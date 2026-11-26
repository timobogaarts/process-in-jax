"""Stellarator radial build: the blanket thickness step and the first-wall areas."""


def calculate_blktmodel_blanket_thickness(
    blbuith,
    blbmith,
    blbpith,
    blbuoth,
    blbmoth,
    blbpoth,
    dr_shld_inboard,
    dr_shld_outboard,
):
    """Blanket and top shield thickness (m), from the blanket model: `(dr_blkt_inboard, dr_blkt_outboard, dz_shld_upper)`."""
    dr_blkt_inboard = blbuith + blbmith + blbpith
    dr_blkt_outboard = blbuoth + blbmoth + blbpoth
    dz_shld_upper = 0.5 * (dr_shld_inboard + dr_shld_outboard)
    return dr_blkt_inboard, dr_blkt_outboard, dz_shld_upper


def calculate_build(
    dr_blkt_inboard,
    dr_blkt_outboard,
    radius_fw_channel,
    dr_fw_wall,
    rmajor,
    rminor,
    dr_cs,
    dr_cs_tf_gap,
    dr_tf_inboard,
    dr_shld_vv_gap_inboard,
    dr_vv_inboard,
    dr_shld_inboard,
    dr_fw_plasma_gap_inboard,
    r_coil_minor,
    f_coil_shape,
    derivative_min_lcfs_coils_dist,
    f_st_rmajor,
    rminor_ref,
    dr_fw_plasma_gap_outboard,
    dr_shld_outboard,
    gapomin,
    dr_vv_outboard,
    a_plasma_surface,
):
    """Stellarator radial build (m): blanket top, first wall, bore, radial space, shield, TF and plasma-facing radii.

    `.build.z_tf_inside_half` is computed but not returned: the coil model owns that field, and its formula is the one PROCESS keeps.
    """
    dz_blkt_upper = 0.5 * (dr_blkt_inboard + dr_blkt_outboard)

    dr_fw_inboard = 2.0 * radius_fw_channel + 2.0 * dr_fw_wall
    dr_fw_outboard = dr_fw_inboard

    dr_bore = rmajor - (
        dr_cs
        + dr_cs_tf_gap
        + dr_tf_inboard
        + dr_shld_vv_gap_inboard
        + dr_vv_inboard
        + dr_shld_inboard
        + dr_blkt_inboard
        + dr_fw_inboard
        + dr_fw_plasma_gap_inboard
        + rminor
    )

    rbld = (
        dr_bore
        + dr_cs
        + dr_cs_tf_gap
        + dr_tf_inboard
        + dr_shld_vv_gap_inboard
        + dr_vv_inboard
        + dr_shld_inboard
        + dr_blkt_inboard
        + dr_fw_inboard
        + dr_fw_plasma_gap_inboard
        + rminor
    )

    required_radial_space = (
        dr_tf_inboard / 2.0
        + dr_shld_vv_gap_inboard
        + dr_vv_inboard
        + dr_shld_inboard
        + dr_blkt_inboard
        + dr_fw_inboard
        + dr_fw_plasma_gap_inboard
    )

    available_radial_space = (
        r_coil_minor * f_coil_shape - rminor
    ) + derivative_min_lcfs_coils_dist * (
        rminor - f_st_rmajor * rminor_ref
    )

    r_shld_inboard_inner = (
        rmajor
        - rminor
        - dr_fw_plasma_gap_inboard
        - dr_fw_inboard
        - dr_blkt_inboard
        - dr_shld_inboard
    )

    r_shld_outboard_outer = (
        rmajor
        + rminor
        + dr_fw_plasma_gap_outboard
        + dr_fw_outboard
        + dr_blkt_outboard
        + dr_shld_outboard
    )

    dr_tf_outboard = dr_tf_inboard

    dr_shld_vv_gap_outboard = gapomin
    r_tf_outboard_mid = (
        r_shld_outboard_outer
        + dr_vv_outboard
        + dr_shld_vv_gap_outboard
        + 0.5 * dr_tf_outboard
    )

    _z_tf_inside_half_st_build = 0.5 * (
        (
            dr_shld_vv_gap_inboard
            + dr_vv_inboard
            + dr_shld_inboard
            + dr_blkt_inboard
            + dr_fw_inboard
            + dr_fw_plasma_gap_inboard
            + rminor
        )
        + (
            rminor
            + dr_fw_plasma_gap_outboard
            + dr_fw_outboard
            + dr_blkt_outboard
            + dr_shld_outboard
            + dr_vv_outboard
            + dr_shld_vv_gap_outboard
        )
    )

    rspo = rmajor

    awall = rminor + 0.5 * (dr_fw_plasma_gap_inboard + dr_fw_plasma_gap_outboard)
    a_fw_total_unadjusted = a_plasma_surface * awall / rminor

    return (
        dz_blkt_upper,
        dr_fw_inboard,
        dr_fw_outboard,
        dr_bore,
        rbld,
        required_radial_space,
        available_radial_space,
        r_shld_inboard_inner,
        r_shld_outboard_outer,
        dr_tf_outboard,
        dr_shld_vv_gap_outboard,
        r_tf_outboard_mid,
        rspo,
        a_fw_total_unadjusted,
    )


def calculate_a_fw_total_no_powerflow(a_fw_total_unadjusted, fhole):
    """First wall area (m^2) without power flow, less the hole fraction."""
    return (1.0 - fhole) * a_fw_total_unadjusted


def calculate_a_fw_total_with_powerflow(
    a_fw_total_unadjusted, fhole, f_ster_div_single, f_a_fw_outboard_hcd
):
    """First wall area (m^2) with power flow, less the hole fraction and the divertor and HCD solid angles."""
    return (
        1.0 - fhole - f_ster_div_single - f_a_fw_outboard_hcd
    ) * a_fw_total_unadjusted
