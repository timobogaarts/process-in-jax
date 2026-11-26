"""First-wall areas, fluxes and geometry: the closure for `.first_wall.a_fw_total` and the first-wall power fluxes.

Each function implements one switch combination. The CoolProp thermal-hydraulics path (`fw_temp`) is not implemented.
"""

from processax.process.models.engineering.ivc_functions import dshellarea, eshellarea


def calculate_first_wall_half_height(
    z_plasma_xpoint_lower,
    dz_xpoint_divertor,
    dz_divertor,
    dz_blkt_upper,
    z_plasma_xpoint_upper,
    dz_fw_plasma_gap,
    dr_fw_inboard,
    dr_fw_outboard,
):
    """First wall internal half-height (m), single null."""
    z_bottom = (
        z_plasma_xpoint_lower
        + dz_xpoint_divertor
        + dz_divertor
        - dz_blkt_upper
        - 0.5e0 * (dr_fw_inboard + dr_fw_outboard)
    )
    z_top = z_plasma_xpoint_upper + dz_fw_plasma_gap
    return 0.5e0 * (z_top + z_bottom)


def calculate_first_wall_half_height_double_null(
    z_plasma_xpoint_lower,
    dz_xpoint_divertor,
    dz_divertor,
    dz_blkt_upper,
    dr_fw_inboard,
    dr_fw_outboard,
):
    """First wall internal half-height (m), double null (vertically symmetric)."""
    return (
        z_plasma_xpoint_lower
        + dz_xpoint_divertor
        + dz_divertor
        - dz_blkt_upper
        - 0.5e0 * (dr_fw_inboard + dr_fw_outboard)
    )


def calculate_elliptical_first_wall_areas(
    rmajor,
    rminor,
    triang,
    dz_fw_half,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
):
    """First wall areas (m^2) at full coverage, elliptical cross-section: inboard, outboard and total."""
    r1 = rmajor - rminor * triang
    r2 = r1 - (rmajor - rminor - dr_fw_plasma_gap_inboard)
    r3 = (rmajor + rminor + dr_fw_plasma_gap_outboard) - r1

    return eshellarea(rshell=r1, rmini=r2, rmino=r3, zminor=dz_fw_half)


def calculate_dshaped_first_wall_areas(
    rmajor,
    rminor,
    dz_fw_half,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
):
    """First wall areas (m^2) at full coverage, D-shaped cross-section: inboard, outboard and total."""
    # Major radius to the outer edge of the inboard (cylindrical) section.
    r1 = rmajor - rminor - dr_fw_plasma_gap_inboard

    # Horizontal distance between inside edges.
    r2 = (rmajor + rminor + dr_fw_plasma_gap_outboard) - r1

    return dshellarea(rmajor=r1, rminor=r2, zminor=dz_fw_half)


def apply_first_wall_coverage_factors(
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    a_fw_inboard_full_coverage,
    a_fw_outboard_full_coverage,
):
    """First wall areas (m^2) after divertor and HCD coverage factors, single null: inboard, outboard and total."""
    a_fw_outboard = a_fw_outboard_full_coverage * (
        1.0e0 - f_ster_div_single - f_a_fw_outboard_hcd
    )
    a_fw_inboard = a_fw_inboard_full_coverage * (1.0e0 - f_ster_div_single)
    a_fw_total = a_fw_inboard + a_fw_outboard
    return a_fw_inboard, a_fw_outboard, a_fw_total


def apply_first_wall_coverage_factors_double_null(
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    a_fw_inboard_full_coverage,
    a_fw_outboard_full_coverage,
):
    """First wall areas (m^2) after divertor and HCD coverage factors, double null: inboard, outboard and total."""
    a_fw_outboard = a_fw_outboard_full_coverage * (
        1.0e0 - 2.0e0 * f_ster_div_single - f_a_fw_outboard_hcd
    )
    a_fw_inboard = a_fw_inboard_full_coverage * (1.0e0 - 2.0e0 * f_ster_div_single)
    a_fw_total = a_fw_inboard + a_fw_outboard
    return a_fw_inboard, a_fw_outboard, a_fw_total


def calculate_p_fw_alpha_mw(p_alpha_total_mw, f_p_alpha_plasma_deposited):
    """Power transported to the first wall by escaped alpha particles (MW)."""
    return p_alpha_total_mw * (1.0e0 - f_p_alpha_plasma_deposited)


def calculate_pflux_fw_neutron_mw_ffwal(ffwal, pflux_plasma_surface_neutron_avg_mw):
    """Nominal mean neutron load on the first wall (MW/m^2), from the neutron flux at the plasma surface and the peaking factor ffwal.
    """
    return ffwal * pflux_plasma_surface_neutron_avg_mw


def calculate_first_wall_outputs(
    z_plasma_xpoint_lower,
    dz_xpoint_divertor,
    dz_divertor,
    dz_blkt_upper,
    z_plasma_xpoint_upper,
    dz_fw_plasma_gap,
    dr_fw_inboard,
    dr_fw_outboard,
    rmajor,
    rminor,
    triang,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    p_alpha_total_mw,
    f_p_alpha_plasma_deposited,
    ffwal,
    pflux_plasma_surface_neutron_avg_mw,
):
    """First wall areas (m^2), alpha power (MW) and neutron load (MW/m^2): single null, elliptical configuration."""
    dz_fw_half = calculate_first_wall_half_height(
        z_plasma_xpoint_lower=z_plasma_xpoint_lower,
        dz_xpoint_divertor=dz_xpoint_divertor,
        dz_divertor=dz_divertor,
        dz_blkt_upper=dz_blkt_upper,
        z_plasma_xpoint_upper=z_plasma_xpoint_upper,
        dz_fw_plasma_gap=dz_fw_plasma_gap,
        dr_fw_inboard=dr_fw_inboard,
        dr_fw_outboard=dr_fw_outboard,
    )

    (
        a_fw_inboard_full_coverage,
        a_fw_outboard_full_coverage,
        _a_fw_total_full_coverage,
    ) = calculate_elliptical_first_wall_areas(
        rmajor=rmajor,
        rminor=rminor,
        triang=triang,
        dz_fw_half=dz_fw_half,
        dr_fw_plasma_gap_inboard=dr_fw_plasma_gap_inboard,
        dr_fw_plasma_gap_outboard=dr_fw_plasma_gap_outboard,
    )

    a_fw_inboard, a_fw_outboard, a_fw_total = apply_first_wall_coverage_factors(
        f_ster_div_single=f_ster_div_single,
        f_a_fw_outboard_hcd=f_a_fw_outboard_hcd,
        a_fw_inboard_full_coverage=a_fw_inboard_full_coverage,
        a_fw_outboard_full_coverage=a_fw_outboard_full_coverage,
    )

    p_fw_alpha_mw = calculate_p_fw_alpha_mw(
        p_alpha_total_mw=p_alpha_total_mw,
        f_p_alpha_plasma_deposited=f_p_alpha_plasma_deposited,
    )

    pflux_fw_neutron_mw = calculate_pflux_fw_neutron_mw_ffwal(
        ffwal=ffwal,
        pflux_plasma_surface_neutron_avg_mw=pflux_plasma_surface_neutron_avg_mw,
    )

    return (
        a_fw_inboard,
        a_fw_outboard,
        a_fw_total,
        p_fw_alpha_mw,
        pflux_fw_neutron_mw,
    )


def calculate_first_wall_outputs_double_null(
    z_plasma_xpoint_lower,
    dz_xpoint_divertor,
    dz_divertor,
    dz_blkt_upper,
    dr_fw_inboard,
    dr_fw_outboard,
    rmajor,
    rminor,
    triang,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    p_alpha_total_mw,
    f_p_alpha_plasma_deposited,
    ffwal,
    pflux_plasma_surface_neutron_avg_mw,
):
    """As `calculate_first_wall_outputs`, for double null."""
    dz_fw_half = calculate_first_wall_half_height_double_null(
        z_plasma_xpoint_lower=z_plasma_xpoint_lower,
        dz_xpoint_divertor=dz_xpoint_divertor,
        dz_divertor=dz_divertor,
        dz_blkt_upper=dz_blkt_upper,
        dr_fw_inboard=dr_fw_inboard,
        dr_fw_outboard=dr_fw_outboard,
    )

    (
        a_fw_inboard_full_coverage,
        a_fw_outboard_full_coverage,
        _a_fw_total_full_coverage,
    ) = calculate_elliptical_first_wall_areas(
        rmajor=rmajor,
        rminor=rminor,
        triang=triang,
        dz_fw_half=dz_fw_half,
        dr_fw_plasma_gap_inboard=dr_fw_plasma_gap_inboard,
        dr_fw_plasma_gap_outboard=dr_fw_plasma_gap_outboard,
    )

    (
        a_fw_inboard,
        a_fw_outboard,
        a_fw_total,
    ) = apply_first_wall_coverage_factors_double_null(
        f_ster_div_single=f_ster_div_single,
        f_a_fw_outboard_hcd=f_a_fw_outboard_hcd,
        a_fw_inboard_full_coverage=a_fw_inboard_full_coverage,
        a_fw_outboard_full_coverage=a_fw_outboard_full_coverage,
    )

    p_fw_alpha_mw = calculate_p_fw_alpha_mw(
        p_alpha_total_mw=p_alpha_total_mw,
        f_p_alpha_plasma_deposited=f_p_alpha_plasma_deposited,
    )

    pflux_fw_neutron_mw = calculate_pflux_fw_neutron_mw_ffwal(
        ffwal=ffwal,
        pflux_plasma_surface_neutron_avg_mw=pflux_plasma_surface_neutron_avg_mw,
    )

    return (
        a_fw_inboard,
        a_fw_outboard,
        a_fw_total,
        p_fw_alpha_mw,
        pflux_fw_neutron_mw,
    )


def calculate_first_wall_outputs_dshaped_double_null(
    z_plasma_xpoint_lower,
    dz_xpoint_divertor,
    dz_divertor,
    dz_blkt_upper,
    dr_fw_inboard,
    dr_fw_outboard,
    rmajor,
    rminor,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    p_alpha_total_mw,
    f_p_alpha_plasma_deposited,
    ffwal,
    pflux_plasma_surface_neutron_avg_mw,
):
    """As `calculate_first_wall_outputs`, for the D-shaped double-null configuration."""
    dz_fw_half = calculate_first_wall_half_height_double_null(
        z_plasma_xpoint_lower=z_plasma_xpoint_lower,
        dz_xpoint_divertor=dz_xpoint_divertor,
        dz_divertor=dz_divertor,
        dz_blkt_upper=dz_blkt_upper,
        dr_fw_inboard=dr_fw_inboard,
        dr_fw_outboard=dr_fw_outboard,
    )

    (
        a_fw_inboard_full_coverage,
        a_fw_outboard_full_coverage,
        _a_fw_total_full_coverage,
    ) = calculate_dshaped_first_wall_areas(
        rmajor=rmajor,
        rminor=rminor,
        dz_fw_half=dz_fw_half,
        dr_fw_plasma_gap_inboard=dr_fw_plasma_gap_inboard,
        dr_fw_plasma_gap_outboard=dr_fw_plasma_gap_outboard,
    )

    (
        a_fw_inboard,
        a_fw_outboard,
        a_fw_total,
    ) = apply_first_wall_coverage_factors_double_null(
        f_ster_div_single=f_ster_div_single,
        f_a_fw_outboard_hcd=f_a_fw_outboard_hcd,
        a_fw_inboard_full_coverage=a_fw_inboard_full_coverage,
        a_fw_outboard_full_coverage=a_fw_outboard_full_coverage,
    )

    p_fw_alpha_mw = calculate_p_fw_alpha_mw(
        p_alpha_total_mw=p_alpha_total_mw,
        f_p_alpha_plasma_deposited=f_p_alpha_plasma_deposited,
    )

    pflux_fw_neutron_mw = calculate_pflux_fw_neutron_mw_ffwal(
        ffwal=ffwal,
        pflux_plasma_surface_neutron_avg_mw=pflux_plasma_surface_neutron_avg_mw,
    )

    return (
        a_fw_inboard,
        a_fw_outboard,
        a_fw_total,
        p_fw_alpha_mw,
        pflux_fw_neutron_mw,
    )


def set_fw_geometry(radius_fw_channel, dr_fw_wall):
    """First wall radial thickness (m), inboard and outboard; the two sides are equal."""
    dr_fw_inboard = 2 * radius_fw_channel + 2 * dr_fw_wall
    return dr_fw_inboard, dr_fw_inboard


def calculate_radiated_wall_load_scaled_plasma_surface(
    ffwal,
    p_plasma_rad_mw,
    a_plasma_surface,
    f_fw_rad_max,
):
    """Radiated wall load (MW/m^2) and its peaked value, from the plasma surface area."""
    pflux_fw_rad_mw = ffwal * p_plasma_rad_mw / a_plasma_surface
    pflux_fw_rad_max_mw = pflux_fw_rad_mw * f_fw_rad_max
    return pflux_fw_rad_mw, pflux_fw_rad_max_mw
