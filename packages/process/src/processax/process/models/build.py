"""Tokamak radial and vertical build: the closure that produces the `.tokamak.build` boundary variables."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_sqrt


def calculate_z_plasma_xpoint(rminor, kappa):
    """X-point heights (m) above and below the midplane; equal by top-down symmetry."""
    z_plasma_xpoint_upper = rminor * kappa
    z_plasma_xpoint_lower = rminor * kappa
    return z_plasma_xpoint_upper, z_plasma_xpoint_lower


def calculate_dz_blkt_upper(dr_blkt_inboard, dr_blkt_outboard):
    """Top/bottom blanket thickness (m): mean of the radial blanket thicknesses."""
    return 0.5 * (dr_blkt_inboard + dr_blkt_outboard)


def calculate_divertor_geometry_conventional(
    rmajor,
    rminor,
    kappa,
    triang,
    plsepi,
    plsepo,
    plleni,
    plleno,
    betai,
    betao,
):
    """Divertor height (m) and outer strike point radius (m), conventional tokamak."""
    rco = 0.5 * safe_sqrt(
        (rminor**2 * ((triang + 1.0) ** 2 + kappa**2) ** 2) / ((triang + 1.0) ** 2)
    )
    rci = 0.5 * safe_sqrt(
        (rminor**2 * ((triang - 1.0) ** 2 + kappa**2) ** 2) / ((triang - 1.0) ** 2)
    )

    thetao = jnp.arcsin(1.0 - (rminor * (1.0 - triang)) / rci)
    thetai = jnp.arcsin(1.0 - (rminor * (1.0 + triang)) / rco)

    rxpt = rmajor - triang * rminor
    zxpt = -1.0 * kappa * rminor

    zspi = zxpt - plsepi * jnp.sin(thetai)
    rspo = rxpt + plsepo * jnp.cos(thetao)
    zspo = zxpt - plsepo * jnp.sin(thetao)

    zplti = zspi + (plleni / 2.0) * jnp.sin(thetai + betai)
    zplbi = zspi - (plleni / 2.0) * jnp.sin(thetai + betai)
    zplto = zspo + (plleno / 2.0) * jnp.sin(thetao + betao)
    zplbo = zspo - (plleno / 2.0) * jnp.sin(thetao + betao)

    dz_xpoint_divertor = jnp.maximum(zplti, zplto) - jnp.minimum(zplbo, zplbi)
    return dz_xpoint_divertor, rspo


def calculate_divertor_geometry_spherical_tokamak(rminor):
    """Divertor height (m), spherical tokamak: `1.75 * rminor`."""
    return 1.75 * rminor


def calculate_z_tf_inside_half(
    z_plasma_xpoint_upper,
    dz_xpoint_divertor,
    dz_divertor,
    dz_shld_lower,
    dz_vv_lower,
    dz_shld_vv_gap,
    dz_shld_thermal,
    dr_tf_shld_gap,
):
    """Half-height (m) to the inside edge of the TF coil. The lower build is used for both halves."""
    return (
        z_plasma_xpoint_upper
        + dz_xpoint_divertor
        + dz_divertor
        + dz_shld_lower
        + dz_vv_lower
        + dz_shld_vv_gap
        + dz_shld_thermal
        + dr_tf_shld_gap
    )


def calculate_tf_top_height_double_null(z_tf_inside_half, dr_tf_inboard):
    """Height (m) to the top of the TF coil and the up-down offset (m), double null. The offset is zero."""
    z_tf_top = z_tf_inside_half + dr_tf_inboard
    return z_tf_top, jnp.zeros_like(z_tf_top)


def calculate_tf_top_height_single_null(
    z_tf_inside_half,
    dr_tf_inboard,
    dr_tf_shld_gap,
    dz_shld_thermal,
    dz_shld_vv_gap,
    dz_vv_upper,
    dz_shld_upper,
    dr_shld_blkt_gap,
    dz_blkt_upper,
    dr_fw_inboard,
    dr_fw_outboard,
    dz_fw_plasma_gap,
    z_plasma_xpoint_upper,
):
    """Height (m) to the top of the TF coil and the up-down offset (m), single null.

    The offset is usually negative: the divertor stack below is taller than the blanket stack above.
    """
    z_tf_top = (
        dr_tf_inboard
        + dr_tf_shld_gap
        + dz_shld_thermal
        + dz_shld_vv_gap
        + dz_vv_upper
        + dz_shld_upper
        + dr_shld_blkt_gap
        + dz_blkt_upper
        + 0.5 * (dr_fw_inboard + dr_fw_outboard)
        + dz_fw_plasma_gap
        + z_plasma_xpoint_upper
    )
    return z_tf_top, z_tf_top - (z_tf_inside_half + dr_tf_inboard)




def calculate_dz_blkt_upper(dr_blkt_inboard, dr_blkt_outboard):  # noqa: F811
    """Top/bottom blanket thickness (m): mean of the radial blanket thicknesses."""
    return 0.5 * (dr_blkt_inboard + dr_blkt_outboard)


def calculate_dr_tf_inboard(
    dr_tf_wp_with_insulation, dr_tf_plasma_case, dr_tf_nose_case
):
    """Inboard TF coil radial thickness (m) from the winding pack.

    Live only when iteration variable 140 is active; otherwise `calculate_dr_tf_wp_with_insulation` runs.
    The two are exact inverses.
    """
    return dr_tf_wp_with_insulation + dr_tf_plasma_case + dr_tf_nose_case


def calculate_dr_tf_wp_with_insulation(
    dr_tf_inboard, dr_tf_plasma_case, dr_tf_nose_case
):
    """Winding pack radial thickness including ground insulation (m). Inverse of `calculate_dr_tf_inboard`.

    The live arm when iteration variable 140 is not active.
    """
    return dr_tf_inboard - dr_tf_plasma_case - dr_tf_nose_case


def calculate_r_tf_inboard_radii_tf_outside_cs(
    dr_bore, dr_cs, fseppc, fcspc, sigallpc, dr_cs_tf_gap, dr_tf_inboard
):
    """CS bore radius (m), CS pre-compression thickness (m), and inboard TF leg inner, middle and outer radii (m).

    For TF outside the CS with pre-compression structure present.
    """
    dr_cs_bore = dr_bore

    dr_cs_precomp = fseppc / (
        2.0e0 * jnp.pi * fcspc * sigallpc * (2.0 * dr_cs_bore + dr_cs)
    )

    r_tf_inboard_in = dr_bore + dr_cs + dr_cs_precomp + dr_cs_tf_gap
    r_tf_inboard_mid = r_tf_inboard_in + 0.5e0 * dr_tf_inboard
    r_tf_inboard_out = r_tf_inboard_in + dr_tf_inboard
    return dr_cs_bore, dr_cs_precomp, r_tf_inboard_in, r_tf_inboard_mid, r_tf_inboard_out


def calculate_r_tf_inboard_radii_no_cs_precomp(
    dr_bore, dr_cs, dr_cs_tf_gap, dr_tf_inboard
):
    """As `calculate_r_tf_inboard_radii_tf_outside_cs`, with no CS pre-compression structure (`dr_cs_precomp` is zero)."""
    dr_cs_bore = dr_bore

    dr_cs_precomp = jnp.zeros_like(jnp.asarray(dr_bore))

    r_tf_inboard_in = dr_bore + dr_cs + dr_cs_tf_gap
    r_tf_inboard_mid = r_tf_inboard_in + 0.5e0 * dr_tf_inboard
    r_tf_inboard_out = r_tf_inboard_in + dr_tf_inboard
    return dr_cs_bore, dr_cs_precomp, r_tf_inboard_in, r_tf_inboard_mid, r_tf_inboard_out


def calculate_r_shld_inboard_inner(
    rmajor,
    rminor,
    dr_fw_plasma_gap_inboard,
    dr_fw_inboard,
    dr_blkt_inboard,
    dr_shld_inboard,
):
    """Radius (m) to the inner edge of the inboard shield, built inwards from the plasma."""
    return (
        rmajor
        - rminor
        - dr_fw_plasma_gap_inboard
        - dr_fw_inboard
        - dr_blkt_inboard
        - dr_shld_inboard
    )


def calculate_r_shld_outboard_outer(
    rmajor,
    rminor,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    dr_blkt_outboard,
    dr_shld_outboard,
):
    """Radius (m) to the outer edge of the outboard shield."""
    return (
        rmajor
        + rminor
        + dr_fw_plasma_gap_outboard
        + dr_fw_outboard
        + dr_blkt_outboard
        + dr_shld_outboard
    )


def calculate_dr_tf_outboard_superconducting(dr_tf_inboard):
    """Outboard TF coil leg thickness (m), superconducting coil: equal to the inboard leg.

    There is no resistive variant.
    """
    return dr_tf_inboard


def calculate_dx_tf_wp_conductor_max_superconducting(
    dx_tf_wp_primary_toroidal, dx_tf_wp_insulation, dx_tf_wp_insertion_gap
):
    """Maximum toroidal conductor width (m) of the winding pack, superconducting coil.

    Not a named PROCESS variable; stored under `.tfcoil`.
    """
    return dx_tf_wp_primary_toroidal - 2.0 * (
        dx_tf_wp_insulation + dx_tf_wp_insertion_gap
    )


def plasma_outboard_edge_toroidal_ripple_fitted(
    ripple_b_tf_plasma_edge_max,
    r_tf_outboard_mid,
    n_tf_coils,
    rmajor,
    rminor,
    dx_tf_wp_conductor_max,
):
    """TF ripple (per cent) at the outboard plasma edge, and the minimum leg radius (m) meeting the ripple limit.

    Fitted correlation, for the non-picture-frame coil. `base` is clamped at 1e-6 and a non-finite minimum radius
    is replaced by `3 (R + a)`. The source's fitted-range `flag` is not returned.
    """
    # Winding pack to coil toroidal length ratio at the plasma centre.
    x = dx_tf_wp_conductor_max * n_tf_coils / rmajor

    c1 = 0.875 - 0.0557 * x
    c2 = 1.617 + 0.0832 * x

    ripple_b_tf_plasma_edge = (
        100.0 * c1 * ((rmajor + rminor) / r_tf_outboard_mid) ** (n_tf_coils - c2)
    )

    base = jnp.maximum(0.01 * ripple_b_tf_plasma_edge_max / c1, 1e-6)

    r_tf_outboard_midmin = (rmajor + rminor) / (base ** (1.0 / (n_tf_coils - c2)))
    r_tf_outboard_midmin = jnp.where(
        jnp.isinf(r_tf_outboard_midmin),
        (rmajor + rminor) * 3.0,
        r_tf_outboard_midmin,
    )

    return ripple_b_tf_plasma_edge, r_tf_outboard_midmin


def plasma_outboard_edge_toroidal_ripple_picture_frame(
    ripple_b_tf_plasma_edge_max,
    r_tf_outboard_mid,
    n_tf_coils,
    rmajor,
    rminor,
):
    """TF ripple (per cent) at the outboard plasma edge, and the minimum leg radius (m) meeting the ripple limit.

    Picture-frame coil. Unguarded: a zero `ripple_b_tf_plasma_edge_max` divides by zero.
    """
    ripple_b_tf_plasma_edge = (
        100.0 * ((rmajor + rminor) / r_tf_outboard_mid) ** n_tf_coils
    )

    r_tf_outboard_midmin = (rmajor + rminor) / (
        (0.01 * ripple_b_tf_plasma_edge_max) ** (1.0 / n_tf_coils)
    )

    return ripple_b_tf_plasma_edge, r_tf_outboard_midmin


def calculate_r_tf_outboard_mid_unrippled(
    r_shld_outboard_outer,
    dr_shld_blkt_gap,
    dr_vv_outboard,
    gapomin,
    dr_shld_thermal_outboard,
    dr_tf_shld_gap,
    dr_tf_outboard,
):
    """Radius (m) to the centre of the outboard TF leg before the ripple constraint, with the minimum vessel-TF gap."""
    return (
        r_shld_outboard_outer
        + dr_shld_blkt_gap
        + dr_vv_outboard
        + gapomin
        + dr_shld_thermal_outboard
        + dr_tf_shld_gap
        + 0.5 * dr_tf_outboard
    )


def calculate_r_tf_outboard_mid(r_tf_outboard_mid_unrippled, r_tf_outboard_midmin):
    """Radius (m) to the centre of the outboard TF leg after the ripple constraint: the larger of the stacked-up
    radius and the minimum radius meeting the ripple limit.
    """
    return jnp.maximum(r_tf_outboard_mid_unrippled, r_tf_outboard_midmin)


def calculate_r_tf_outboard_mid_dshape(
    r_tf_outboard_mid_unrippled,
    ripple_b_tf_plasma_edge_max,
    n_tf_coils,
    rmajor,
    rminor,
    dx_tf_wp_conductor_max,
):
    """Radius (m) to the centre of the outboard TF leg, D-shape coil, after the ripple constraint."""
    _, r_tf_outboard_midmin = plasma_outboard_edge_toroidal_ripple_fitted(
        ripple_b_tf_plasma_edge_max,
        r_tf_outboard_mid_unrippled,
        n_tf_coils,
        rmajor,
        rminor,
        dx_tf_wp_conductor_max,
    )
    return calculate_r_tf_outboard_mid(r_tf_outboard_mid_unrippled, r_tf_outboard_midmin)


def calculate_ripple_b_tf_plasma_edge_fitted(
    r_tf_outboard_mid,
    ripple_b_tf_plasma_edge_max,
    n_tf_coils,
    rmajor,
    rminor,
    dx_tf_wp_conductor_max,
):
    """TF ripple (per cent) at the plasma edge, D-shape coil, evaluated at the final outboard leg radius."""
    ripple_b_tf_plasma_edge, _ = plasma_outboard_edge_toroidal_ripple_fitted(
        ripple_b_tf_plasma_edge_max,
        r_tf_outboard_mid,
        n_tf_coils,
        rmajor,
        rminor,
        dx_tf_wp_conductor_max,
    )
    return ripple_b_tf_plasma_edge


def calculate_r_tf_outboard_mid_picture_frame(
    r_tf_outboard_mid_unrippled,
    ripple_b_tf_plasma_edge_max,
    n_tf_coils,
    rmajor,
    rminor,
):
    """Radius (m) to the centre of the outboard TF leg, picture-frame coil, after the ripple constraint."""
    _, r_tf_outboard_midmin = plasma_outboard_edge_toroidal_ripple_picture_frame(
        ripple_b_tf_plasma_edge_max,
        r_tf_outboard_mid_unrippled,
        n_tf_coils,
        rmajor,
        rminor,
    )
    return calculate_r_tf_outboard_mid(r_tf_outboard_mid_unrippled, r_tf_outboard_midmin)


def calculate_ripple_b_tf_plasma_edge_picture_frame(
    r_tf_outboard_mid,
    ripple_b_tf_plasma_edge_max,
    n_tf_coils,
    rmajor,
    rminor,
):
    """TF ripple (per cent) at the plasma edge, picture-frame coil, evaluated at the final outboard leg radius."""
    ripple_b_tf_plasma_edge, _ = plasma_outboard_edge_toroidal_ripple_picture_frame(
        ripple_b_tf_plasma_edge_max,
        r_tf_outboard_mid,
        n_tf_coils,
        rmajor,
        rminor,
    )
    return ripple_b_tf_plasma_edge


def calculate_dr_tf_inner_bore(
    r_tf_outboard_mid, dr_tf_outboard, r_tf_inboard_mid, dr_tf_inboard
):
    """TF coil horizontal bore (m) at the midplane, inner face to inner face, at the final outboard leg radius."""
    return (r_tf_outboard_mid - 0.5 * dr_tf_outboard) - (
        r_tf_inboard_mid - 0.5 * dr_tf_inboard
    )


def calculate_dr_shld_vv_gap_outboard(
    r_tf_outboard_mid,
    dr_tf_outboard,
    dr_vv_outboard,
    r_shld_outboard_outer,
    dr_shld_thermal_outboard,
    dr_tf_shld_gap,
    dr_shld_blkt_gap,
):
    """Gap (m) between the outboard vacuum vessel and thermal shield."""
    return (
        r_tf_outboard_mid
        - 0.5 * dr_tf_outboard
        - dr_vv_outboard
        - r_shld_outboard_outer
        - dr_shld_thermal_outboard
        - dr_tf_shld_gap
        - dr_shld_blkt_gap
    )




def calculate_vacuum_vessel_and_shield_radii(
    r_tf_inboard_out,
    dr_tf_shld_gap,
    dr_shld_thermal_inboard,
    dr_shld_vv_gap_inboard,
    dr_vv_inboard,
    dr_shld_inboard,
):
    """Inboard vacuum-vessel and neutronic-shield radii (m), accumulated outwards from the TF coil's outer edge."""
    r_vv_inboard_out = (
        r_tf_inboard_out
        + dr_tf_shld_gap
        + dr_shld_thermal_inboard
        + dr_shld_vv_gap_inboard
        + dr_vv_inboard
    )
    r_sh_inboard_in = r_vv_inboard_out
    return r_vv_inboard_out, r_sh_inboard_in, r_sh_inboard_in + dr_shld_inboard


def calculate_rbld(
    r_sh_inboard_out,
    dr_shld_blkt_gap,
    dr_blkt_inboard,
    dr_fw_inboard,
    dr_fw_plasma_gap_inboard,
    rminor,
):
    """Radial build to the centre of the plasma (m). Should equal `rmajor`."""
    return (
        r_sh_inboard_out
        + dr_shld_blkt_gap
        + dr_blkt_inboard
        + dr_fw_inboard
        + dr_fw_plasma_gap_inboard
        + rminor
    )


def calculate_r_cp_top_from_tf_inboard_out(r_tf_inboard_out):
    """Centrepost top radius (m) for machines other than a resistive spherical tokamak: equal to `r_tf_inboard_out`."""
    return r_tf_inboard_out
