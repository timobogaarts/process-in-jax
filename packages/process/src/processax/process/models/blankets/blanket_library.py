"""Tokamak blanket component volumes: areas, volumes, half-height and coverage factors.

The elliptical and D-shaped blanket shapes, and the single- and double-null divertor arms, are separate functions.
"""

import jax.numpy as jnp

from processax.process.models.engineering.ivc_functions import dshellarea, dshellvol


def _eshellarea(rshell, rmini, rmino, zminor):
    """Inboard, outboard and total surface area (m2) of a two-ellipse toroidal shell.

    Returns (ain, aout, ain + aout).
    """
    elong_inboard = zminor / rmini
    ain = 2.0 * jnp.pi * elong_inboard * (jnp.pi * rshell * rmini - 2.0 * rmini * rmini)

    elong_outboard = zminor / rmino
    aout = (
        2.0 * jnp.pi * elong_outboard * (jnp.pi * rshell * rmino + 2.0 * rmino * rmino)
    )

    return ain, aout, ain + aout


def _eshellvol(rshell, rmini, rmino, zminor, drin, drout, dz):
    """Inboard, outboard and total volume (m3) of a two-ellipse toroidal shell.

    Returns (vin, vout, vin + vout).
    """
    a = rmini
    b = zminor
    v1 = 2.0 * jnp.pi * (b / a) * (0.5 * jnp.pi * rshell * a**2 - (2.0 / 3.0) * a**3)

    a = rmini + drin
    b = zminor + dz
    v2 = 2.0 * jnp.pi * (b / a) * (0.5 * jnp.pi * rshell * a**2 - (2.0 / 3.0) * a**3)

    vin = v2 - v1

    a = rmino
    b = zminor
    v1 = 2.0 * jnp.pi * (b / a) * (0.5 * jnp.pi * rshell * a**2 + (2.0 / 3.0) * a**3)

    a = rmino + drout
    b = zminor + dz
    v2 = 2.0 * jnp.pi * (b / a) * (0.5 * jnp.pi * rshell * a**2 + (2.0 / 3.0) * a**3)

    vout = v2 - v1

    return vin, vout, vin + vout


def calculate_blkt_half_height_single_null(
    z_plasma_xpoint_lower,
    dz_xpoint_divertor,
    dz_divertor,
    dz_blkt_upper,
    z_plasma_xpoint_upper,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    dr_fw_inboard,
    dr_fw_outboard,
):
    """Blanket half-height (m) for a single-null divertor.

    The double-null arm needs fewer inputs, so it is a separate function, `calculate_blkt_half_height_double_null`.
    """
    z_bottom = z_plasma_xpoint_lower + dz_xpoint_divertor + dz_divertor - dz_blkt_upper

    z_top = z_plasma_xpoint_upper + 0.5 * (
        dr_fw_plasma_gap_inboard
        + dr_fw_plasma_gap_outboard
        + dr_fw_inboard
        + dr_fw_outboard
    )

    return 0.5 * (z_top + z_bottom)


def calculate_blkt_half_height_double_null(
    z_plasma_xpoint_lower,
    dz_xpoint_divertor,
    dz_divertor,
    dz_blkt_upper,
):
    """Blanket half-height (m) for a double-null divertor, where the upper and lower X-points are symmetric."""
    return z_plasma_xpoint_lower + dz_xpoint_divertor + dz_divertor - dz_blkt_upper


def calculate_elliptical_blkt_areas(
    rmajor,
    rminor,
    triang,
    r_shld_inboard_inner,
    dr_shld_inboard,
    dr_blkt_inboard,
    r_shld_outboard_outer,
    dr_shld_outboard,
    dr_blkt_outboard,
    dz_blkt_half,
):
    """Full-coverage blanket surface areas (m2) for an elliptical blanket.

    Returns (a_inboard, a_outboard, a_total).
    """
    r1 = rmajor - rminor * triang

    r2 = r1 - r_shld_inboard_inner - dr_shld_inboard - dr_blkt_inboard
    r3 = r_shld_outboard_outer - r1 - dr_shld_outboard - dr_blkt_outboard

    return _eshellarea(r1, r2, r3, dz_blkt_half)


def calculate_elliptical_blkt_volumes(
    rmajor,
    rminor,
    triang,
    r_shld_inboard_inner,
    dr_shld_inboard,
    dr_blkt_inboard,
    r_shld_outboard_outer,
    dr_shld_outboard,
    dr_blkt_outboard,
    dz_blkt_half,
    dz_blkt_upper,
):
    """Full-coverage blanket volumes (m3) for an elliptical blanket.

    Returns (vol_inboard, vol_outboard, vol_total).
    """
    r1 = rmajor - rminor * triang

    r2 = r1 - r_shld_inboard_inner - dr_shld_inboard - dr_blkt_inboard
    r3 = r_shld_outboard_outer - r1 - dr_shld_outboard - dr_blkt_outboard

    return _eshellvol(
        rshell=r1,
        rmini=r2,
        rmino=r3,
        zminor=dz_blkt_half,
        drin=dr_blkt_inboard,
        drout=dr_blkt_outboard,
        dz=dz_blkt_upper,
    )


def calculate_dshaped_blkt_areas(
    r_shld_inboard_inner,
    dr_shld_inboard,
    dr_blkt_inboard,
    dr_fw_inboard,
    dr_fw_plasma_gap_inboard,
    rminor,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    dz_blkt_half,
):
    """Full-coverage blanket surface areas (m2) for a D-shaped blanket.

    Returns (a_inboard, a_outboard, a_total).
    """
    r1 = r_shld_inboard_inner + dr_shld_inboard + dr_blkt_inboard

    r2 = (
        dr_fw_inboard
        + dr_fw_plasma_gap_inboard
        + 2.0 * rminor
        + dr_fw_plasma_gap_outboard
        + dr_fw_outboard
    )

    return dshellarea(rmajor=r1, rminor=r2, zminor=dz_blkt_half)


def calculate_dshaped_blkt_volumes(
    r_shld_inboard_inner,
    dr_shld_inboard,
    dr_blkt_inboard,
    dr_fw_inboard,
    dr_fw_plasma_gap_inboard,
    rminor,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    dz_blkt_half,
    dr_blkt_outboard,
    dz_blkt_upper,
):
    """Full-coverage blanket volumes (m3) for a D-shaped blanket.

    Returns (vol_inboard, vol_outboard, vol_total).
    """
    r1 = r_shld_inboard_inner + dr_shld_inboard + dr_blkt_inboard

    r2 = (
        dr_fw_inboard
        + dr_fw_plasma_gap_inboard
        + 2.0 * rminor
        + dr_fw_plasma_gap_outboard
        + dr_fw_outboard
    )

    return dshellvol(
        rmajor=r1,
        rminor=r2,
        zminor=dz_blkt_half,
        drin=dr_blkt_inboard,
        drout=dr_blkt_outboard,
        dz=dz_blkt_upper,
    )


def apply_coverage_factors_single_null(
    a_blkt_total_surface_full_coverage,
    a_blkt_inboard_surface_full_coverage,
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    vol_blkt_total_full_coverage,
    vol_blkt_inboard_full_coverage,
):
    """Blanket areas and volumes after divertor and HCD coverage, for a single-null divertor.

    Returns (a_outboard, a_total, vol_outboard, vol_inboard, a_inboard, vol_total).
    """
    covered = 1.0 - f_ster_div_single - f_a_fw_outboard_hcd

    a_blkt_outboard_surface = (
        a_blkt_total_surface_full_coverage * covered
        - a_blkt_inboard_surface_full_coverage
    )
    a_blkt_total_surface = a_blkt_inboard_surface_full_coverage + a_blkt_outboard_surface

    vol_blkt_outboard = (
        vol_blkt_total_full_coverage * covered - vol_blkt_inboard_full_coverage
    )
    vol_blkt_inboard = vol_blkt_inboard_full_coverage

    a_blkt_inboard_surface = a_blkt_inboard_surface_full_coverage

    vol_blkt_total = vol_blkt_inboard_full_coverage + vol_blkt_outboard

    return (
        a_blkt_outboard_surface,
        a_blkt_total_surface,
        vol_blkt_outboard,
        vol_blkt_inboard,
        a_blkt_inboard_surface,
        vol_blkt_total,
    )


def apply_coverage_factors_double_null(
    a_blkt_total_surface_full_coverage,
    a_blkt_inboard_surface_full_coverage,
    f_ster_div_single,
    f_a_fw_outboard_hcd,
    vol_blkt_total_full_coverage,
    vol_blkt_inboard_full_coverage,
):
    """Blanket areas and volumes after divertor and HCD coverage, for a double-null divertor.

    Two divertors subtract twice the solid angle from the blanket surface area, but only one from the volume: this is
    the upstream PROCESS behaviour, kept on purpose so results agree with PROCESS.

    Returns (a_outboard, a_total, vol_outboard, vol_inboard, a_inboard, vol_total).
    """
    covered_area = 1.0 - 2.0 * f_ster_div_single - f_a_fw_outboard_hcd
    covered_volume = 1.0 - f_ster_div_single - f_a_fw_outboard_hcd

    a_blkt_outboard_surface = (
        a_blkt_total_surface_full_coverage * covered_area
        - a_blkt_inboard_surface_full_coverage
    )
    a_blkt_total_surface = a_blkt_inboard_surface_full_coverage + a_blkt_outboard_surface

    vol_blkt_outboard = (
        vol_blkt_total_full_coverage * covered_volume - vol_blkt_inboard_full_coverage
    )
    vol_blkt_inboard = vol_blkt_inboard_full_coverage

    a_blkt_inboard_surface = a_blkt_inboard_surface_full_coverage

    vol_blkt_total = vol_blkt_inboard_full_coverage + vol_blkt_outboard

    return (
        a_blkt_outboard_surface,
        a_blkt_total_surface,
        vol_blkt_outboard,
        vol_blkt_inboard,
        a_blkt_inboard_surface,
        vol_blkt_total,
    )


def calculate_blkt_inboard_poloidal_plasma_angle(
    rminor,
    dz_blkt_half,
    dr_fw_plasma_gap_inboard,
):
    """Poloidal angle (degrees) that the inboard blanket subtends at the plasma mid-plane.

    The Shafranov shift is neglected, as in upstream PROCESS.
    """
    return jnp.degrees(
        2.0 * jnp.arctan(dz_blkt_half / (rminor + dr_fw_plasma_gap_inboard))
    )
