"""Shield half-height and volumes: the closure for `.fwbs.vol_shld_total`, elliptical and D-shaped shapes.

PROCESS discards the raw total volume and recomputes it after the coverage factors; that is kept on purpose.
"""

from processax.process.models.engineering.ivc_functions import dshellvol, eshellvol



def calculate_shield_half_height_double_null(
    z_plasma_xpoint_lower, dz_xpoint_divertor, dz_divertor
):
    """Shield half-height (m), double null."""
    return z_plasma_xpoint_lower + dz_xpoint_divertor + dz_divertor


def calculate_shield_half_height_single_null(
    z_plasma_xpoint_lower,
    dz_xpoint_divertor,
    dz_divertor,
    z_plasma_xpoint_upper,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    dr_fw_inboard,
    dr_fw_outboard,
    dz_blkt_upper,
):
    """Shield half-height (m), single null."""
    z_bottom = z_plasma_xpoint_lower + dz_xpoint_divertor + dz_divertor
    z_top = z_plasma_xpoint_upper + 0.5 * (
        dr_fw_plasma_gap_inboard
        + dr_fw_plasma_gap_outboard
        + dr_fw_inboard
        + dr_fw_outboard
    )
    z_top += dz_blkt_upper
    return 0.5 * (z_top + z_bottom)




def calculate_elliptical_shield_volumes(
    r_shld_inboard_inner,
    r_shld_outboard_outer,
    rmajor,
    triang,
    dr_shld_inboard,
    rminor,
    dz_shld_half,
    dr_shld_outboard,
    dz_shld_upper,
):
    """Raw (before coverage factors) elliptical shield volumes (m^3): inboard, outboard and total."""
    r_1 = rmajor - rminor * triang
    r_2 = r_1 - r_shld_inboard_inner - dr_shld_inboard
    r_3 = r_shld_outboard_outer - r_1 - dr_shld_outboard

    return eshellvol(
        rshell=r_1,
        rmini=r_2,
        rmino=r_3,
        zminor=dz_shld_half,
        drin=dr_shld_inboard,
        drout=dr_shld_outboard,
        dz=dz_shld_upper,
    )


def calculate_dshaped_shield_volumes(
    r_shld_inboard_inner,
    dr_shld_inboard,
    dr_fw_inboard,
    dr_fw_plasma_gap_inboard,
    rminor,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    dr_blkt_inboard,
    dr_blkt_outboard,
    dz_shld_half,
    dr_shld_outboard,
    dz_shld_upper,
):
    """Raw (before coverage factors) D-shaped shield volumes (m^3): inboard, outboard and total."""
    r_1 = r_shld_inboard_inner + dr_shld_inboard
    r_2 = (
        dr_fw_inboard
        + dr_fw_plasma_gap_inboard
        + 2.0 * rminor
        + dr_fw_plasma_gap_outboard
        + dr_fw_outboard
    )
    r_2 = dr_blkt_inboard + r_2 + dr_blkt_outboard

    return dshellvol(
        rmajor=r_1,
        rminor=r_2,
        zminor=dz_shld_half,
        drin=dr_shld_inboard,
        drout=dr_shld_outboard,
        dz=dz_shld_upper,
    )




def apply_shield_volume_coverage_factors(
    vol_shld_inboard, vol_shld_outboard, fvolsi, fvolso
):
    """Apply the shield coverage factors (m^3) and recompute the total from the inboard and outboard volumes."""
    vol_shld_inboard = fvolsi * vol_shld_inboard
    vol_shld_outboard = fvolso * vol_shld_outboard
    vol_shld_total = vol_shld_inboard + vol_shld_outboard
    return vol_shld_inboard, vol_shld_outboard, vol_shld_total


def calculate_shield_volumes_elliptical(
    r_shld_inboard_inner,
    r_shld_outboard_outer,
    rmajor,
    triang,
    dr_shld_inboard,
    rminor,
    dz_shld_half,
    dr_shld_outboard,
    dz_shld_upper,
    fvolsi,
    fvolso,
):
    """Elliptical shield volumes (m^3), after coverage factors: inboard, outboard and total."""
    vin_raw, vout_raw, _ = calculate_elliptical_shield_volumes(
        r_shld_inboard_inner=r_shld_inboard_inner,
        r_shld_outboard_outer=r_shld_outboard_outer,
        rmajor=rmajor,
        triang=triang,
        dr_shld_inboard=dr_shld_inboard,
        rminor=rminor,
        dz_shld_half=dz_shld_half,
        dr_shld_outboard=dr_shld_outboard,
        dz_shld_upper=dz_shld_upper,
    )
    return apply_shield_volume_coverage_factors(vin_raw, vout_raw, fvolsi, fvolso)


def calculate_shield_volumes_dshaped(
    r_shld_inboard_inner,
    dr_shld_inboard,
    dr_fw_inboard,
    dr_fw_plasma_gap_inboard,
    rminor,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    dr_blkt_inboard,
    dr_blkt_outboard,
    dz_shld_half,
    dr_shld_outboard,
    dz_shld_upper,
    fvolsi,
    fvolso,
):
    """D-shaped shield volumes (m^3), after coverage factors: inboard, outboard and total."""
    vin_raw, vout_raw, _ = calculate_dshaped_shield_volumes(
        r_shld_inboard_inner=r_shld_inboard_inner,
        dr_shld_inboard=dr_shld_inboard,
        dr_fw_inboard=dr_fw_inboard,
        dr_fw_plasma_gap_inboard=dr_fw_plasma_gap_inboard,
        rminor=rminor,
        dr_fw_plasma_gap_outboard=dr_fw_plasma_gap_outboard,
        dr_fw_outboard=dr_fw_outboard,
        dr_blkt_inboard=dr_blkt_inboard,
        dr_blkt_outboard=dr_blkt_outboard,
        dz_shld_half=dz_shld_half,
        dr_shld_outboard=dr_shld_outboard,
        dz_shld_upper=dz_shld_upper,
    )
    return apply_shield_volume_coverage_factors(vin_raw, vout_raw, fvolsi, fvolso)
