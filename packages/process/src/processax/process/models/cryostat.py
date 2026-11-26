"""Cryostat geometry and cold mass: the closure for `.fwbs.r_cryostat_inboard`, `.fwbs.dewmkg` and the cryostat fields."""

import jax.numpy as jnp


def calculate_r_cryostat_inboard(r_pf_coil_outer, dr_pf_cryostat):
    """Cryostat inboard radius (m): furthest PF coil outer radius plus clearance."""
    return jnp.max(r_pf_coil_outer) + dr_pf_cryostat


def calculate_external_cryo_geometry(
    r_pf_coil_outer,
    dr_pf_cryostat,
    f_z_cryostat,
    z_pf_coil_upper,
    z_tf_inside_half,
    dr_tf_inboard,
    dr_cryostat,
    vol_vv,
    den_steel,
):
    """Cryostat geometry (m, m^3) and cold mass `dewmkg` (kg): seven fields, in the source's order."""
    r_cryostat_inboard = calculate_r_cryostat_inboard(r_pf_coil_outer, dr_pf_cryostat)

    # Clearance to the cryostat lid (m), scaled from ITER.
    dz_pf_cryostat = f_z_cryostat * (2.0 * r_cryostat_inboard) / 28.440

    z_cryostat_half_inside = jnp.max(z_pf_coil_upper) + dz_pf_cryostat
    dz_tf_cryostat = z_cryostat_half_inside - (z_tf_inside_half + dr_tf_inboard)

    vol_cryostat_internal = jnp.pi * r_cryostat_inboard**2 * 2 * z_cryostat_half_inside
    vol_cryostat = (
        jnp.pi
        * (r_cryostat_inboard + dr_cryostat) ** 2
        * 2
        * (dr_cryostat + z_cryostat_half_inside)
    ) - vol_cryostat_internal

    dewmkg = (vol_vv + vol_cryostat) * den_steel
    return (
        r_cryostat_inboard,
        dz_pf_cryostat,
        z_cryostat_half_inside,
        dz_tf_cryostat,
        vol_cryostat_internal,
        vol_cryostat,
        dewmkg,
    )
