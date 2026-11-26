"""Stellarator reference-configuration scaling and plasma geometry."""

import jax.numpy as jnp


def calculate_stellarator_scaling_factors(
    rmajor,
    aspect,
    b_plasma_toroidal_on_axis,
    f_st_coil_aspect,
    coilspermodule,
    symmetry,
    rmajor_ref,
    rminor_ref,
    bt_ref,
    coil_rmajor,
    coil_rminor,
    min_plasma_coil_distance,
):
    """Plasma minor radius (m), inverse aspect ratio, TF coil count, scaling factors and coil geometry, from the reference configuration.

    The TF coil count is overwritten unconditionally, as in PROCESS.
    """
    rminor = rmajor / aspect
    eps = 1.0e0 / aspect

    n_tf_coils = coilspermodule * symmetry

    f_st_rmajor = rmajor / rmajor_ref
    f_st_rminor = rminor / rminor_ref
    f_st_n_coils = n_tf_coils / (coilspermodule * symmetry)
    f_st_b = b_plasma_toroidal_on_axis / bt_ref

    f_coil_aspect = f_st_coil_aspect

    r_coil_major = coil_rmajor * f_st_rmajor
    r_coil_minor = coil_rminor * f_st_rmajor / f_coil_aspect

    f_coil_shape = (
        min_plasma_coil_distance + rminor_ref
    ) / coil_rminor

    return (
        rminor,
        eps,
        n_tf_coils,
        f_st_rmajor,
        f_st_rminor,
        f_st_n_coils,
        f_st_b,
        r_coil_major,
        r_coil_minor,
        f_coil_shape,
    )


def calculate_stellarator_plasma_geometry(
    f_st_rmajor,
    f_st_rminor,
    rminor,
    vol_plasma_ref,
    plasma_surface,
):
    """Plasma volume (m^3) and surface areas (m^2), scaled from the reference configuration."""
    vol_plasma = f_st_rmajor * f_st_rminor**2 * vol_plasma_ref

    a_plasma_surface = f_st_rmajor * f_st_rminor * plasma_surface

    a_plasma_poloidal = jnp.pi * rminor * rminor

    a_plasma_surface_outboard = 0.5e0 * a_plasma_surface

    return vol_plasma, a_plasma_surface, a_plasma_poloidal, a_plasma_surface_outboard
