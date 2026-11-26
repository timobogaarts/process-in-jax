"""Divertor heat flux and heat load (Wade 2020 scaling): the closure for `.divertor.pflux_div_heat_load_mw`.

Only the `WADE` heat-load model is implemented; `USER_INPUT` and `PENG_CHAMBER` are not. Nothing in the model
produces `.physics.f_p_div_lower` (default `1.0`), so it is an input.
"""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow


def calculate_divertor_heat_flux_split(
    deg_blkt_inboard_poloidal_plasma,
    p_plasma_neutron_mw,
    p_plasma_rad_mw,
    n_divertors,
):
    """Single-divertor subtended angle (deg), its solid-angle fraction, and the neutron and radiation power it intercepts (MW)."""
    deg_div_poloidal_plasma = (180.0 - deg_blkt_inboard_poloidal_plasma) / 2.0
    f_ster_div_single = deg_div_poloidal_plasma / 360.0
    p_div_nuclear_heat_total_mw = p_plasma_neutron_mw * f_ster_div_single * n_divertors
    p_div_rad_total_mw = p_plasma_rad_mw * f_ster_div_single * n_divertors
    return (
        deg_div_poloidal_plasma,
        f_ster_div_single,
        p_div_nuclear_heat_total_mw,
        p_div_rad_total_mw,
    )


def _divwade_hldiv_base(
    rmajor,
    rminor,
    aspect,
    b_plasma_toroidal_on_axis,
    b_plasma_poloidal_average,
    p_plasma_separatrix_mw,
    f_div_flux_expansion,
    nd_plasma_separatrix_electron,
    deg_div_field_plate,
    rad_fraction_sol,
):
    """Wade (2020) heat load (MW/m^2) before the divertor-count factor.

    Fractional powers use `safe_pow`. `b_plasma_toroidal_on_axis == 0` is a division singularity inside `atan`; it is not guarded.
    """
    r_omp = rmajor + rminor
    bp_omp = -b_plasma_poloidal_average * rmajor / r_omp
    bt_omp = -b_plasma_toroidal_on_axis * rmajor / r_omp

    lambda_eich = (
        1.35
        * safe_pow(p_plasma_separatrix_mw, -0.02)
        * rmajor**0.04
        * safe_pow(b_plasma_poloidal_average, -0.92)
        * safe_pow(aspect, 0.42)
    )

    spread_fact = (
        0.12
        * safe_pow(nd_plasma_separatrix_electron / 1e19, -0.02)
        * safe_pow(p_plasma_separatrix_mw, -0.21)
        * rmajor**0.71
        * safe_pow(b_plasma_poloidal_average, -0.82)
    )

    lambda_int = lambda_eich + 1.64 * spread_fact

    alpha_mid = jnp.degrees(jnp.arctan(bp_omp / bt_omp))
    alpha_div = f_div_flux_expansion * alpha_mid

    theta_div = jnp.arcsin(
        (1 + 1 / alpha_div**2) * jnp.sin(jnp.radians(deg_div_field_plate))
    )

    area_wetted = (
        2 * jnp.pi * rmajor * lambda_int * f_div_flux_expansion * jnp.sin(theta_div)
    )

    return p_plasma_separatrix_mw * (1 - rad_fraction_sol) / area_wetted


def calculate_divertor_heat_load_wade(
    rmajor,
    rminor,
    aspect,
    b_plasma_toroidal_on_axis,
    b_plasma_poloidal_average,
    p_plasma_separatrix_mw,
    f_div_flux_expansion,
    nd_plasma_separatrix_electron,
    deg_div_field_plate,
    rad_fraction_sol,
):
    """Divertor heat load (MW/m^2), Wade scaling, single null: the base heat load."""
    return _divwade_hldiv_base(
        rmajor,
        rminor,
        aspect,
        b_plasma_toroidal_on_axis,
        b_plasma_poloidal_average,
        p_plasma_separatrix_mw,
        f_div_flux_expansion,
        nd_plasma_separatrix_electron,
        deg_div_field_plate,
        rad_fraction_sol,
    )


def calculate_divertor_heat_load_wade_double_null(
    rmajor,
    rminor,
    aspect,
    b_plasma_toroidal_on_axis,
    b_plasma_poloidal_average,
    p_plasma_separatrix_mw,
    f_div_flux_expansion,
    nd_plasma_separatrix_electron,
    deg_div_field_plate,
    rad_fraction_sol,
    f_p_div_lower,
):
    """Divertor heat load (MW/m^2), Wade scaling, double null: `max(f * base, (1 - f) * base)` with `f = f_p_div_lower`.

    `max` is not differentiable at `f_p_div_lower == 0.5`.
    """
    hldiv_base = _divwade_hldiv_base(
        rmajor,
        rminor,
        aspect,
        b_plasma_toroidal_on_axis,
        b_plasma_poloidal_average,
        p_plasma_separatrix_mw,
        f_div_flux_expansion,
        nd_plasma_separatrix_electron,
        deg_div_field_plate,
        rad_fraction_sol,
    )

    hldiv_lower = f_p_div_lower * hldiv_base
    hldiv_upper = (1.0 - f_p_div_lower) * hldiv_base

    return jnp.maximum(hldiv_lower, hldiv_upper)
