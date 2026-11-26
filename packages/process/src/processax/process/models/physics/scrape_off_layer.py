"""Scrape-off layer (SOL) power decay lengths and parallel power fluxes."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow


def calculate_eich2013_sol_power_decay_length(
    p_plasma_separatrix_mw: float,
    rmajor: float,
    b_plasma_surface_poloidal_average: float,
    aspect: float,
) -> float:
    """Eich 2013 SOL power decay length, lambda_q."""
    return (
        1.35e-3
        * safe_pow(p_plasma_separatrix_mw, -0.02)
        * safe_pow(rmajor, 0.04)
        * safe_pow(b_plasma_surface_poloidal_average, -0.92)
        * safe_pow(aspect, -0.42)
    )


def calculate_mast2014_sol_power_decay_length_1(
    p_plasma_separatrix_mw: float,
    b_plasma_surface_poloidal_average: float,
) -> float:
    """MAST 2014 SOL power decay length, lambda_q, fit 1."""
    return (
        1.84e-3
        * safe_pow(p_plasma_separatrix_mw, 0.18)
        * safe_pow(b_plasma_surface_poloidal_average, -0.68)
    )


def calculate_mast2014_sol_power_decay_length_2(
    p_plasma_separatrix_mw: float,
    cur_plasma_ma: float,
) -> float:
    """MAST 2014 SOL power decay length, lambda_q, fit 2. Takes the plasma current in MA."""
    return (
        4.57e-3 * safe_pow(p_plasma_separatrix_mw, 0.22) * safe_pow(cur_plasma_ma, -0.64)
    )


def calculate_mast2014_sol_power_decay_length_2_from_plasma_current(
    p_plasma_separatrix_mw_raw,
    plasma_current,
):
    """MAST 2014 fit 2 with the plasma current in A, converted to MA."""
    return calculate_mast2014_sol_power_decay_length_2(
        p_plasma_separatrix_mw_raw, plasma_current / 1.0e6
    )


def calculate_upstream_sol_outboard_parallel_area(
    rmajor: float,
    rminor: float,
    len_plasma_sol_power_decay: float,
    b_plasma_outboard_total: float,
    b_plasma_surface_poloidal_average: float,
) -> float:
    """Outboard SOL upstream parallel area, A_par,u. Division by b_plasma_outboard_total is unguarded:
    zero gives inf.
    """
    return (
        (2 * jnp.pi * (rmajor + rminor))
        * len_plasma_sol_power_decay
        * (b_plasma_surface_poloidal_average / b_plasma_outboard_total)
    )


def outboard_sol_power_decay_length(len_plasma_sol_power_decay):
    """Outboard SOL power decay length of the fit the machine selects."""
    return len_plasma_sol_power_decay


def outboard_sol_parallel_power_flux(
    p_plasma_separatrix_mw_raw, a_plasma_outboard_sol_parallel
):
    """Outboard SOL parallel power flux of the selected fit (MW/m^2)."""
    return p_plasma_separatrix_mw_raw / a_plasma_outboard_sol_parallel


def outboard_sol_eich13_parallel_power_flux(
    p_plasma_separatrix_mw_raw, a_plasma_outboard_sol_eich13_parallel
):
    """Outboard SOL parallel power flux from the Eich 2013 fit (MW/m^2)."""
    return p_plasma_separatrix_mw_raw / a_plasma_outboard_sol_eich13_parallel
