"""Toroidal field at the plasma midplane and its radial profile."""

import jax.numpy as jnp


def calculate_plasma_inboard_toroidal_field(b_plasma_toroidal_on_axis, rmajor, rminor):
    """Toroidal field at the inboard midplane, B_T(R0 - a) (T). Singular at rmajor == rminor (aspect
    ratio 1).
    """
    return rmajor * b_plasma_toroidal_on_axis / (rmajor - rminor)


def calculate_plasma_outboard_toroidal_field(b_plasma_toroidal_on_axis, rmajor, rminor):
    """Toroidal field at the outboard midplane, B_T(R0 + a) (T)."""
    return rmajor * b_plasma_toroidal_on_axis / (rmajor + rminor)


def calculate_toroidal_field_profile(
    b_plasma_toroidal_on_axis, rmajor, rminor, n_plasma_profile_elements
):
    """Toroidal field across the midplane, 1/R dependence, at 2 * n_plasma_profile_elements points (T).
    The element count must be a concrete int under jit: declare it static.
    """
    rho = jnp.linspace(rmajor - rminor, rmajor + rminor, 2 * n_plasma_profile_elements)
    rho = jnp.where(rho == 0, 1e-10, rho)
    return rmajor * b_plasma_toroidal_on_axis / rho
