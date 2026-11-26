"""Exhaust physics: separatrix power metrics and radiation fraction."""

import jax.numpy as jnp


def calculate_radiation_fraction(p_plasma_rad_mw, p_plasma_heating_mw):
    """Radiation fraction P_rad / P_heat (dimensionless). Returns 0.0 when the heating power is zero."""
    zero_heating = p_plasma_heating_mw == 0
    safe_denominator = jnp.where(zero_heating, 1.0, p_plasma_heating_mw)
    return jnp.where(zero_heating, 0.0, p_plasma_rad_mw / safe_denominator)


def calculate_eu_demo_re_attachment_metric(
    p_plasma_separatrix_mw,
    b_plasma_toroidal_on_axis,
    q95,
    aspect,
    rmajor,
):
    """EU-DEMO divertor re-attachment metric, P_sep * B_t / (q95 * A * R0) (MW T / m)."""
    return (p_plasma_separatrix_mw * b_plasma_toroidal_on_axis) / (q95 * aspect * rmajor)


def calculate_psep_over_r_metric(p_plasma_separatrix_mw, rmajor):
    """Power crossing the separatrix per unit major radius, P_sep / R0 (MW / m)."""
    return p_plasma_separatrix_mw / rmajor
