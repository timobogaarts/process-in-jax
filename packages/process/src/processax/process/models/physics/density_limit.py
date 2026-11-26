"""Plasma density limits (Greenwald and the other published models) and the Greenwald fraction."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow, safe_sqrt


def calculate_asdex_density_limit(p_perp, b_plasma_toroidal_on_axis, q95, rmajor, prn1):
    """Old ASDEX density limit (m^-3)."""
    return (
        1.54e20
        * safe_pow(p_perp, 0.43)
        * safe_pow(b_plasma_toroidal_on_axis, 0.31)
        / safe_pow(q95 * rmajor, 0.45)
    ) / prn1


def calculate_borrass_iter_i_density_limit(
    p_perp, b_plasma_toroidal_on_axis, q95, rmajor, prn1
):
    """Borrass ITER I density limit (m^-3)."""
    return (
        1.8e20
        * safe_pow(p_perp, 0.53)
        * safe_pow(b_plasma_toroidal_on_axis, 0.31)
        / safe_pow(q95 * rmajor, 0.22)
    ) / prn1


def calculate_borrass_iter_ii_density_limit(
    p_perp, b_plasma_toroidal_on_axis, q95, rmajor, prn1
):
    """Borrass ITER II density limit (m^-3)."""
    return (
        0.5e20
        * safe_pow(p_perp, 0.57)
        * safe_pow(b_plasma_toroidal_on_axis, 0.31)
        / safe_pow(q95 * rmajor, 0.09)
    ) / prn1


def calculate_jet_edge_radiation_density_limit(
    zeff, p_hcd_injected_total_mw, prn1, qcyl
):
    """JET edge radiation density limit (m^-3). Returns 0.0 when denom <= 0. The sqrt argument uses a
    safe denominator, so the untaken branch has no NaN gradient.
    """
    denom = (zeff - 1.0) * (1.0 - 4.0 / (3.0 * qcyl))
    positive = denom > 0.0
    safe_denom = jnp.where(positive, denom, 1.0)
    return jnp.where(
        positive,
        (1.0e20 * safe_sqrt(p_hcd_injected_total_mw / safe_denom)) / prn1,
        0.0,
    )


def calculate_jet_simple_density_limit(
    b_plasma_toroidal_on_axis, p_plasma_separatrix_mw, rmajor, prn1
):
    """JET simplified density limit (m^-3)."""
    return (
        0.237e20 * b_plasma_toroidal_on_axis * safe_sqrt(p_plasma_separatrix_mw) / rmajor
    ) / prn1


def calculate_hugill_murakami_density_limit(b_plasma_toroidal_on_axis, rmajor, qcyl):
    """Hugill-Murakami density limit (m^-3)."""
    return 3.0e20 * b_plasma_toroidal_on_axis / (rmajor * qcyl)


def calculate_greenwald_density_limit(c_plasma, rminor):
    """Greenwald density limit, n_GW (m^-3)."""
    return 1.0e14 * c_plasma / (jnp.pi * rminor**2)


def calculate_asdex_new_density_limit(p_hcd_injected_total_mw, c_plasma, q95, prn1):
    """ASDEX Upgrade new density limit (m^-3)."""
    return (
        1.0e20
        * 0.506
        * (safe_pow(p_hcd_injected_total_mw, 0.396) * safe_pow(c_plasma / 1.0e6, 0.265))
        / safe_pow(q95, 0.323)
    ) / prn1


def select_enforced_density_limit_greenwald(nd_plasma_electron_max_array_7):
    """The Greenwald arm of the density limit dispatch: a bare index into the model array."""
    return nd_plasma_electron_max_array_7


def calculate_greenwald_fraction(
    nd_plasma_electron_line, nd_plasma_electron_max_array_7
):
    """Greenwald fraction, n / n_GW (dimensionless)."""
    return nd_plasma_electron_line / nd_plasma_electron_max_array_7
