"""Dimensionless plasma parameters (nu_star, rho_star, beta_McDonald)."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_sqrt
from processax.process.models import constants


def calculate_dimensionless_plasma_parameters(
    dlamie,
    vol_plasma,
    rmajor,
    b_plasma_toroidal_on_axis,
    eps,
    nd_plasma_electron_line,
    kappa,
    e_plasma_beta,
    plasma_current,
    m_ions_total_amu,
):
    """Collisionality nu_star, normalised gyroradius rho_star and McDonald beta, as a tuple."""
    nu_star = (
        1.0
        / constants.RMU0
        * (15.0 * constants.ELECTRON_CHARGE**4 * dlamie)
        / (4.0 * jnp.pi**1.5 * constants.EPSILON0**2)
        * vol_plasma**2
        * rmajor**2
        * b_plasma_toroidal_on_axis
        * safe_sqrt(eps)
        * nd_plasma_electron_line**3
        * kappa
        / (e_plasma_beta**2 * plasma_current)
    )

    rho_star = safe_sqrt(
        2.0
        * constants.PROTON_MASS
        * m_ions_total_amu
        * e_plasma_beta
        / (3.0 * vol_plasma * nd_plasma_electron_line)
    ) / (constants.ELECTRON_CHARGE * b_plasma_toroidal_on_axis * eps * rmajor)

    beta_mcdonald = (
        4.0
        / 3.0
        * constants.RMU0
        * e_plasma_beta
        / (vol_plasma * b_plasma_toroidal_on_axis**2)
    )

    return nu_star, rho_star, beta_mcdonald
