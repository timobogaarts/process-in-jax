"""Plasma current scalings and the cylindrical safety factor."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow
from processax.process.models import constants

RMU0 = constants.RMU0
"""Vacuum permeability (H/m), imported from `models.constants`."""


def calculate_cyclindrical_plasma_current(
    rminor, rmajor, q95, b_plasma_toroidal_on_axis
):
    """Plasma current of the equivalent circular cylindrical plasma (A)."""
    return (2.0 * jnp.pi / RMU0) * rminor**2 / (rmajor * q95) * b_plasma_toroidal_on_axis


def calculate_current_coefficient_ipdg89(eps, kappa95, triang95):
    """Shaping coefficient fq of the IPDG89 plasma current scaling."""
    return (
        0.5
        * (1.17 - 0.65 * eps)
        / ((1.0 - eps * eps) ** 2)
        * (1.0 + kappa95**2 * (1.0 + 2.0 * triang95**2 - 1.2 * triang95**3))
    )


def calculate_plasma_current_ipdg89(
    eps, kappa95, triang95, rminor, rmajor, q95, b_plasma_toroidal_on_axis
):
    """Plasma current (A) from the IPDG89 scaling.
    Requires triang95 >= 0; negative triangularity is refused by the caller.
    """
    return calculate_cyclindrical_plasma_current(
        rminor=rminor,
        rmajor=rmajor,
        q95=q95,
        b_plasma_toroidal_on_axis=b_plasma_toroidal_on_axis,
    ) * calculate_current_coefficient_ipdg89(eps=eps, kappa95=kappa95, triang95=triang95)


def calculate_current_coefficient_fiesta(eps, kappa, triang):
    """Shaping coefficient fq of the FIESTA ST plasma current scaling.
    triang ** 0.060 uses safe_pow: same value as PROCESS, but the derivative at triang == 0 is 0, not inf.
    Requires triang > 0; the caller refuses negative triangularity.
    """
    return 0.538 * (1.0 + 2.440 * eps**2.736) * kappa**2.154 * safe_pow(triang, 0.060)


def calculate_plasma_current_fiesta(
    eps, kappa, triang, rminor, rmajor, q95, b_plasma_toroidal_on_axis
):
    """Plasma current (A) from the FIESTA ST scaling. Requires triang >= 0."""
    return calculate_cyclindrical_plasma_current(
        rminor=rminor,
        rmajor=rmajor,
        q95=q95,
        b_plasma_toroidal_on_axis=b_plasma_toroidal_on_axis,
    ) * calculate_current_coefficient_fiesta(eps=eps, kappa=kappa, triang=triang)


def calculate_cylindrical_safety_factor(
    rmajor, rminor, plasma_current, b_plasma_toroidal_on_axis, kappa95, triang95
):
    """Cylindrical safety factor qstar (dimensionless), IPDG89 guidelines.
    Known defect kept as in PROCESS: the division by a quotient is non-differentiable at
    b_plasma_toroidal_on_axis == 0 (the gradient is nan there).
    """
    return (
        ((2 * jnp.pi) / RMU0)
        * rminor**2
        / (rmajor * plasma_current / b_plasma_toroidal_on_axis)
        * 0.5
        * (1.0 + kappa95**2 * (1.0 + 2.0 * triang95**2 - 1.2 * triang95**3))
    )


def calculate_current_profile_index_wesson(qstar, q0):
    """Wesson current-profile index alphaj (dimensionless)."""
    return qstar / q0 - 1.0


def calculate_internal_inductance_wesson(alphaj):
    """Normalised plasma internal inductance li from the Wesson scaling (dimensionless)."""
    return jnp.log(1.65 + 0.89 * alphaj)
