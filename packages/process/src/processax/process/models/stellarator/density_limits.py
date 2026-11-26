"""Stellarator density limits: the Sudo volume-averaged limit and the ECRH parabolic limit."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_sqrt

_SUDO_COEFFICIENT = 0.25e20
"""Sudo line-averaged density limit prefactor."""


_ECRH_CUTOFF_COEFFICIENT = 3.142077e-4
"""ECRH cutoff density coefficient, per squared angular frequency."""


_ELECTRON_GYRO_COEFFICIENT = 1.76e11
"""Electron gyrofrequency per tesla (rad/s/T)."""


def calculate_sudo_density_limit(
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    rmajor,
    rminor,
    nd_plasma_electrons_vol_avg,
    nd_plasma_electron_line,
):
    """Maximum volume-averaged electron density (/m^3), Sudo limit. NaN where the square-root argument is not positive."""
    arg = p_plasma_loss_mw * b_plasma_toroidal_on_axis / (rmajor * rminor * rminor)

    valid = arg > 0.0
    safe_arg = jnp.where(valid, arg, 1.0)

    dnlamx = _SUDO_COEFFICIENT * safe_sqrt(safe_arg)

    limit = dnlamx * nd_plasma_electrons_vol_avg / nd_plasma_electron_line

    return jnp.where(valid, limit, jnp.nan)


def calculate_ecrh_density_limit_parabolic(
    gyro_frequency_max, b_plasma_toroidal_on_axis
):
    """ECRH density limit (/m^3) for the parabolic profile."""
    gyro_frequency_max_rad = gyro_frequency_max * 2.0 * jnp.pi

    gyro_frequency = jnp.minimum(
        _ELECTRON_GYRO_COEFFICIENT * b_plasma_toroidal_on_axis,
        gyro_frequency_max_rad,
    )

    # Restrict the field to the maximum available gyrotron frequency.
    bt_max = gyro_frequency_max_rad / _ELECTRON_GYRO_COEFFICIENT

    dlimit_ecrh = jnp.maximum(
        0.0, _ECRH_CUTOFF_COEFFICIENT * gyro_frequency * gyro_frequency
    )

    return dlimit_ecrh, bt_max
