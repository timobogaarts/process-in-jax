"""Plasma profile parameterisation: profile integrals, parabolic and pedestal profile values, and
pressure profiles.
"""

import jax.numpy as jnp
from jax.scipy.special import gamma, gammaln

from processax.process.models.safe_math import safe_sqrt

KILOELECTRON_VOLT = 1.602176634e-16

L_MODE_PROFILE_VALUES = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0)
"""`parabolic_parameterisation`'s own literals, in this module's argument order."""


def _beta(a, b):
    """Beta function B(a, b) via gammaln, as jax.scipy.special has none."""
    return jnp.exp(gammaln(a) + gammaln(b) - gammaln(a + b))


def _simpson(y, x):
    """Composite Simpson's rule on a non-uniform grid, matching scipy.integrate.simpson.
    The non-uniform form is used even on a uniform grid, so gradients with respect to profile_x are correct.
    """
    n_intervals = y.shape[0] - 1
    if n_intervals % 2:
        raise ValueError(
            f"{y.shape[0]} profile points means {n_intervals} intervals (odd); "
            f"`scipy.integrate.simpson` falls back to a different rule there and this "
            f"port would silently disagree. PROCESS's default is 201 points"
        )
    h = x[1:] - x[:-1]
    h0, h1 = h[0::2], h[1::2]
    y0, y1, y2 = y[0:-1:2], y[1::2], y[2::2]
    hsum = h0 + h1
    return jnp.sum(
        hsum
        / 6.0
        * ((2.0 - h1 / h0) * y0 + hsum**2 / (h0 * h1) * y1 + (2.0 - h0 / h1) * y2)
    )


def calculate_ion_vol_avg_temperature_from_ratio(
    f_temp_plasma_ion_electron,
    temp_plasma_electron_vol_avg_kev,
):
    """Volume-averaged ion temperature (keV): the electron temperature at the ratio f_temp_plasma_ion_electron."""
    return f_temp_plasma_ion_electron * temp_plasma_electron_vol_avg_kev


def calculate_parabolic_profile_values(
    alphan,
    alphat,
    nd_plasma_electrons_vol_avg,
    temp_plasma_electron_vol_avg_kev,
    temp_plasma_ion_vol_avg_kev,
):
    """Line-averaged and density-weighted profile values for a parabolic profile."""
    f_temp_plasma_electron_density_vol_avg = (
        (1.0 + alphan) * (1.0 + alphat) / (1.0 + alphan + alphat)
    )

    nd_plasma_electron_line = (
        nd_plasma_electrons_vol_avg
        * (1.0 + alphan)
        * (gamma(0.5) / 2.0)
        * gamma(alphan + 1.0)
        / gamma(alphan + 1.5)
    )
    temp_plasma_electron_line_avg_kev = (
        temp_plasma_electron_vol_avg_kev
        * (1.0 + alphat)
        * (gamma(0.5) / 2.0)
        * gamma(alphat + 1.0)
        / gamma(alphat + 1.5)
    )

    temp_plasma_electron_density_weighted_kev = (
        temp_plasma_electron_vol_avg_kev * f_temp_plasma_electron_density_vol_avg
    )
    temp_plasma_ion_density_weighted_kev = (
        temp_plasma_ion_vol_avg_kev * f_temp_plasma_electron_density_vol_avg
    )

    return (
        f_temp_plasma_electron_density_vol_avg,
        nd_plasma_electron_line,
        temp_plasma_electron_line_avg_kev,
        temp_plasma_electron_density_weighted_kev,
        temp_plasma_ion_density_weighted_kev,
    )


def lmode_profile_values():
    """The seven pedestal fields at their L-mode values."""
    return tuple(jnp.asarray(value) for value in L_MODE_PROFILE_VALUES)


def calculate_pedestal_profile_values(
    profile_x,
    ne_profile_y,
    te_profile_y,
    ne_profile_integ,
    te_profile_integ,
    temp_plasma_ion_vol_avg_kev,
    temp_plasma_electron_vol_avg_kev,
    nd_plasma_separatrix_electron,
    nd_plasma_electrons_vol_avg,
):
    """Density-weighted profile values for a pedestal profile, integrated over
    the profile arrays. profile_dx is not an argument: scipy ignores it when x is given.
    """
    integ1 = _simpson(profile_x * ne_profile_y * te_profile_y, profile_x)
    integ2 = _simpson(profile_x * ne_profile_y, profile_x)

    temp_plasma_electron_density_weighted_kev = integ1 / integ2
    temp_plasma_ion_density_weighted_kev = (
        temp_plasma_ion_vol_avg_kev
        / temp_plasma_electron_vol_avg_kev
        * temp_plasma_electron_density_weighted_kev
    )
    f_temp_plasma_electron_density_vol_avg = (
        temp_plasma_electron_density_weighted_kev / temp_plasma_electron_vol_avg_kev
    )

    # Scrape-off density over volume-averaged density, floored against division by zero.
    prn1 = jnp.maximum(0.01, nd_plasma_separatrix_electron / nd_plasma_electrons_vol_avg)

    return (
        temp_plasma_electron_density_weighted_kev,
        temp_plasma_ion_density_weighted_kev,
        f_temp_plasma_electron_density_vol_avg,
        ne_profile_integ,
        te_profile_integ,
        prn1,
    )


def calculate_profile_factors(
    ne_profile_y,
    te_profile_y,
    nd_plasma_electron_on_axis,
    temp_plasma_electron_on_axis_kev,
    nd_plasma_ions_on_axis,
    temp_plasma_ion_on_axis_kev,
    nd_plasma_ions_total_vol_avg,
    nd_plasma_electrons_vol_avg,
    nd_plasma_fuel_ions_vol_avg,
    f_temp_plasma_ion_electron,
    temp_plasma_electron_density_weighted_kev,
    temp_plasma_ion_density_weighted_kev,
    alphan,
    alphat,
    alphaj,
    plasma_current,
    a_plasma_poloidal,
):
    """Plasma pressure profiles and central current density, for either pedestal setting. Four of the
    eight returns are profile arrays. Pressure uses density-weighted temperatures, since <nT> !=
    <n><T>.
    """
    pres_plasma_thermal_on_axis = (
        nd_plasma_electron_on_axis * temp_plasma_electron_on_axis_kev
        + nd_plasma_ions_on_axis * temp_plasma_ion_on_axis_kev
    ) * KILOELECTRON_VOLT

    pres_plasma_electron_profile = ne_profile_y * (te_profile_y * KILOELECTRON_VOLT)

    pres_plasma_ion_total_profile = (
        nd_plasma_ions_total_vol_avg * (ne_profile_y / nd_plasma_electrons_vol_avg)
    ) * (te_profile_y * KILOELECTRON_VOLT * f_temp_plasma_ion_electron)

    pres_plasma_thermal_total_profile = (
        pres_plasma_electron_profile + pres_plasma_ion_total_profile
    )

    pres_plasma_fuel_profile = (
        nd_plasma_fuel_ions_vol_avg * (ne_profile_y / nd_plasma_electrons_vol_avg)
    ) * (te_profile_y * KILOELECTRON_VOLT * f_temp_plasma_ion_electron)

    alphap = alphan + alphat

    pres_plasma_thermal_vol_avg = (
        nd_plasma_electrons_vol_avg * temp_plasma_electron_density_weighted_kev
        + nd_plasma_ions_total_vol_avg * temp_plasma_ion_density_weighted_kev
    ) * KILOELECTRON_VOLT

    # Central current density (A/m^2) for a parabolic current profile.
    j_plasma_on_axis = plasma_current * 2 / (_beta(0.5, alphaj + 1) * a_plasma_poloidal)

    return (
        pres_plasma_thermal_on_axis,
        pres_plasma_electron_profile,
        pres_plasma_ion_total_profile,
        pres_plasma_thermal_total_profile,
        pres_plasma_fuel_profile,
        alphap,
        pres_plasma_thermal_vol_avg,
        j_plasma_on_axis,
    )


def calculate_parabolic_gradient_lengths(
    alphat,
    alphan,
    temp_plasma_electron_on_axis_kev,
    nd_plasma_electron_on_axis,
    rminor,
):
    """Normalised gradient lengths at the steepest point, for a parabolic profile.
    alpha > 1: rho_max = 1 / sqrt(2 alpha - 1). 0 < alpha <= 1: rho_max is pinned at 0.9, an approximation.
    alpha <= 0: PROCESS raises; here the result is non-finite.
    """
    gradient_length_te = _gradient_length(
        alphat, temp_plasma_electron_on_axis_kev, rminor
    )
    gradient_length_ne = _gradient_length(alphan, nd_plasma_electron_on_axis, rminor)
    return gradient_length_te, gradient_length_ne


def _gradient_length(alpha, on_axis_value, rminor):
    """One profile's normalised gradient length, shared by the electron temperature and density cases."""
    steep = alpha > 1.0

    # Clamp the alpha > 1 base so the untaken jnp.where branch stays finite.
    safe_alpha = jnp.where(steep, alpha, 2.0)

    rho_steep = 1.0 / safe_sqrt(-1.0 + 2.0 * safe_alpha)
    dvdrho_steep = (
        -(2.0**safe_alpha)
        * (-1.0 + safe_alpha) ** (-1.0 + safe_alpha)
        * safe_alpha
        * (-1.0 + 2.0 * safe_alpha) ** (0.5 - safe_alpha)
        * on_axis_value
    )

    rho_boxy = 0.9
    dvdrho_boxy = (
        -2.0 * alpha * rho_boxy * (1.0 - rho_boxy**2) ** (-1.0 + alpha) * on_axis_value
    )

    rho_max = jnp.where(steep, rho_steep, rho_boxy)
    dvdrho_max = jnp.where(steep, dvdrho_steep, dvdrho_boxy)
    v_max = on_axis_value * (1.0 - rho_max**2) ** alpha

    gradient_length = -dvdrho_max * rminor * rho_max / v_max

    return jnp.where(alpha > 0.0, gradient_length, jnp.nan)
