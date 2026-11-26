"""Electron and ion density and temperature profiles, on-axis values and Greenwald-fraction conversions."""

import jax.numpy as jnp

from processax.process.models.physics.plasma_profiles import _beta, _simpson

GREENWALD_COEFFICIENT = 1.0e14
"""`PlasmaDensityLimit.calculate_greenwald_density_limit`'s coefficient.

`n_GW = 1e14 * I_p / (pi * a^2)` with `I_p` in A and `a` in m. See `_greenwald_limit`.
"""

NCORE_FLOOR = 1.0e-6
"""Floor `NeProfile.ncore` substitutes when its closed form goes negative."""

TEMPERATURE_FLOOR_KEV = 1.0e-8
"""Floor on the `TeProfile` parabolic branch, so profile values never reach 0 and
divide by zero downstream. 1e-8 keV changes no calculation."""


def _greenwald_limit(plasma_current, rminor):
    """Greenwald density limit (m^-3)."""
    return GREENWALD_COEFFICIENT * plasma_current / (jnp.pi * rminor**2)


def calculate_profile_grid(n_plasma_profile_elements):
    """Normalised radius grid (n_points,) and its spacing. n_plasma_profile_elements is a static shape
    argument. profile_dx is unused by the consumers: scipy ignores dx when x is given.
    """
    profile_x = jnp.arange(n_plasma_profile_elements, dtype=float)
    profile_x = profile_x / jnp.max(profile_x)
    profile_dx = jnp.max(profile_x) / (n_plasma_profile_elements - 1)
    return profile_x, profile_dx


def integrate_profile_y(profile_y, profile_x):
    """Simpson integral of a profile over the normalised radius, rho in [0, 1]."""
    return _simpson(profile_y, profile_x)


def calculate_density_profile(
    rho,
    radius_plasma_pedestal_density_norm,
    nd_plasma_electron_on_axis,
    nd_plasma_pedestal_electron,
    nd_plasma_separatrix_electron,
    alphan,
):
    """Electron density (m^-3) at each normalised radius, pedestal form.
    The parabolic arm is unreachable: this formula overwrites it. The parabolic case goes through
    parabolic_parameterisation, which resets the pedestal inputs so this reduces to n0 * (1 - rho^2)^alphan.
    The (1 - rho^2) base is clamped where rho > rped, and (1 - rho) / (1 - rped) is substituted at rped == 1,
    so the untaken branches stay finite.
    """
    inside = rho <= radius_plasma_pedestal_density_norm

    base = 1.0 - (rho / radius_plasma_pedestal_density_norm) ** 2
    safe_base = jnp.where(base > 0.0, base, 1.0)
    shape = jnp.where(base > 0.0, safe_base**alphan, 0.0)
    core = (
        nd_plasma_pedestal_electron
        + (nd_plasma_electron_on_axis - nd_plasma_pedestal_electron) * shape
    )

    span = 1.0 - radius_plasma_pedestal_density_norm
    safe_span = jnp.where(span != 0.0, span, 1.0)
    edge = (
        nd_plasma_separatrix_electron
        + (nd_plasma_pedestal_electron - nd_plasma_separatrix_electron)
        * (1.0 - rho)
        / safe_span
    )

    return jnp.where(inside, core, edge)


def calculate_parabolic_temperature_profile(
    rho, temp_plasma_electron_on_axis_kev, alphat
):
    """Electron temperature (keV) for a parabolic profile, floored at TEMPERATURE_FLOOR_KEV.
    The base is substituted at the outer grid point, where the derivative with respect to alphat would be nan.
    """
    base = 1.0 - rho**2
    safe_base = jnp.where(base > 0.0, base, 1.0)
    shape = jnp.where(base > 0.0, safe_base**alphat, 0.0)
    return jnp.maximum(temp_plasma_electron_on_axis_kev * shape, TEMPERATURE_FLOOR_KEV)


def calculate_pedestal_temperature_profile(
    rho,
    radius_plasma_pedestal_temp_norm,
    temp_plasma_electron_on_axis_kev,
    temp_plasma_pedestal_kev,
    temp_plasma_separatrix_kev,
    alphat,
    tbeta,
):
    """Electron temperature (keV) for a pedestal profile.
    PROCESS raises on a negative temperature. Here the whole profile is returned non-finite instead.
    """
    inside = rho <= radius_plasma_pedestal_temp_norm

    ratio = rho / radius_plasma_pedestal_temp_norm
    safe_ratio = jnp.where(ratio > 0.0, ratio, 1.0)
    ratio_pow = jnp.where(ratio > 0.0, safe_ratio**tbeta, 0.0)

    base = 1.0 - ratio_pow
    safe_base = jnp.where(base > 0.0, base, 1.0)
    shape = jnp.where(base > 0.0, safe_base**alphat, 0.0)
    core = (
        temp_plasma_pedestal_kev
        + (temp_plasma_electron_on_axis_kev - temp_plasma_pedestal_kev) * shape
    )

    span = 1.0 - radius_plasma_pedestal_temp_norm
    safe_span = jnp.where(span != 0.0, span, 1.0)
    edge = (
        temp_plasma_separatrix_kev
        + (temp_plasma_pedestal_kev - temp_plasma_separatrix_kev)
        * (1.0 - rho)
        / safe_span
    )

    profile_y = jnp.where(inside, core, edge)

    # Non-finite profile where PROCESS raises.
    return jnp.where(jnp.min(profile_y) < 0.0, jnp.nan, profile_y)


def ncore(
    radius_plasma_pedestal_density_norm,
    nd_plasma_pedestal_electron,
    nd_plasma_separatrix_electron,
    nd_plasma_electrons_vol_avg,
    alphan,
):
    """Central electron density of a pedestal profile (m^-3).
    Floored at 1e-6 when the closed form goes negative, as in PROCESS.
    """
    rped = radius_plasma_pedestal_density_norm
    value = (
        1.0
        / (3.0 * rped**2)
        * (
            3.0 * nd_plasma_electrons_vol_avg * (1.0 + alphan)
            + nd_plasma_separatrix_electron * (1.0 + alphan) * (-2.0 + rped + rped**2)
            - nd_plasma_pedestal_electron
            * ((1.0 + alphan) * (1.0 + rped) + (alphan - 2.0) * rped**2)
        )
    )
    return jnp.where(value < 0.0, NCORE_FLOOR, value)


def tcore(
    radius_plasma_pedestal_temp_norm,
    temp_plasma_pedestal_kev,
    temp_plasma_separatrix_kev,
    temp_plasma_electron_vol_avg_kev,
    alphat,
    tbeta,
):
    """Central electron temperature of a pedestal profile (keV). Unfloored: a negative result is caught
    in calculate_pedestal_temperature_profile.
    """
    rped = radius_plasma_pedestal_temp_norm
    return temp_plasma_pedestal_kev + (
        tbeta
        * (
            3.0 * temp_plasma_electron_vol_avg_kev
            + temp_plasma_separatrix_kev * (-2.0 + rped + rped**2)
            - temp_plasma_pedestal_kev * (1.0 + rped + rped**2)
        )
    ) / (6.0 * rped**2 * _beta(1.0 + alphat, 2.0 / tbeta))


def calculate_parabolic_on_axis_densities(
    nd_plasma_electrons_vol_avg, nd_plasma_ions_total_vol_avg, alphan
):
    """On-axis electron and ion densities (m^-3) for a parabolic profile."""
    nd_plasma_electron_on_axis = nd_plasma_electrons_vol_avg * (1.0 + alphan)
    nd_plasma_ions_on_axis = (
        nd_plasma_ions_total_vol_avg
        / nd_plasma_electrons_vol_avg
        * nd_plasma_electron_on_axis
    )
    return nd_plasma_electron_on_axis, nd_plasma_ions_on_axis


def calculate_pedestal_on_axis_densities(
    radius_plasma_pedestal_density_norm,
    nd_plasma_pedestal_electron,
    nd_plasma_separatrix_electron,
    nd_plasma_electrons_vol_avg,
    nd_plasma_ions_total_vol_avg,
    alphan,
):
    """On-axis electron and ion densities (m^-3) for a pedestal profile."""
    nd_plasma_electron_on_axis = ncore(
        radius_plasma_pedestal_density_norm,
        nd_plasma_pedestal_electron,
        nd_plasma_separatrix_electron,
        nd_plasma_electrons_vol_avg,
        alphan,
    )
    nd_plasma_ions_on_axis = (
        nd_plasma_ions_total_vol_avg
        / nd_plasma_electrons_vol_avg
        * nd_plasma_electron_on_axis
    )
    return nd_plasma_electron_on_axis, nd_plasma_ions_on_axis


def calculate_parabolic_on_axis_temperatures(
    temp_plasma_electron_vol_avg_kev, temp_plasma_ion_vol_avg_kev, alphat
):
    """On-axis electron and ion temperatures (keV) for a parabolic profile."""
    temp_plasma_electron_on_axis_kev = temp_plasma_electron_vol_avg_kev * (1.0 + alphat)
    temp_plasma_ion_on_axis_kev = (
        temp_plasma_ion_vol_avg_kev
        / temp_plasma_electron_vol_avg_kev
        * temp_plasma_electron_on_axis_kev
    )
    return temp_plasma_electron_on_axis_kev, temp_plasma_ion_on_axis_kev


def calculate_pedestal_on_axis_temperatures(
    radius_plasma_pedestal_temp_norm,
    temp_plasma_pedestal_kev,
    temp_plasma_separatrix_kev,
    temp_plasma_electron_vol_avg_kev,
    temp_plasma_ion_vol_avg_kev,
    alphat,
    tbeta,
):
    """On-axis electron and ion temperatures (keV) for a pedestal profile."""
    temp_plasma_electron_on_axis_kev = tcore(
        radius_plasma_pedestal_temp_norm,
        temp_plasma_pedestal_kev,
        temp_plasma_separatrix_kev,
        temp_plasma_electron_vol_avg_kev,
        alphat,
        tbeta,
    )
    temp_plasma_ion_on_axis_kev = (
        temp_plasma_ion_vol_avg_kev
        / temp_plasma_electron_vol_avg_kev
        * temp_plasma_electron_on_axis_kev
    )
    return temp_plasma_electron_on_axis_kev, temp_plasma_ion_on_axis_kev


def calculate_greenwald_density_fractions(
    nd_plasma_pedestal_electron,
    nd_plasma_separatrix_electron,
    plasma_current,
    rminor,
):
    """Pedestal and separatrix densities as fractions of the Greenwald limit."""
    limit = _greenwald_limit(plasma_current, rminor)
    return nd_plasma_pedestal_electron / limit, nd_plasma_separatrix_electron / limit


def calculate_pedestal_separatrix_densities(
    f_nd_plasma_pedestal_greenwald,
    f_nd_plasma_separatrix_greenwald,
    plasma_current,
    rminor,
):
    """Pedestal and separatrix densities (m^-3) from their Greenwald fractions. The default PROCESS
    setting.
    """
    limit = _greenwald_limit(plasma_current, rminor)
    return (
        f_nd_plasma_pedestal_greenwald * limit,
        f_nd_plasma_separatrix_greenwald * limit,
    )
