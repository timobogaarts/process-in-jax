"""Radiation power: impurity line radiation, synchrotron radiation and the total radiated power."""

import jax
import jax.numpy as jnp

from processax.process.models.physics.composition import all_impurity_fractions
from processax.process.models.safe_math import safe_pow
from processax.process.models.physics.plasma_profiles import _simpson

W_TO_MW = 1.0e-6
"""`integrate_radiation_loss_profiles`'s W/m^3 -> MW/m^3 factor."""

PROFILE_INTEGRAL_JACOBIAN = 2.0
"""The factor 2 in `integrate_radiation_loss_profiles`.

`2 * integral_0^1 rho f(rho) drho` is the volume average of `f` over a circular
cross-section. PROCESS's own comment there points at
`github.com/ukaea/PROCESS/issues/3968` for why the `rho` weight and the 2 are correct
and not a leftover; carried through unchanged.
"""


def calculate_impurity_radiation_power_density(
    nd_electron_profile,
    temp_electron_profile_kev,
    f_nd_impurity_electron,
    temp_impurity_kev,
    pden_impurity_lz_nd_temp,
):
    """One impurity species' radiated power density profile (W/m^3), log-log interpolated in
    temperature. Known defect kept as in PROCESS: outside the table temperature range the clamp
    writes the loss function L itself into the result instead of zero. The result is off by roughly
    f_nd * n_e^2.
    """
    # Log-log linear interpolation: a piecewise power law in T_e.
    power_loss_function = jnp.exp(
        jnp.interp(
            jnp.log(temp_electron_profile_kev),
            jnp.log(temp_impurity_kev),
            jnp.log(pden_impurity_lz_nd_temp),
        )
    )

    pden_impurity_profile = (
        f_nd_impurity_electron
        * nd_electron_profile
        * nd_electron_profile
        * power_loss_function
    )

    # Both clamps as in PROCESS (see the defect note in the docstring).
    pden_impurity_profile = jnp.where(
        temp_electron_profile_kev <= temp_impurity_kev[0],
        pden_impurity_lz_nd_temp[0],
        pden_impurity_profile,
    )
    return jnp.where(
        temp_electron_profile_kev >= temp_impurity_kev[-1],
        pden_impurity_lz_nd_temp[-1],
        pden_impurity_profile,
    )


def create_f_rad_core_profile(
    profile_x, radius_plasma_core_norm, f_p_plasma_core_rad_reduction
):
    """Core-region weight profile: f inside radius_plasma_core_norm, 0 outside. It is a step in its inputs, so
    finite differences are meaningless when a grid point sits on the boundary.
    """
    return jnp.where(
        profile_x < radius_plasma_core_norm, f_p_plasma_core_rad_reduction, 0.0
    )


def calculate_impurity_radiation_totals(
    profile_x,
    nd_electron_profile,
    temp_electron_profile_kev,
    f_nd_impurity_electron_array,
    temp_impurity_kev_array,
    pden_impurity_lz_nd_temp_array,
    radius_plasma_core_norm,
    f_p_plasma_core_rad_reduction,
):
    """Volume-averaged total and core impurity radiation power densities (MW/m^3), summed over the
    selected species (relative density above 1e-30) in ascending index order.
    """
    per_species = jax.vmap(
        calculate_impurity_radiation_power_density, in_axes=(None, None, 0, 0, 0)
    )(
        nd_electron_profile,
        temp_electron_profile_kev,
        f_nd_impurity_electron_array,
        temp_impurity_kev_array,
        pden_impurity_lz_nd_temp_array,
    )
    pden_impurity_radiation_profile = jnp.sum(per_species, axis=0)

    f_rad_core_profile = create_f_rad_core_profile(
        profile_x, radius_plasma_core_norm, f_p_plasma_core_rad_reduction
    )

    pden_impurity_rad_profile = pden_impurity_radiation_profile * profile_x
    pden_impurity_core_rad_profile = pden_impurity_radiation_profile * (
        profile_x * f_rad_core_profile
    )

    scale = PROFILE_INTEGRAL_JACOBIAN * W_TO_MW
    return (
        scale * _simpson(pden_impurity_rad_profile, profile_x),
        scale * _simpson(pden_impurity_core_rad_profile, profile_x),
    )


def psync_albajar_fidone(
    nd_plasma_electron_on_axis,
    rminor,
    b_plasma_toroidal_on_axis,
    aspect,
    alphan,
    alphat,
    tbeta,
    temp_plasma_electron_on_axis_kev,
    f_sync_reflect,
    rmajor,
    kappa,
    vol_plasma,
):
    """Synchrotron radiation power density (MW/m^3), Albajar-Fidone fit.
    Non-finite where the base tbeta**1.53 + 1.87 alphat - 0.16 is <= 0, as in PROCESS.
    """
    ne0_20 = 1.0e-20 * nd_plasma_electron_on_axis

    p_a0 = 6.04e3 * (rminor * ne0_20) / b_plasma_toroidal_on_axis

    g_function = 0.93 * (1.0 + 0.85 * jnp.exp(-0.82 * aspect))

    k_function = (
        (alphan + 3.87 * alphat + 1.46) ** -0.79
        * (1.98 + alphat) ** 1.36
        * tbeta**2.14
        * (tbeta**1.53 + 1.87 * alphat - 0.16) ** -1.33
    )

    dum = (
        1.0
        + 0.12
        * (temp_plasma_electron_on_axis_kev / safe_pow(p_a0, 0.41))
        * safe_pow(1.0 - f_sync_reflect, 0.41)
    ) ** -1.51

    p_sync_mw = (
        3.84e-8
        * safe_pow(1.0 - f_sync_reflect, 0.62)
        * rmajor
        * rminor**1.38
        * safe_pow(kappa, 0.79)
        * b_plasma_toroidal_on_axis**2.62
        * safe_pow(ne0_20, 0.38)
        * temp_plasma_electron_on_axis_kev
        * (16.0 + temp_plasma_electron_on_axis_kev) ** 2.61
        * dum
        * g_function
        * k_function
    )

    # Albajar gives a total power; PROCESS reports a density.
    return p_sync_mw / vol_plasma


def combine_radiation_powers(
    pden_impurity_rad_total_mw,
    pden_impurity_core_rad_total_mw,
    pden_plasma_sync_mw,
):
    """Core, outer and total radiated power densities (MW/m^3). Synchrotron radiation is booked to the
    core.
    """
    pden_plasma_outer_rad_mw = (
        pden_impurity_rad_total_mw - pden_impurity_core_rad_total_mw
    )
    pden_plasma_core_rad_mw = pden_impurity_core_rad_total_mw + pden_plasma_sync_mw
    pden_plasma_rad_mw = pden_impurity_rad_total_mw + pden_plasma_sync_mw
    return pden_plasma_core_rad_mw, pden_plasma_outer_rad_mw, pden_plasma_rad_mw


def calculate_radiation_powers(
    profile_x,
    nd_electron_profile,
    temp_electron_profile_kev,
    f_nd_impurity_electron_array,
    temp_impurity_kev_array,
    pden_impurity_lz_nd_temp_array,
    radius_plasma_core_norm,
    f_p_plasma_core_rad_reduction,
    nd_plasma_electron_on_axis,
    rminor,
    b_plasma_toroidal_on_axis,
    aspect,
    alphan,
    alphat,
    tbeta,
    temp_plasma_electron_on_axis_kev,
    f_sync_reflect,
    rmajor,
    kappa,
    vol_plasma,
):
    """Radiation power densities (MW/m^3), returned as (synchrotron, core, outer, total)."""
    pden_impurity_rad_total_mw, pden_impurity_core_rad_total_mw = (
        calculate_impurity_radiation_totals(
            profile_x,
            nd_electron_profile,
            temp_electron_profile_kev,
            f_nd_impurity_electron_array,
            temp_impurity_kev_array,
            pden_impurity_lz_nd_temp_array,
            radius_plasma_core_norm,
            f_p_plasma_core_rad_reduction,
        )
    )

    pden_plasma_sync_mw = psync_albajar_fidone(
        nd_plasma_electron_on_axis,
        rminor,
        b_plasma_toroidal_on_axis,
        aspect,
        alphan,
        alphat,
        tbeta,
        temp_plasma_electron_on_axis_kev,
        f_sync_reflect,
        rmajor,
        kappa,
        vol_plasma,
    )

    pden_plasma_core_rad_mw, pden_plasma_outer_rad_mw, pden_plasma_rad_mw = (
        combine_radiation_powers(
            pden_impurity_rad_total_mw,
            pden_impurity_core_rad_total_mw,
            pden_plasma_sync_mw,
        )
    )

    return (
        pden_plasma_sync_mw,
        pden_plasma_core_rad_mw,
        pden_plasma_outer_rad_mw,
        pden_plasma_rad_mw,
    )


def impurity_radiation_totals_from_indexed_impurities(
    imp_indices,
    radius_plasma_profile_norm,
    nd_plasma_electron_profile,
    temp_plasma_electron_profile_kev,
    f_nd_impurity_electron_array_0,
    f_nd_impurity_electron_array_1,
    f_nd_impurity_electron_heavy,
    temp_impurity_keV_array,
    pden_impurity_lz_nd_temp_array,
    radius_plasma_core_norm,
    f_p_plasma_core_rad_reduction,
):
    """`calculate_impurity_radiation_totals` of the selected species, from H, He and the stack of the others."""
    f_nd_impurity_electron_array = all_impurity_fractions(f_nd_impurity_electron_array_0, f_nd_impurity_electron_array_1, f_nd_impurity_electron_heavy)
    # Index with a jnp array: jax refuses list-shaped fancy indexing.
    selected = jnp.array(imp_indices)
    return calculate_impurity_radiation_totals(
        radius_plasma_profile_norm,
        nd_plasma_electron_profile,
        temp_plasma_electron_profile_kev,
        f_nd_impurity_electron_array[selected],
        temp_impurity_keV_array[selected],
        pden_impurity_lz_nd_temp_array[selected],
        radius_plasma_core_norm,
        f_p_plasma_core_rad_reduction,
    )
