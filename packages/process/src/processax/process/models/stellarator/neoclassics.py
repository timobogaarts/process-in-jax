"""Stellarator neoclassical transport: species profiles, collision frequency, drift velocity, and particle and energy fluxes."""

import jax.numpy as jnp
import numpy as np

from processax.process.models.safe_math import safe_sqrt
from processax.process.models import constants

KEV = 1e3 * constants.ELECTRON_CHARGE

# 30-point Gauss-Laguerre quadrature nodes and weights.


ROOTS = np.array([
    4.740718054080526184e-2,
    2.499239167531593919e-1,
    6.148334543927683749e-1,
    1.143195825666101451,
    1.836454554622572344,
    2.696521874557216147,
    3.725814507779509288,
    4.927293765849881879,
    6.304515590965073635,
    7.861693293370260349,
    9.603775985479263255,
    1.153654659795613924e1,
    1.366674469306423489e1,
    1.600222118898106771e1,
    1.855213484014315029e1,
    2.132720432178312819e1,
    2.434003576453269346e1,
    2.760555479678096091e1,
    3.114158670111123683e1,
    3.496965200824907072e1,
    3.911608494906788991e1,
    4.361365290848483056e1,
    4.850398616380419980e1,
    5.384138540650750571e1,
    5.969912185923549686e1,
    6.618061779443848991e1,
    7.344123859555988076e1,
    8.173681050672767867e1,
    9.155646652253683726e1,
    1.041575244310588886e2,
])


WEIGHTS = np.array([
    1.160440860204388913e-1,
    2.208511247506771413e-1,
    2.413998275878537214e-1,
    1.946367684464170855e-1,
    1.237284159668764899e-1,
    6.367878036898660943e-2,
    2.686047527337972682e-2,
    9.338070881603925677e-3,
    2.680696891336819664e-3,
    6.351291219408556439e-4,
    1.239074599068830081e-4,
    1.982878843895233056e-5,
    2.589350929131392509e-6,
    2.740942840536013206e-7,
    2.332831165025738197e-8,
    1.580745574778327984e-9,
    8.427479123056716393e-11,
    3.485161234907855443e-12,
    1.099018059753451500e-13,
    2.588312664959080167e-15,
    4.437838059840028968e-17,
    5.365918308212045344e-19,
    4.393946892291604451e-21,
    2.311409794388543236e-23,
    7.274588498292248063e-26,
    1.239149701448267877e-28,
    9.832375083105887477e-32,
    2.842323553402700938e-35,
    1.878608031749515392e-39,
    8.745980440465011553e-45,
])


NO_ROOTS = len(ROOTS)

# Species order throughout: (electron, deuterium, tritium, alpha).


_SPECIES_MASS = np.array([
    constants.ELECTRON_MASS,
    constants.PROTON_MASS * 2.0,
    constants.PROTON_MASS * 3.0,
    constants.PROTON_MASS * 4.0,
])


_SPECIES_CHARGE = np.array([-1.0, 1.0, 1.0, 2.0]) * constants.ELECTRON_CHARGE


def calculate_profile_values(
    rho,
    temp_plasma_electron_on_axis_kev,
    temp_plasma_ion_on_axis_kev,
    alphat,
    nd_plasma_electron_on_axis,
    f_plasma_fuel_deuterium,
    nd_plasma_ions_on_axis,
    nd_plasma_alphas_thermal_vol_avg,
    alphan,
    rminor,
):
    """Species density (/m^3) and temperature (J) profiles, and their radial derivatives, at normalised radius `rho`.

    Species order: (electron, deuterium, tritium, alpha).
    """
    one_minus_rho2 = 1.0 - rho**2

    temp_species = jnp.array([
        temp_plasma_electron_on_axis_kev,
        temp_plasma_ion_on_axis_kev,
        temp_plasma_ion_on_axis_kev,
        temp_plasma_ion_on_axis_kev,
    ])
    temperatures = temp_species * one_minus_rho2**alphat * KEV

    densities = jnp.array([
        nd_plasma_electron_on_axis * one_minus_rho2**alphan,
        f_plasma_fuel_deuterium * nd_plasma_ions_on_axis * one_minus_rho2**alphan,
        (1.0 - f_plasma_fuel_deuterium)
        * nd_plasma_ions_on_axis
        * one_minus_rho2**alphan,
        nd_plasma_alphas_thermal_vol_avg * (1.0 + alphan) * one_minus_rho2**alphan,
    ])

    dr_common = -2.0 / rminor * rho * one_minus_rho2 ** (alphat - 1.0) * alphat
    dr_temperatures = temp_species * dr_common * KEV

    dr_common_n = -2.0 / rminor * rho * one_minus_rho2 ** (alphan - 1.0) * alphan
    dr_densities = jnp.array([
        nd_plasma_electron_on_axis * dr_common_n,
        f_plasma_fuel_deuterium * nd_plasma_ions_on_axis * dr_common_n,
        (1.0 - f_plasma_fuel_deuterium) * nd_plasma_ions_on_axis * dr_common_n,
        nd_plasma_alphas_thermal_vol_avg * (1.0 + alphan) * dr_common_n,
    ])

    return densities, temperatures, dr_densities, dr_temperatures


def calculate_effective_thermal_diffusivity(
    vol_plasma,
    f_st_rmajor,
    radius_plasma_core_norm,
    rminor,
    rminor_ref,
    a_plasma_surface,
    f_p_alpha_plasma_deposited,
    pden_alpha_total_mw,
    pden_plasma_core_rad_mw,
    nd_plasma_electron_on_axis,
    temp_plasma_electron_on_axis_kev,
    alphat,
    alphan,
):
    """Effective electron thermal diffusivity (m^2/s) from core alpha heating to the boundary."""
    radius_scaling = radius_plasma_core_norm * rminor / rminor_ref

    volscaling = vol_plasma * f_st_rmajor * radius_scaling**2
    surfacescaling = a_plasma_surface * f_st_rmajor * radius_scaling

    nominator = (
        f_p_alpha_plasma_deposited * pden_alpha_total_mw - pden_plasma_core_rad_mw
    ) * volscaling

    denominator = (
        (
            3.0
            * nd_plasma_electron_on_axis
            * constants.ELECTRON_CHARGE
            * temp_plasma_electron_on_axis_kev
            * 1e3
            * alphat
            * radius_plasma_core_norm
            * (1.0 - radius_plasma_core_norm**2) ** (alphan + alphat - 1.0)
        )
        * surfacescaling
        * 1e-6
    )

    return nominator / denominator


def calculate_kt(temperatures):
    """Energy grid (J) from the Gauss-Laguerre roots, per species."""
    k = jnp.repeat((ROOTS / KEV)[:, None], 4, axis=1)
    return (k * temperatures).T


def _pitch_angle_factor(xk):
    """Chandrasekhar-style erf-based collision factor, shared by `nu`/`nu_star_fromT`."""
    expxk = jnp.exp(-xk)
    t = 1.0 / (1.0 + 0.3275911 * safe_sqrt(xk))
    erfn = (
        1.0
        - t
        * (
            0.254829592
            + t
            * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
        )
        * expxk
    )
    return (1.0 - 0.5 / xk) * erfn + expxk / safe_sqrt(jnp.pi * xk)


def calculate_collision_frequency(densities, temperatures):
    """Collision frequency on the Gauss-Laguerre energy grid, per species pair."""
    lnlambda = (
        32.2
        - 1.15 * jnp.log10(densities[0])
        + 2.3 * jnp.log10(temperatures[0] / constants.ELECTRON_CHARGE)
    )

    out = jnp.zeros((4, NO_ROOTS))
    for j in range(4):
        for k in range(4):
            xk = (
                (_SPECIES_MASS[k] / _SPECIES_MASS[j])
                * (temperatures[j] / temperatures[k])
                * ROOTS
            )
            phixmgx = _pitch_angle_factor(xk)
            v = safe_sqrt(2.0 * ROOTS * temperatures[j] / _SPECIES_MASS[j])
            out = out.at[j, :].add(
                densities[k]
                * (_SPECIES_CHARGE[j] * _SPECIES_CHARGE[k]) ** 2
                * lnlambda
                * phixmgx
                / (4.0 * jnp.pi * constants.EPSILON0**2 * _SPECIES_MASS[j] ** 2 * v**3)
            )
    return out


def calculate_normalized_collision_frequency(temperatures, nu, iota, rmajor):
    """Collision frequency normalised by the relativistic transit frequency.

    `iota` is read but never written in this module; it is kept as an input.
    """
    k = jnp.repeat(ROOTS[:, None], 4, axis=1)
    kk = (k * temperatures).T

    v = constants.SPEED_LIGHT * safe_sqrt(
        1.0 - (kk / (_SPECIES_MASS[:, None] * constants.SPEED_LIGHT**2) + 1.0) ** (-1)
    )
    return rmajor * nu / (iota * v)


def calculate_normalized_collision_frequency_from_temperature(
    iota,
    temp_plasma_electron_vol_avg_kev,
    temp_plasma_ion_vol_avg_kev,
    nd_plasma_electrons_vol_avg,
    nd_plasma_fuel_ions_vol_avg,
    f_plasma_fuel_deuterium,
    nd_plasma_alphas_thermal_vol_avg,
    rmajor,
):
    """Collision frequency normalised by the transit frequency, from volume-averaged temperatures and densities."""
    temp = (
        jnp.array([
            temp_plasma_electron_vol_avg_kev,
            temp_plasma_ion_vol_avg_kev,
            temp_plasma_ion_vol_avg_kev,
            temp_plasma_ion_vol_avg_kev,
        ])
        * KEV
    )
    density = jnp.array([
        nd_plasma_electrons_vol_avg,
        nd_plasma_fuel_ions_vol_avg * f_plasma_fuel_deuterium,
        nd_plasma_fuel_ions_vol_avg * (1.0 - f_plasma_fuel_deuterium),
        nd_plasma_alphas_thermal_vol_avg,
    ])

    lnlambda = (
        32.2
        - 1.15 * jnp.log10(density[0])
        + 2.3 * jnp.log10(temp[0] / constants.ELECTRON_CHARGE)
    )

    out = jnp.zeros((4,))
    for j in range(4):
        v = safe_sqrt(2.0 * temp[j] / _SPECIES_MASS[j])
        for k in range(4):
            xk = (_SPECIES_MASS[k] / _SPECIES_MASS[j]) * (temp[j] / temp[k])
            # Guard against underflow in exp(-xk).
            expxk = jnp.where(xk < 200.0, jnp.exp(-xk), 0.0)
            t = 1.0 / (1.0 + 0.3275911 * safe_sqrt(xk))
            erfn = (
                1.0
                - t
                * (
                    0.254829592
                    + t
                    * (
                        -0.284496736
                        + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))
                    )
                )
                * expxk
            )
            phixmgx = (1.0 - 0.5 / xk) * erfn + expxk / safe_sqrt(jnp.pi * xk)
            out = out.at[j].add(
                density[k]
                * (_SPECIES_CHARGE[j] * _SPECIES_CHARGE[k]) ** 2
                * lnlambda
                * phixmgx
                / (4.0 * jnp.pi * constants.EPSILON0**2 * _SPECIES_MASS[j] ** 2 * v**4)
                * rmajor
                / iota
            )
    return out


def calculate_drift_velocity(temperatures, rmajor, b_plasma_toroidal_on_axis):
    """Radial drift velocity (m/s) on the Gauss-Laguerre grid, per species."""
    # Species 3 (alpha) alone has an extra factor of 2 in the denominator (charge 2).
    charge_factor = jnp.array([1.0, 1.0, 1.0, 2.0])
    return jnp.outer(temperatures, ROOTS) / (
        constants.ELECTRON_CHARGE
        * rmajor
        * b_plasma_toroidal_on_axis
        * charge_factor[:, None]
    )


def calculate_plateau_transport_coefficient(kt, vd, rmajor, iota):
    """Plateau-regime radial transport coefficient (`D11_star`)."""
    v = constants.SPEED_LIGHT * safe_sqrt(
        1.0 - (kt / (_SPECIES_MASS[:, None] * constants.SPEED_LIGHT**2) + 1.0) ** (-1)
    )
    return jnp.pi / 4.0 * vd**2 * rmajor / iota / v


def calculate_monoenergetic_transport_coefficient(eps_eff, vd, nu):
    """Monoenergetic radial transport coefficient from the effective helical ripple."""
    return 4.0 / (9.0 * jnp.pi) * (2.0 * eps_eff) ** 1.5 * vd**2 / nu


def calculate_integrated_radial_transport_coefficient(d11_mono, index):
    """Gauss-Laguerre-integrated radial transport coefficient for moment `index` (1, 2 or 3)."""
    return jnp.sum(
        2.0 / safe_sqrt(jnp.pi) * d11_mono * ROOTS ** (index - 0.5) * WEIGHTS, axis=1
    )


def calculate_gamma_flux(
    densities, temperatures, dr_densities, dr_temperatures, d111, d112, er
):
    """Neoclassical particle flux, per species.

    `er` is read but nothing in this module writes it; it is kept as an input.
    """
    z = jnp.array([-1.0, 1.0, 1.0, 2.0])
    return (
        -densities
        * d111
        * (
            (dr_densities / densities - z * er / temperatures)
            + (d112 / d111 - 1.5) * dr_temperatures / temperatures
        )
    )


def calculate_q_flux(
    densities, temperatures, dr_densities, dr_temperatures, d112, d113, er
):
    """Neoclassical energy flux, per species. `er` is an input, as for the particle flux."""
    z = jnp.array([-1.0, 1.0, 1.0, 2.0])
    return (
        -densities
        * temperatures
        * d112
        * (
            (dr_densities / densities - z * er / temperatures)
            + (d113 / d112 - 1.5) * dr_temperatures / temperatures
        )
    )
