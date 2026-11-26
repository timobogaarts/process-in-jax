"""Bootstrap current: the Sauter et al. scaling, its coefficients, and the plasma current fractions."""

import jax.numpy as jnp
import numpy as np
from jax import lax

from processax.process.models.safe_math import safe_sqrt


def _profile_at(profile, radial_elements):
    """profile[radial_elements], written as a slice when the indices are a contiguous run."""
    indices = (
        np.asarray(radial_elements)
        if isinstance(radial_elements, np.ndarray)
        else radial_elements
    )
    if isinstance(indices, np.ndarray) and indices.ndim == 1 and indices.size > 0:
        start = int(indices[0])
        if start >= 0 and np.array_equal(
            indices, np.arange(start, start + indices.size)
        ):
            return lax.slice_in_dim(profile, start, start + indices.size)
    return profile[radial_elements]


def _gradient(profile_y, coordinate):
    """numpy.gradient(profile_y, coordinate) on a non-uniform grid, written out to match numpy."""
    spacing = jnp.diff(coordinate)
    backward, forward = spacing[:-1], spacing[1:]
    interior = (
        -(forward / (backward * (backward + forward))) * profile_y[:-2]
        + ((forward - backward) / (backward * forward)) * profile_y[1:-1]
        + (backward / (forward * (backward + forward))) * profile_y[2:]
    )
    first = (profile_y[1] - profile_y[0]) / spacing[0]
    last = (profile_y[-1] - profile_y[-2]) / spacing[-1]
    return jnp.concatenate([first[jnp.newaxis], interior, last[jnp.newaxis]])


def _coulomb_logarithm_sauter(radial_elements, tempe, ne):
    """Coulomb logarithm on the profile grid. ne is in units of 1e19 m^-3."""
    return (
        15.9
        - 0.5 * jnp.log(_profile_at(ne, radial_elements - 1))
        + jnp.log(_profile_at(tempe, radial_elements - 1))
    )


def _electron_collisions_sauter(radial_elements, tempe, ne):
    """Electron-electron collision frequency (Hz)."""
    return (
        670.0
        * _coulomb_logarithm_sauter(radial_elements, tempe, ne)
        * _profile_at(ne, radial_elements - 1)
        / (
            _profile_at(tempe, radial_elements - 1)
            * jnp.sqrt(_profile_at(tempe, radial_elements - 1))
        )
    )


def _electron_collisionality_sauter(
    radial_elements, rmajor, zeff, inverse_q, sqeps, tempe, ne
):
    """Electron collisionality nu_e*."""
    return (
        _electron_collisions_sauter(radial_elements, tempe, ne)
        * 1.4
        * _profile_at(zeff, radial_elements - 1)
        * rmajor
        / jnp.abs(
            _profile_at(inverse_q, radial_elements - 1)
            * (_profile_at(sqeps, radial_elements - 1) ** 3)
            * jnp.sqrt(_profile_at(tempe, radial_elements - 1))
            * 1.875e7
        )
    )


def _ion_collisions_sauter(radial_elements, zeff, ni, tempi, amain):
    """Ion collision frequency (Hz) at a fixed Coulomb logarithm of 15.
    At the live call site zeff carries the main-ion charge, not the effective charge.
    """
    return (
        _profile_at(zeff, radial_elements - 1) ** 4
        * _profile_at(ni, radial_elements - 1)
        * 322.0
        / (
            _profile_at(tempi, radial_elements - 1)
            * jnp.sqrt(
                _profile_at(tempi, radial_elements - 1)
                * _profile_at(amain, radial_elements - 1)
            )
        )
    )


def _ion_collisionality_sauter(
    radial_elements, rmajor, inverse_q, sqeps, tempi, amain, zeff, ni
):
    """Ion collisionality nu_i*."""
    return (
        3.2e-6
        * _ion_collisions_sauter(radial_elements, zeff, ni, tempi, amain)
        * rmajor
        / (
            jnp.abs(_profile_at(inverse_q, radial_elements - 1) + 1.0e-4)
            * _profile_at(sqeps, radial_elements - 1) ** 3
            * jnp.sqrt(
                _profile_at(tempi, radial_elements - 1)
                / _profile_at(amain, radial_elements - 1)
            )
        )
    )


def _trapped_particle_fraction_sauter(radial_elements, sqeps):
    """Trapped particle fraction, ASTRA fit (Fable), the fit == 0 form of Sauter et al. (1999). The
    other fits are unreachable in PROCESS.
    """
    sqeps_reduced = _profile_at(sqeps, radial_elements - 1)
    eps = sqeps_reduced**2
    zz = 1.0 - eps
    return 1.0 - zz * jnp.sqrt(zz) / (1.0 + 1.46 * sqeps_reduced)


def _beta_poloidal_sauter(
    radial_elements,
    nr,
    rmajor,
    b_plasma_toroidal_on_axis,
    ne,
    tempe,
    inverse_q,
    rho,
):
    """Local poloidal beta from the electron profiles alone."""
    return (
        jnp.where(
            radial_elements != nr,
            1.6e-4
            * jnp.pi
            * (_profile_at(ne, radial_elements) + _profile_at(ne, radial_elements - 1))
            * (
                _profile_at(tempe, radial_elements)
                + _profile_at(tempe, radial_elements - 1)
            ),
            6.4e-4
            * jnp.pi
            * _profile_at(ne, radial_elements - 1)
            * _profile_at(tempe, radial_elements - 1),
        )
        * (
            rmajor
            / (
                b_plasma_toroidal_on_axis
                * _profile_at(rho, radial_elements - 1)
                * jnp.abs(_profile_at(inverse_q, radial_elements - 1) + 1.0e-4)
            )
        )
        ** 2
    )


def _beta_poloidal_total_sauter(
    radial_elements,
    nr,
    rmajor,
    b_plasma_toroidal_on_axis,
    ne,
    ni,
    tempe,
    tempi,
    inverse_q,
    rho,
):
    """Local poloidal beta including the ion pressure."""
    return (
        jnp.where(
            radial_elements != nr,
            1.6e-4
            * jnp.pi
            * (
                (
                    (
                        _profile_at(ne, radial_elements)
                        + _profile_at(ne, radial_elements - 1)
                    )
                    * (
                        _profile_at(tempe, radial_elements)
                        + _profile_at(tempe, radial_elements - 1)
                    )
                )
                + (
                    (
                        _profile_at(ni, radial_elements)
                        + _profile_at(ni, radial_elements - 1)
                    )
                    * (
                        _profile_at(tempi, radial_elements)
                        + _profile_at(tempi, radial_elements - 1)
                    )
                )
            ),
            6.4e-4
            * jnp.pi
            * (
                _profile_at(ne, radial_elements - 1)
                * _profile_at(tempe, radial_elements - 1)
                + _profile_at(ni, radial_elements - 1)
                * _profile_at(tempi, radial_elements - 1)
            ),
        )
        * (
            rmajor
            / (
                b_plasma_toroidal_on_axis
                * _profile_at(rho, radial_elements - 1)
                * jnp.abs(_profile_at(inverse_q, radial_elements - 1) + 1.0e-4)
            )
        )
        ** 2
    )


def _calculate_l31_coefficient(
    radial_elements,
    number_of_elements,
    rmajor,
    b_plasma_toroidal_on_axis,
    ne,
    ni,
    tempe,
    tempi,
    inverse_q,
    rho,
    zeff,
    sqeps,
):
    """Coefficient of grad(ln n_e), L31, times the total poloidal beta (Sauter et al. 1999, Eqs. 14a-b;
    Fable 2015 correction).
    """
    charge_profile = _profile_at(zeff, radial_elements - 1)
    f_trapped = _trapped_particle_fraction_sauter(radial_elements, sqeps)
    electron_collisionality = _electron_collisionality_sauter(
        radial_elements, rmajor, zeff, inverse_q, sqeps, tempe, ne
    )

    f31_teff = f_trapped / (
        (1.0 + (1.0 - 0.1 * f_trapped) * jnp.sqrt(electron_collisionality))
        + (0.5 * (1.0 - f_trapped) * electron_collisionality) / charge_profile
    )

    l31_coefficient = (
        ((1.0 + 1.4 / (charge_profile + 1.0)) * f31_teff)
        - (1.9 / (charge_profile + 1.0) * f31_teff**2)
        + ((0.3 * f31_teff**3 + 0.2 * f31_teff**4) / (charge_profile + 1.0))
    )

    return l31_coefficient * _beta_poloidal_total_sauter(
        radial_elements,
        number_of_elements,
        rmajor,
        b_plasma_toroidal_on_axis,
        ne,
        ni,
        tempe,
        tempi,
        inverse_q,
        rho,
    )


def _calculate_l31_32_coefficient(
    radial_elements,
    number_of_elements,
    rmajor,
    b_plasma_toroidal_on_axis,
    ne,
    ni,
    tempe,
    tempi,
    inverse_q,
    rho,
    zeff,
    sqeps,
):
    """Coefficient of grad(ln T_e), L31 + L32 (Sauter et al. 1999, Eqs. 15b-e; Fable 2015 correction)."""
    charge_profile = _profile_at(zeff, radial_elements - 1)
    f_trapped = _trapped_particle_fraction_sauter(radial_elements, sqeps)
    electron_collisionality = _electron_collisionality_sauter(
        radial_elements, rmajor, zeff, inverse_q, sqeps, tempe, ne
    )

    f32ee_teff = f_trapped / (
        1.0
        + 0.26 * (1.0 - f_trapped) * jnp.sqrt(electron_collisionality)
        + (
            0.18
            * (1.0 - 0.37 * f_trapped)
            * electron_collisionality
            / jnp.sqrt(charge_profile)
        )
    )

    f32ei_teff = f_trapped / (
        (1.0 + (1.0 + 0.6 * f_trapped) * jnp.sqrt(electron_collisionality))
        + (
            0.85
            * (1.0 - 0.37 * f_trapped)
            * electron_collisionality
            * (1.0 + charge_profile)
        )
    )

    big_f32ee_teff = (
        (
            (0.05 + 0.62 * charge_profile)
            / charge_profile
            / (1.0 + 0.44 * charge_profile)
            * (f32ee_teff - f32ee_teff**4)
        )
        + (
            (f32ee_teff**2 - f32ee_teff**4 - 1.2 * (f32ee_teff**3 - f32ee_teff**4))
            / (1.0 + 0.22 * charge_profile)
        )
        + (1.2 / (1.0 + 0.5 * charge_profile) * f32ee_teff**4)
    )

    big_f32ei_teff = (
        (
            -(0.56 + 1.93 * charge_profile)
            / charge_profile
            / (1.0 + 0.44 * charge_profile)
            * (f32ei_teff - f32ei_teff**4)
        )
        + (
            4.95
            / (1.0 + 2.48 * charge_profile)
            * (f32ei_teff**2 - f32ei_teff**4 - 0.55 * (f32ei_teff**3 - f32ei_teff**4))
        )
        - (1.2 / (1.0 + 0.5 * charge_profile) * f32ei_teff**4)
    )

    return _beta_poloidal_sauter(
        radial_elements,
        number_of_elements,
        rmajor,
        b_plasma_toroidal_on_axis,
        ne,
        tempe,
        inverse_q,
        rho,
    ) * (big_f32ee_teff + big_f32ei_teff) + _calculate_l31_coefficient(
        radial_elements,
        number_of_elements,
        rmajor,
        b_plasma_toroidal_on_axis,
        ne,
        ni,
        tempe,
        tempi,
        inverse_q,
        rho,
        zeff,
        sqeps,
    ) * _beta_poloidal_sauter(
        radial_elements,
        number_of_elements,
        rmajor,
        b_plasma_toroidal_on_axis,
        ne,
        tempe,
        inverse_q,
        rho,
    ) / _beta_poloidal_total_sauter(
        radial_elements,
        number_of_elements,
        rmajor,
        b_plasma_toroidal_on_axis,
        ne,
        ni,
        tempe,
        tempi,
        inverse_q,
        rho,
    )


def _calculate_l34_alpha_31_coefficient(
    radial_elements,
    number_of_elements,
    rmajor,
    b_plasma_toroidal_on_axis,
    inverse_q,
    sqeps,
    tempi,
    tempe,
    amain,
    zmain,
    ni,
    ne,
    rho,
    zeff,
):
    """Coefficient of grad(ln T_i), L34 * alpha + L31 (Sauter et al. 1999, Eqs. 16-17; Fable 2015
    correction).
    """
    charge_profile = _profile_at(zeff, radial_elements - 1)
    f_trapped = _trapped_particle_fraction_sauter(radial_elements, sqeps)
    electron_collisionality = _electron_collisionality_sauter(
        radial_elements, rmajor, zeff, inverse_q, sqeps, tempe, ne
    )

    f34_teff = f_trapped / (
        (1.0 + (1.0 - 0.1 * f_trapped) * jnp.sqrt(electron_collisionality))
        + 0.5 * (1.0 - 0.5 * f_trapped) * electron_collisionality / charge_profile
    )

    l34_coefficient = (
        ((1.0 + (1.4 / (charge_profile + 1.0))) * f34_teff)
        - ((1.9 / (charge_profile + 1.0)) * f34_teff**2)
        + ((0.3 / (charge_profile + 1.0)) * f34_teff**3)
        + ((0.2 / (charge_profile + 1.0)) * f34_teff**4)
    )

    alpha_0 = (-1.17 * (1.0 - f_trapped)) / (
        1.0 - (0.22 * f_trapped) - 0.19 * f_trapped**2
    )

    ion_collisionality = _ion_collisionality_sauter(
        radial_elements, rmajor, inverse_q, sqeps, tempi, amain, zmain, ni
    )

    # safe_sqrt: ion_collisionality is exactly 0 when the ion density is, where sqrt's derivative is infinite.
    sqrt_ion_collisionality = safe_sqrt(ion_collisionality)

    alpha = (
        (alpha_0 + (0.25 * (1.0 - f_trapped**2)) * sqrt_ion_collisionality)
        / (1.0 + (0.5 * sqrt_ion_collisionality))
        + (0.315 * ion_collisionality**2 * f_trapped**6)
    ) / (1.0 + (0.15 * ion_collisionality**2 * f_trapped**6))

    return (
        _beta_poloidal_total_sauter(
            radial_elements,
            number_of_elements,
            rmajor,
            b_plasma_toroidal_on_axis,
            ne,
            ni,
            tempe,
            tempi,
            inverse_q,
            rho,
        )
        - _beta_poloidal_sauter(
            radial_elements,
            number_of_elements,
            rmajor,
            b_plasma_toroidal_on_axis,
            ne,
            tempe,
            inverse_q,
            rho,
        )
    ) * (l34_coefficient * alpha) + _calculate_l31_coefficient(
        radial_elements,
        number_of_elements,
        rmajor,
        b_plasma_toroidal_on_axis,
        ne,
        ni,
        tempe,
        tempi,
        inverse_q,
        rho,
        zeff,
        sqeps,
    ) * (
        1.0
        - _beta_poloidal_sauter(
            radial_elements,
            number_of_elements,
            rmajor,
            b_plasma_toroidal_on_axis,
            ne,
            tempe,
            inverse_q,
            rho,
        )
        / _beta_poloidal_total_sauter(
            radial_elements,
            number_of_elements,
            rmajor,
            b_plasma_toroidal_on_axis,
            ne,
            ni,
            tempe,
            tempi,
            inverse_q,
            rho,
        )
    )


def bootstrap_fraction_sauter(
    n_plasma_profile_elements,
    radius_plasma_profile_norm,
    nd_plasma_electron_profile,
    temp_plasma_electron_profile_kev,
    a_plasma_poloidal,
    rminor,
    rmajor,
    nd_plasma_ions_total_vol_avg,
    nd_plasma_electrons_vol_avg,
    temp_plasma_ion_vol_avg_kev,
    temp_plasma_electron_vol_avg_kev,
    n_charge_plasma_effective_vol_avg,
    q0,
    q95,
    m_ions_total_amu,
    f_plasma_fuel_helium3,
    b_plasma_toroidal_on_axis,
    plasma_current,
):
    """Bootstrap current fraction (before cboot) and bootstrap current density profile (A/m^2) from the
    Sauter et al. scaling. The radial integral is PROCESS's first-order rectangle sum, not Simpson's
    rule. Sauter, Angioni, Lin-Liu, Phys. Plasmas 6 (1999) 2834; erratum Phys. Plasmas 9 (2002)
    5140.
    """
    roa = radius_plasma_profile_norm

    rho = jnp.sqrt(a_plasma_poloidal / jnp.pi) * roa

    # safe_sqrt: roa[0] is 0, where sqrt's derivative is infinite; reverse mode would turn it into nan.
    sqeps = safe_sqrt(roa * (rminor / rmajor))

    ne = nd_plasma_electron_profile * 1e-19
    ni = (nd_plasma_ions_total_vol_avg / nd_plasma_electrons_vol_avg) * ne

    tempe = temp_plasma_electron_profile_kev
    tempi = (temp_plasma_ion_vol_avg_kev / temp_plasma_electron_vol_avg_kev) * tempe

    zeff = jnp.full_like(tempi, n_charge_plasma_effective_vol_avg)

    inverse_q = 1 / (q0 + (q95 - q0) * roa**2)

    amain = jnp.full_like(inverse_q, m_ions_total_amu)
    zmain = jnp.full_like(inverse_q, 1.0 + f_plasma_fuel_helium3)

    radial_elements = np.arange(2, n_plasma_profile_elements)

    drho = _profile_at(rho, radial_elements) - _profile_at(rho, radial_elements - 1)

    da = 2 * jnp.pi * _profile_at(rho, radial_elements - 1) * drho

    dlogte_drho = _profile_at(_gradient(jnp.log(tempe), rho), radial_elements - 1)
    dlogti_drho = _profile_at(_gradient(jnp.log(tempi), rho), radial_elements - 1)
    dlogne_drho = _profile_at(_gradient(jnp.log(ne), rho), radial_elements - 1)

    jboot = (
        0.5
        * (
            _calculate_l31_coefficient(
                radial_elements,
                n_plasma_profile_elements,
                rmajor,
                b_plasma_toroidal_on_axis,
                ne,
                ni,
                tempe,
                tempi,
                inverse_q,
                rho,
                zeff,
                sqeps,
            )
            * dlogne_drho
            + _calculate_l31_32_coefficient(
                radial_elements,
                n_plasma_profile_elements,
                rmajor,
                b_plasma_toroidal_on_axis,
                ne,
                ni,
                tempe,
                tempi,
                inverse_q,
                rho,
                zeff,
                sqeps,
            )
            * dlogte_drho
            + _calculate_l34_alpha_31_coefficient(
                radial_elements,
                n_plasma_profile_elements,
                rmajor,
                b_plasma_toroidal_on_axis,
                inverse_q,
                sqeps,
                tempi,
                tempe,
                amain,
                zmain,
                ni,
                ne,
                rho,
                zeff,
            )
            * dlogti_drho
        )
        * 1.0e6
        * (
            -b_plasma_toroidal_on_axis
            / (0.2 * jnp.pi * rmajor)
            * _profile_at(rho, radial_elements - 1)
            * _profile_at(inverse_q, radial_elements - 1)
        )
    )

    return jnp.sum(da * jboot, axis=0) / plasma_current, jboot


def sauter_bootstrap_current_fraction(
    n_plasma_profile_elements,
    radius_plasma_profile_norm,
    nd_plasma_electron_profile,
    temp_plasma_electron_profile_kev,
    a_plasma_poloidal,
    rminor,
    rmajor,
    nd_plasma_ions_total_vol_avg,
    nd_plasma_electrons_vol_avg,
    temp_plasma_ion_vol_avg_kev,
    temp_plasma_electron_vol_avg_kev,
    n_charge_plasma_effective_vol_avg,
    q0,
    q95,
    m_ions_total_amu,
    f_plasma_fuel_helium3,
    b_plasma_toroidal_on_axis,
    plasma_current,
    cboot,
    f_c_plasma_bootstrap_max,
):
    """Sauter bootstrap fraction scaled by cboot and capped at f_c_plasma_bootstrap_max."""
    fraction, j_plasma_bootstrap_sauter_profile = bootstrap_fraction_sauter(
        n_plasma_profile_elements=n_plasma_profile_elements,
        radius_plasma_profile_norm=radius_plasma_profile_norm,
        nd_plasma_electron_profile=nd_plasma_electron_profile,
        temp_plasma_electron_profile_kev=temp_plasma_electron_profile_kev,
        a_plasma_poloidal=a_plasma_poloidal,
        rminor=rminor,
        rmajor=rmajor,
        nd_plasma_ions_total_vol_avg=nd_plasma_ions_total_vol_avg,
        nd_plasma_electrons_vol_avg=nd_plasma_electrons_vol_avg,
        temp_plasma_ion_vol_avg_kev=temp_plasma_ion_vol_avg_kev,
        temp_plasma_electron_vol_avg_kev=temp_plasma_electron_vol_avg_kev,
        n_charge_plasma_effective_vol_avg=n_charge_plasma_effective_vol_avg,
        q0=q0,
        q95=q95,
        m_ions_total_amu=m_ions_total_amu,
        f_plasma_fuel_helium3=f_plasma_fuel_helium3,
        b_plasma_toroidal_on_axis=b_plasma_toroidal_on_axis,
        plasma_current=plasma_current,
    )
    f_c_plasma_bootstrap_sauter = cboot * fraction
    return (
        f_c_plasma_bootstrap_sauter,
        j_plasma_bootstrap_sauter_profile,
        enforce_bootstrap_current_fraction_max(
            f_c_plasma_bootstrap_sauter, f_c_plasma_bootstrap_max
        ),
    )


def enforce_bootstrap_current_fraction_max(
    f_c_plasma_bootstrap, f_c_plasma_bootstrap_max
):
    """Bootstrap fraction capped at f_c_plasma_bootstrap_max. Not applied to user input."""
    return jnp.minimum(f_c_plasma_bootstrap, f_c_plasma_bootstrap_max)


def diamagnetic_fraction_scene(beta, q95, q0):
    """Diamagnetic current fraction, SCENE fit. Non-finite at q0 == 0."""
    return beta * (0.1 * q95 / q0 + 0.44) * 0.414


def ps_fraction_scene(beta):
    """Pfirsch-Schluter current fraction, SCENE fit. Negative: it opposes the plasma current."""
    return -9e-2 * beta


def calculate_plasma_current_fractions(
    f_c_plasma_bootstrap,
    f_c_plasma_diamagnetic,
    f_c_plasma_pfirsch_schluter,
    f_c_plasma_non_inductive,
):
    """Internal, auxiliary and inductive current fractions, as (f_c_plasma_internal,
    f_c_plasma_auxiliary, f_c_plasma_inductive). The 1e-10 floor on the inductive fraction guards a
    divide-by-zero in v_plasma_loop_burn.
    """
    f_c_plasma_internal = (
        f_c_plasma_bootstrap + f_c_plasma_diamagnetic + f_c_plasma_pfirsch_schluter
    )
    f_c_plasma_internal = jnp.minimum(f_c_plasma_internal, f_c_plasma_non_inductive)
    f_c_plasma_inductive = jnp.maximum(1.0e-10, 1.0e0 - f_c_plasma_non_inductive)
    f_c_plasma_auxiliary = f_c_plasma_non_inductive - f_c_plasma_internal
    return f_c_plasma_internal, f_c_plasma_auxiliary, f_c_plasma_inductive
