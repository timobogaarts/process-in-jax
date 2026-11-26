"""Plasma composition: ion and impurity densities, effective charge and charge profiles."""

import functools

import jax
import jax.numpy as jnp

from processax.process.models.physics.impurity_radiation import (
    calculate_average_charge_at_temp,
)
from processax.process.models import constants

CARBON_INDEX = 3

OXYGEN_INDEX = 5

IRON_INDEX = 9

ARGON_INDEX = 8
"""`element2index` results for the four species `plasma_composition` reports
separately (`f_nd_plasma_carbon_electron` etc.) -- same justification as `H_INDEX`.
"""

IMPURITY_SLICE = slice(2, 14)
"""`impurity_arr_z > 2` (PROCESS's "impurities, not fuel ions" mask), resolved to a
static slice.

`impurity_arr_z`'s 14 entries are atomic numbers (`1, 2, 4, 6, 7, 8, 10, 14, 18, 26, 28,
36, 54, 74` -- `initialise_imprad`'s hardcoded per-species `z=` arguments), fixed at
`initialise_imprad`, never written anywhere else in PROCESS. `z > 2` is therefore always
exactly "every species except H_ (index 0, z=1) and He (index 1, z=2)" -- i.e. indices
2 through 13 -- for every `DataStructure` `plasma_composition` could run against, so the
mask collapses to a static slice rather than a traced boolean array. This is the same
move `radiation_power.ImpurityRadiationTotals.imp_indices` makes for its own
species-selection mask, though for a different underlying reason: that one is
data-dependent (`f_nd > 1e-30`) and hoisted to a static field per run configuration; this
one is provably constant across *every* configuration, so it needs no field at all.
"""

H_INDEX = 0
"""`element2index("H_", ...)` -- always 0, see module docstring."""

HE_INDEX = 1
"""`element2index("He", ...)` -- always 1, see module docstring."""


def stack_heavy_impurity_fractions(
    f_nd_impurity_electron_array_2,
    f_nd_impurity_electron_array_3,
    f_nd_impurity_electron_array_4,
    f_nd_impurity_electron_array_5,
    f_nd_impurity_electron_array_6,
    f_nd_impurity_electron_array_7,
    f_nd_impurity_electron_array_8,
    f_nd_impurity_electron_array_9,
    f_nd_impurity_electron_array_10,
    f_nd_impurity_electron_array_11,
    f_nd_impurity_electron_array_12,
    f_nd_impurity_electron_array_13,
):
    """The 14-entry impurity array of the species a machine states, with zero at H and He: the one place the elements are stacked. A
    node reads one parameter per place, and any of these may be a design variable, so they are read one by one here."""
    placeholder = jnp.zeros_like(f_nd_impurity_electron_array_2)
    return jnp.stack([
        placeholder,  # H, computed by the composition
        placeholder,  # He, computed by the composition
        f_nd_impurity_electron_array_2,
        f_nd_impurity_electron_array_3,
        f_nd_impurity_electron_array_4,
        f_nd_impurity_electron_array_5,
        f_nd_impurity_electron_array_6,
        f_nd_impurity_electron_array_7,
        f_nd_impurity_electron_array_8,
        f_nd_impurity_electron_array_9,
        f_nd_impurity_electron_array_10,
        f_nd_impurity_electron_array_11,
        f_nd_impurity_electron_array_12,
        f_nd_impurity_electron_array_13,
    ])


def all_impurity_fractions(f_nd_impurity_electron_array_0, f_nd_impurity_electron_array_1, f_nd_impurity_electron_heavy):
    """The 14-entry impurity array: `stack_heavy_impurity_fractions` with the composition's H and He."""
    return f_nd_impurity_electron_heavy.at[H_INDEX].set(f_nd_impurity_electron_array_0).at[HE_INDEX].set(f_nd_impurity_electron_array_1)


def nd_beam_ions_ignited(nd_plasma_electrons_vol_avg):
    """No beam ions: an ignited plasma has no injected beams."""
    return jnp.zeros_like(nd_plasma_electrons_vol_avg)


def nd_beam_ions_from_fraction(nd_plasma_electrons_vol_avg, f_nd_beam_electron):
    """The beam-ion density of a non-ignited plasma (PROCESS default): a stated fraction of the electron density."""
    return nd_plasma_electrons_vol_avg * f_nd_beam_electron


def plasma_composition(
    nd_beam_ions,
    nd_plasma_electrons_vol_avg,
    f_nd_alpha_thermal_electron,
    fusden_alpha_total,
    f_nd_protium_electrons,
    proton_rate_density,
    f_nd_impurity_electron_array,
    temp_plasma_electron_vol_avg_kev,
    temp_impurity_keV_array,
    impurity_arr_zav,
    f_plasma_fuel_deuterium,
    f_plasma_fuel_tritium,
    f_plasma_fuel_helium3,
    f_temp_plasma_electron_density_vol_avg,
    f_beam_tritium,
    m_impurity_amu_array,
):
    """Ion and impurity densities, effective charge and masses, for a given beam-ion density."""
    nd_plasma_alphas_thermal_vol_avg = (
        nd_plasma_electrons_vol_avg * f_nd_alpha_thermal_electron
    )

    protons_not_yet_calculated = fusden_alpha_total < 1.0e-6
    protons_early = jnp.maximum(
        f_nd_protium_electrons * nd_plasma_electrons_vol_avg,
        nd_plasma_alphas_thermal_vol_avg * (f_plasma_fuel_helium3 + 1.0e-3),
    )
    safe_fusden_alpha_total = jnp.where(
        protons_not_yet_calculated, 1.0, fusden_alpha_total
    )
    protons_later = jnp.maximum(
        f_nd_protium_electrons * nd_plasma_electrons_vol_avg,
        nd_plasma_alphas_thermal_vol_avg * proton_rate_density / safe_fusden_alpha_total,
    )
    nd_plasma_protons_vol_avg = jnp.where(
        protons_not_yet_calculated, protons_early, protons_later
    )

    # <Z>(T_e) for every species at one electron temperature: one vmap over the species axis.
    zav_all = jax.vmap(calculate_average_charge_at_temp, in_axes=(None, 0, 0))(
        temp_plasma_electron_vol_avg_kev, temp_impurity_keV_array, impurity_arr_zav
    )

    znimp = (
        jnp.sum(zav_all[IMPURITY_SLICE] * f_nd_impurity_electron_array[IMPURITY_SLICE])
        * nd_plasma_electrons_vol_avg
    )

    znfuel = (
        nd_plasma_electrons_vol_avg
        - 2.0 * nd_plasma_alphas_thermal_vol_avg
        - nd_plasma_protons_vol_avg
        - nd_beam_ions
        - znimp
    )
    # Negative znfuel: PROCESS raises here; this port does not.

    nd_plasma_fuel_ions_vol_avg = znfuel / (1.0 + f_plasma_fuel_helium3)

    f_nd_impurity_electron_array = jnp.asarray(f_nd_impurity_electron_array)
    f_nd_impurity_electron_array = f_nd_impurity_electron_array.at[H_INDEX].set(
        (
            nd_plasma_protons_vol_avg
            + (f_plasma_fuel_deuterium + f_plasma_fuel_tritium)
            * nd_plasma_fuel_ions_vol_avg
            + nd_beam_ions
        )
        / nd_plasma_electrons_vol_avg
    )
    f_nd_impurity_electron_array = f_nd_impurity_electron_array.at[HE_INDEX].set(
        f_plasma_fuel_helium3 * nd_plasma_fuel_ions_vol_avg / nd_plasma_electrons_vol_avg
        + f_nd_alpha_thermal_electron
    )

    nd_plasma_impurities_vol_avg = (
        jnp.sum(f_nd_impurity_electron_array[IMPURITY_SLICE])
        * nd_plasma_electrons_vol_avg
    )

    nd_plasma_ions_total_vol_avg = (
        nd_plasma_fuel_ions_vol_avg
        + nd_plasma_alphas_thermal_vol_avg
        + nd_plasma_protons_vol_avg
        + nd_beam_ions
        + nd_plasma_impurities_vol_avg
    )

    f_nd_plasma_carbon_electron = f_nd_impurity_electron_array[CARBON_INDEX]
    f_nd_plasma_oxygen_electron = f_nd_impurity_electron_array[OXYGEN_INDEX]
    f_nd_plasma_iron_argon_electron = (
        f_nd_impurity_electron_array[IRON_INDEX]
        + f_nd_impurity_electron_array[ARGON_INDEX]
    )

    # Unlike the other species sums, all 14 species contribute here, as in PROCESS.
    n_charge_plasma_effective_vol_avg = jnp.sum(
        f_nd_impurity_electron_array * zav_all**2
    )

    # pc is always the profile-derived value.
    pc = f_temp_plasma_electron_density_vol_avg

    f_alpha_electron = 0.88155 * jnp.exp(
        -temp_plasma_electron_vol_avg_kev * pc / 67.4036
    )
    f_alpha_ion = 1.0 - f_alpha_electron

    m_fuel_amu = (
        constants.M_DEUTERON_AMU * f_plasma_fuel_deuterium
        + constants.M_TRITON_AMU * f_plasma_fuel_tritium
        + constants.M_HELION_AMU * f_plasma_fuel_helium3
    )

    m_beam_amu = (
        constants.M_DEUTERON_AMU * (1.0 - f_beam_tritium)
        + constants.M_TRITON_AMU * f_beam_tritium
    )

    m_ions_total_amu = (
        m_fuel_amu * nd_plasma_fuel_ions_vol_avg
        + constants.M_ALPHA_AMU * nd_plasma_alphas_thermal_vol_avg
        + nd_plasma_protons_vol_avg * constants.M_PROTON_AMU
        + m_beam_amu * nd_beam_ions
        + nd_plasma_electrons_vol_avg
        * jnp.sum(
            f_nd_impurity_electron_array[IMPURITY_SLICE]
            * m_impurity_amu_array[IMPURITY_SLICE]
        )
    ) / nd_plasma_ions_total_vol_avg

    n_charge_plasma_effective_mass_weighted_vol_avg = (
        f_plasma_fuel_deuterium * nd_plasma_fuel_ions_vol_avg / constants.M_DEUTERON_AMU
        + f_plasma_fuel_tritium * nd_plasma_fuel_ions_vol_avg / constants.M_TRITON_AMU
        + 4.0
        * f_plasma_fuel_helium3
        * nd_plasma_fuel_ions_vol_avg
        / constants.M_HELION_AMU
        + 4.0 * nd_plasma_alphas_thermal_vol_avg / constants.M_ALPHA_AMU
        + nd_plasma_protons_vol_avg / constants.M_PROTON_AMU
        + (1.0 - f_beam_tritium) * nd_beam_ions / constants.M_DEUTERON_AMU
        + f_beam_tritium * nd_beam_ions / constants.M_TRITON_AMU
    ) / nd_plasma_electrons_vol_avg + jnp.sum(
        f_nd_impurity_electron_array[IMPURITY_SLICE]
        * zav_all[IMPURITY_SLICE] ** 2
        / m_impurity_amu_array[IMPURITY_SLICE]
    )

    return (
        nd_plasma_alphas_thermal_vol_avg,
        nd_plasma_protons_vol_avg,
        nd_plasma_fuel_ions_vol_avg,
        f_nd_impurity_electron_array,
        nd_plasma_impurities_vol_avg,
        nd_plasma_ions_total_vol_avg,
        f_nd_plasma_carbon_electron,
        f_nd_plasma_oxygen_electron,
        f_nd_plasma_iron_argon_electron,
        n_charge_plasma_effective_vol_avg,
        f_alpha_electron,
        f_alpha_ion,
        m_fuel_amu,
        m_beam_amu,
        m_ions_total_amu,
        n_charge_plasma_effective_mass_weighted_vol_avg,
    )


def calculate_effective_charge_ionisation_profiles(
    temp_electron_profile_kev,
    f_nd_impurity_electron_array,
    temp_impurity_keV_array,
    impurity_arr_zav,
):
    """Effective-charge profile (n_points,) and per-species charge profile (14, n_points) across the
    plasma radius.
    """
    n_charge_impurity_profile = jax.vmap(
        calculate_average_charge_at_temp, in_axes=(None, 0, 0)
    )(temp_electron_profile_kev, temp_impurity_keV_array, impurity_arr_zav)

    n_charge_plasma_effective_profile = jnp.sum(
        f_nd_impurity_electron_array[:, None] * n_charge_impurity_profile**2, axis=0
    )

    return n_charge_plasma_effective_profile, n_charge_impurity_profile


def effective_charge_ionisation_profiles_from_indexed_impurities(
    temp_plasma_electron_profile_kev,
    f_nd_impurity_electron_array_0,
    f_nd_impurity_electron_array_1,
    f_nd_impurity_electron_heavy,
    temp_impurity_keV_array,
    impurity_arr_zav,
):
    """`calculate_effective_charge_ionisation_profiles` of H, He and the stack of the others."""
    return calculate_effective_charge_ionisation_profiles(
        temp_plasma_electron_profile_kev,
        all_impurity_fractions(f_nd_impurity_electron_array_0, f_nd_impurity_electron_array_1, f_nd_impurity_electron_heavy),
        temp_impurity_keV_array,
        impurity_arr_zav,
    )


@functools.wraps(plasma_composition)
def plasma_composition_elements(*args):
    """`plasma_composition`, with the impurity array it returns replaced by the H and He elements it computed: what its node writes."""
    results = plasma_composition(*args)
    return (*results[:3], results[3][H_INDEX], results[3][HE_INDEX], *results[4:])
