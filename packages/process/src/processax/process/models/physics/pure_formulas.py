"""Pure physics formulas: equilibration power, stored energy, heating power and the fast-alpha beta
fraction.
"""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_sqrt
from processax.process.models import constants

WARD_KINK_SMOOTHING = 1.0e-3
"""Width of the regularisation applied to `_fast_alpha_fraction_ward`'s threshold.

**Its two costs are exactly conjugate.** At the threshold the value shift against
PROCESS's expression is `0.26 r^2 sqrt(eps/2)` and the derivative cap is
`0.065 r^2 / sqrt(eps/2)`, so their product is `0.0169 r^4` **whatever `eps` is** -- an
order of magnitude off the derivative costs an order of magnitude of value error, and no
retuning improves both.

**This cannot simply be reduced.** `eps` in roughly `1e-5 .. 3e-4` lands in a measured
failure basin: the regularisation leaves a sub-threshold tail whose gradient is linear in
`eps` (`~0.065 r^2 eps / |a|^{3/2}`, where PROCESS's is exactly zero), and in the band it
is strong enough to attract the optimiser below the threshold but too weak to guide it
there -- `stellarator_helias` wanders to `temp_sum_20 - 0.65 ~ -0.3` and 4 of 8 sampled
`eps` in the band stop. `5e-4 .. 5e-3` all converge in 19-24 iterations.

**`5e-4` was measured and deliberately not taken**: it clears the
`WORST_DX` tolerance where this does not (`9.60e-09` and `9.29e-09` against `1e-8`) and is equally
deterministic (23 iterations, 13 digits), but by a 4 % margin on a tripwire and sitting at
the basin's edge. A recorded deviation was preferred to an unrecorded fragility.
"""


def rether(
    alphan,
    alphat,
    nd_plasma_electrons_vol_avg,
    dlamie,
    te,
    temp_plasma_ion_vol_avg_kev,
    n_charge_plasma_effective_mass_weighted_vol_avg,
):
    """Ion/electron equilibration power density (MW/m^3)."""
    profie = (1.0 + alphan) ** 2 / (
        (2.0 * alphan - 0.5 * alphat + 1.0) * safe_sqrt(1.0 + alphat)
    )
    conie = (
        2.42165e-41
        * dlamie
        * nd_plasma_electrons_vol_avg**2
        * n_charge_plasma_effective_mass_weighted_vol_avg
        * profie
    )
    return conie * (temp_plasma_ion_vol_avg_kev - te) / (te**1.5)


def phyaux(
    aspect,
    nd_plasma_fuel_ions_vol_avg,
    fusden_total,
    fusden_alpha_total,
    plasma_current,
    sbar,
    nd_plasma_alphas_thermal_vol_avg,
    t_energy_confinement,
    vol_plasma,
    burnup_in,
    tauratio,
):
    """Auxiliary physics quantities: burnup, fusion rates, alpha confinement.
    Each jnp.where substitutes a safe denominator in the unselected branch, so its gradient stays finite.
    Returns (burnup, figmer, fusrat, molflow_plasma_fuelling_required, rndfuel, t_alpha_confinement,
    f_t_alpha_energy_confinement).
    """
    figmer = 1.0e-6 * plasma_current * aspect**sbar
    fusrat = fusden_total * vol_plasma

    no_alphas = fusden_alpha_total == 0.0
    safe_fusden_alpha_total = jnp.where(no_alphas, 1.0, fusden_alpha_total)
    t_alpha_confinement = jnp.where(
        no_alphas, 0.0, nd_plasma_alphas_thermal_vol_avg / safe_fusden_alpha_total
    )

    burnup_is_computed = burnup_in <= 1.0e-9
    safe_tauratio = jnp.where(burnup_is_computed, tauratio, 1.0)
    burnup_computed = (
        nd_plasma_alphas_thermal_vol_avg
        / (nd_plasma_alphas_thermal_vol_avg + 0.5 * nd_plasma_fuel_ions_vol_avg)
        / safe_tauratio
    )
    burnup = jnp.where(burnup_is_computed, burnup_computed, burnup_in)

    rndfuel = fusrat
    molflow_plasma_fuelling_required = rndfuel / burnup
    f_t_alpha_energy_confinement = t_alpha_confinement / t_energy_confinement

    return (
        burnup,
        figmer,
        fusrat,
        molflow_plasma_fuelling_required,
        rndfuel,
        t_alpha_confinement,
        f_t_alpha_energy_confinement,
    )


def calculate_total_plasma_heating_power(
    f_p_alpha_plasma_deposited,
    p_alpha_total_mw,
    p_non_alpha_charged_mw,
    p_plasma_ohmic_mw,
    p_hcd_injected_total_mw,
):
    """Total plasma heating power (MW)."""
    return (
        f_p_alpha_plasma_deposited * p_alpha_total_mw
        + p_non_alpha_charged_mw
        + p_plasma_ohmic_mw
        + p_hcd_injected_total_mw
    )


def calaculate_stored_thermal_energy(
    vol_plasma,
    nd_plasma_vol_avg,
    temp_plasma_density_weighted_vol_avg_kev,
):
    """Stored thermal energy density (J/m^3) and total stored energy (J) for one species."""
    eden_plasma_thermal_vol_avg = (
        1.5
        * constants.KILOELECTRON_VOLT
        * nd_plasma_vol_avg
        * temp_plasma_density_weighted_vol_avg_kev
    )
    e_plasma_thermal = eden_plasma_thermal_vol_avg * vol_plasma
    return eden_plasma_thermal_vol_avg, e_plasma_thermal


def _fast_alpha_fraction_arguments(
    nd_plasma_electrons_vol_avg,
    nd_plasma_fuel_ions_vol_avg,
    temp_plasma_electron_density_weighted_kev,
    temp_plasma_ion_density_weighted_kev,
):
    """The fuel-to-electron density ratio squared, and the summed temperatures over 20 keV: what both fraction fits read."""
    density_ratio_sq = (nd_plasma_fuel_ions_vol_avg / nd_plasma_electrons_vol_avg) ** 2
    temp_sum_20 = (
        temp_plasma_electron_density_weighted_kev + temp_plasma_ion_density_weighted_kev
    ) / 20.0
    return density_ratio_sq, temp_sum_20


def fast_alpha_fraction_iter_physics_rules(
    nd_plasma_electrons_vol_avg,
    nd_plasma_fuel_ions_vol_avg,
    temp_plasma_electron_density_weighted_kev,
    temp_plasma_ion_density_weighted_kev,
):
    """Fast-alpha to thermal pressure fraction, ITER Physics Design Guidelines form."""
    density_ratio_sq, temp_sum_20 = _fast_alpha_fraction_arguments(
        nd_plasma_electrons_vol_avg,
        nd_plasma_fuel_ions_vol_avg,
        temp_plasma_electron_density_weighted_kev,
        temp_plasma_ion_density_weighted_kev,
    )
    return jnp.minimum(0.3, 0.29 * density_ratio_sq * (temp_sum_20 - 0.37))


def fast_alpha_fraction_ward(
    nd_plasma_electrons_vol_avg,
    nd_plasma_fuel_ions_vol_avg,
    temp_plasma_electron_density_weighted_kev,
    temp_plasma_ion_density_weighted_kev,
):
    """Fast-alpha to thermal pressure fraction, Ward form (PROCESS default).
    The sqrt(temp_sum_20 - 0.65) threshold is smoothed: a deliberate departure from PROCESS. Below the
    threshold PROCESS returns exactly zero; this returns at most 4.6e-05. The smoothing makes the
    optimiser converge reproducibly on stellarator_helias, where objf moves 6e-4 relative.
    """
    density_ratio_sq, temp_sum_20 = _fast_alpha_fraction_arguments(
        nd_plasma_electrons_vol_avg,
        nd_plasma_fuel_ions_vol_avg,
        temp_plasma_electron_density_weighted_kev,
        temp_plasma_ion_density_weighted_kev,
    )
    above = temp_sum_20 - 0.65
    soft = 0.5 * (
        above + jnp.sqrt(above * above + WARD_KINK_SMOOTHING * WARD_KINK_SMOOTHING)
    )
    return jnp.minimum(0.30, 0.26 * density_ratio_sq * jnp.sqrt(soft))


def fast_alpha_beta(
    f_beta_fast_alpha_thermal,
    b_plasma_poloidal_average,
    b_plasma_toroidal_on_axis,
    nd_plasma_electrons_vol_avg,
    nd_plasma_ions_total_vol_avg,
    temp_plasma_electron_density_weighted_kev,
    temp_plasma_ion_density_weighted_kev,
    pden_alpha_total_mw,
    pden_plasma_alpha_mw,
    f_plasma_fuel_deuterium,
):
    """Fast-alpha beta: the thermal beta times the fast-alpha pressure fraction (floored at zero), scaled to all the alpha power."""
    is_dt_like = f_plasma_fuel_deuterium < 1.0

    beta_thermal = (
        2.0
        * constants.RMU0
        * constants.KILOELECTRON_VOLT
        * (
            nd_plasma_electrons_vol_avg * temp_plasma_electron_density_weighted_kev
            + nd_plasma_ions_total_vol_avg * temp_plasma_ion_density_weighted_kev
        )
        / (b_plasma_toroidal_on_axis**2 + b_plasma_poloidal_average**2)
    )

    fact = jnp.maximum(f_beta_fast_alpha_thermal, 0.0)

    safe_pden_plasma_alpha_mw = jnp.where(is_dt_like, pden_plasma_alpha_mw, 1.0)
    fact2 = pden_alpha_total_mw / safe_pden_plasma_alpha_mw

    return jnp.where(is_dt_like, beta_thermal * fact * fact2, 0.0)
