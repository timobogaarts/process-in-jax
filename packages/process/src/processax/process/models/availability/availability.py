"""Pure functions for plant availability: three availability models and their shared helpers.

Each model is a separate function, and the lifetime and cplife self-references are split out.
"""

import math

import jax.numpy as jnp

DAY_SECONDS  = 60 * 60 * 24
DAYS_IN_YEAR = 365.25
YEAR_SECONDS = DAY_SECONDS * DAYS_IN_YEAR

_REF_FUSION_POWER_MW = 2.0e3
_REF_DPA_FPY         = 10.0

# Helpers shared by two or three of the branches.


def calculate_dpa_per_fpy(p_fusion_total_mw):
    """DPA per full-power year, scaled from the EU-DEMO reference point.

    Parameters
    ----------
    p_fusion_total_mw :
        Total fusion power (MW).

    Returns
    -------
    :
        dpa_fpy.
    """
    f_scale = p_fusion_total_mw / _REF_FUSION_POWER_MW
    return f_scale * _REF_DPA_FPY


def calculate_divertor_lifetime(adivflnc, pflux_div_heat_load_mw, life_plant):
    """Divertor lifetime (full-power years) from the allowable heat fluence.

    Parameters
    ----------
    adivflnc :
        Allowable divertor heat fluence (MW-yr/m^2).
    pflux_div_heat_load_mw :
        Divertor heat load (MW/m^2).
    life_plant :
        Total plant lifetime (years).
    """
    return jnp.maximum(0.0, jnp.minimum(adivflnc / pflux_div_heat_load_mw, life_plant))


def calculate_cp_lifetime_superconducting(
    neut_flux_cp, flu_tf_neutron_fast_max, life_plant
):
    """Centrepost lifetime (full-power years) for a superconducting TF coil.

    Parameters
    ----------
    neut_flux_cp :
        Centrepost TF fast neutron flux (m^-2 s^-1).
    flu_tf_neutron_fast_max :
        Maximum allowed fast neutron fluence on the TF coil (n/m^2).
    life_plant :
        Total plant lifetime (years).
    """
    no_flux = neut_flux_cp <= 0.0
    safe_flux = jnp.where(no_flux, 1.0, neut_flux_cp)
    limited = jnp.minimum(
        flu_tf_neutron_fast_max / (safe_flux * YEAR_SECONDS), life_plant
    )
    return jnp.where(no_flux, life_plant, limited)


def calculate_cp_lifetime_resistive(cpstflnc, pflux_fw_neutron_mw, life_plant):
    """Centrepost lifetime (full-power years) for a resistive (aluminium or copper) TF coil.

    Parameters
    ----------
    cpstflnc :
        Allowable ST centrepost neutron fluence (MW-yr/m^2).
    pflux_fw_neutron_mw :
        Average neutron wall load (MW/m^2).
    life_plant :
        Total plant lifetime (years).
    """
    return jnp.minimum(cpstflnc / pflux_fw_neutron_mw, life_plant)


def calculate_u_unplanned_magnets(
    temp_tf_superconductor_margin_min,
    temp_cs_superconductor_margin_min,
    t_plant_operational_total_yrs,
    conf_mag,
    temp_margin,
):
    """Unplanned unavailability of the magnets (-).

    Parameters
    ----------
    temp_tf_superconductor_margin_min, temp_cs_superconductor_margin_min :
        Minimum TF and CS superconductor temperature margins (K).
    t_plant_operational_total_yrs :
        Total DT operational time (years).
    conf_mag :
        Temperature-margin risk-onset factor.
    temp_margin :
        Actual TF coil temperature margin (K).
    """
    tmargmin = jnp.minimum(
        temp_tf_superconductor_margin_min, temp_cs_superconductor_margin_min
    )
    mag_main_time = 0.5
    mag_min_u_unplanned = mag_main_time / (t_plant_operational_total_yrs + mag_main_time)

    start_of_risk = tmargmin / conf_mag
    below_risk = temp_margin >= start_of_risk

    # Guarded: the division is 0/0 exactly at the boundary tested below.
    safe_denom = jnp.where(below_risk, 1.0, start_of_risk - tmargmin)
    t_life = jnp.maximum(
        0.0,
        (t_plant_operational_total_yrs / safe_denom) * (temp_margin - tmargmin),
    )
    at_risk = mag_main_time / (t_life + mag_main_time)

    return jnp.where(below_risk, mag_min_u_unplanned, at_risk)


def calculate_u_unplanned_divertor(
    life_div_fpy, t_plant_pulse_total, div_prob_fail, div_umain_time, div_nu, div_nref
):
    """Unplanned unavailability of the divertor (-).

    Parameters
    ----------
    life_div_fpy :
        Divertor lifetime (full-power years).
    t_plant_pulse_total :
        Total pulse length (s).
    div_prob_fail :
        Divertor failure probability per operational day.
    div_umain_time :
        Divertor repair time (years).
    div_nu :
        Cycle at which failure is certain.
    div_nref :
        Reference cycle life.
    """
    n = life_div_fpy * YEAR_SECONDS / t_plant_pulse_total
    pf = (div_prob_fail / DAY_SECONDS) * t_plant_pulse_total
    a0 = 1.0 - pf * div_umain_time * YEAR_SECONDS / t_plant_pulse_total

    below = n <= div_nref
    above = n >= div_nu
    edge = below | above
    safe_n = jnp.where(edge, 1.0, n)
    between = (a0 / (div_nu - div_nref)) * (
        div_nu - 0.5 * div_nref**2.0 / safe_n - 0.5 * safe_n
    )

    div_avail = jnp.where(below, a0, jnp.where(above, 0.0, between))
    return 1.0 - div_avail


def calculate_u_unplanned_fwbs(
    life_blkt_fpy,
    t_plant_pulse_total,
    fwbs_prob_fail,
    fwbs_umain_time,
    fwbs_nu,
    fwbs_nref,
):
    """Unplanned unavailability of the first wall and blanket (-).

    Parameters
    ----------
    life_blkt_fpy :
        Blanket lifetime (full-power years).
    t_plant_pulse_total :
        Total pulse length (s).
    fwbs_prob_fail, fwbs_umain_time, fwbs_nu, fwbs_nref :
        First wall and blanket failure probability, repair time, and cycle-life reference points.
    """
    n = life_blkt_fpy * YEAR_SECONDS / t_plant_pulse_total
    pf = (fwbs_prob_fail / DAY_SECONDS) * t_plant_pulse_total
    a0 = 1.0 - pf * fwbs_umain_time * YEAR_SECONDS / t_plant_pulse_total

    below = n <= fwbs_nref
    above = n >= fwbs_nu
    edge = below | above
    safe_n = jnp.where(edge, 1.0, n)
    between = (a0 / (fwbs_nu - fwbs_nref)) * (
        fwbs_nu - 0.5 * fwbs_nref**2.0 / safe_n - 0.5 * safe_n
    )

    fwbs_avail = jnp.where(below, a0, jnp.where(above, 0.0, between))
    return 1.0 - fwbs_avail


def calculate_u_unplanned_bop(t_plant_operational_total_yrs):
    """Unplanned unavailability of the balance of plant (-).

    Parameters
    ----------
    t_plant_operational_total_yrs :
        Total DT operational time (years).
    """
    bop_fail_rate = 9.39e-5
    bop_num_failures = jnp.ceil(
        bop_fail_rate * DAYS_IN_YEAR * 24.0 * t_plant_operational_total_yrs
    )
    bop_mttr = 96.0 / (24.0 * DAYS_IN_YEAR)
    return (bop_mttr * bop_num_failures) / t_plant_operational_total_yrs


def calculate_u_unplanned_hcd():
    """Unplanned unavailability of the heating and current-drive system (-). A fixed value of 0.02."""
    return 0.02


def calculate_u_unplanned_vacuum(
    t_plant_operational_total_yrs,
    life_plant,
    num_rh_systems,
    n_vac_pumps_high,
    redun_vac,
):
    """Unplanned unavailability of the vacuum system (-).

    Parameters
    ----------
    t_plant_operational_total_yrs :
        Total DT operational time (years).
    life_plant :
        Total plant lifetime (years).
    num_rh_systems :
        Number of remote-handling systems.
    n_vac_pumps_high :
        Number of high-vacuum pumps; static.
    redun_vac :
        Number of redundant pumps; static.
    """
    n_shutdown = jnp.round(
        (life_plant - t_plant_operational_total_yrs)
        / ((21.0 * num_rh_systems ** (-0.9) + 2.0) / 12.0)
    )
    t_op_bt = t_plant_operational_total_yrs / (n_shutdown + 1.0)

    cryo_main_time = 1.0 / 6.0
    total_pumps = n_vac_pumps_high + redun_vac

    cryo_failure_rate = 2.0e-6 * DAYS_IN_YEAR * 24.0 * t_op_bt
    cryo_nfailure_rate = 1.0 - cryo_failure_rate

    sum_prob = 0.0
    for n in range(redun_vac + 1, total_pumps + 1):
        sum_prob = sum_prob + (
            math.comb(total_pumps, n)
            * (cryo_nfailure_rate ** (total_pumps - n))
            * (cryo_failure_rate**n)
            * (n - redun_vac)
        )

    t_down = (n_shutdown + 1.0) * cryo_main_time * sum_prob
    return jnp.maximum(0.005, t_down / (t_plant_operational_total_yrs + t_down))


def calculate_ward_taylor_availability(
    life_div_fpy,
    life_blkt_fpy,
    t_div_replace_yrs,
    t_blkt_replace_yrs,
    tcomrepl,
    uubop,
    uucd,
    uudiv,
    uufuel,
    uufw,
    uumag,
    uuves,
):
    """Total plant availability (-), Ward-Taylor model.

    Parameters
    ----------
    life_div_fpy, life_blkt_fpy :
        Divertor and blanket lifetimes (full-power years).
    t_div_replace_yrs, t_blkt_replace_yrs :
        Divertor and blanket replacement times (years).
    tcomrepl :
        Combined blanket and divertor replacement time (years).
    uubop, uucd, uudiv, uufuel, uufw, uumag, uuves :
        Per-subsystem unplanned unavailabilities.
    """
    shorter_is_div = life_div_fpy < life_blkt_fpy
    ld = jnp.where(shorter_is_div, life_div_fpy, life_blkt_fpy)
    lb = jnp.where(shorter_is_div, life_blkt_fpy, life_div_fpy)
    td = jnp.where(shorter_is_div, t_div_replace_yrs, t_blkt_replace_yrs)

    n = jnp.ceil(lb / ld) - 1.0
    uplanned = (n * td + tcomrepl) / ((n + 1.0) * ld + (n * td + tcomrepl))

    uutot = uubop
    uutot = uutot + (1.0 - uutot) * uucd
    uutot = uutot + (1.0 - uutot) * uudiv
    uutot = uutot + (1.0 - uutot) * uufuel
    uutot = uutot + (1.0 - uutot) * uufw
    uutot = uutot + (1.0 - uutot) * uumag
    uutot = uutot + (1.0 - uutot) * uuves

    return 1.0 - (uplanned + uutot - uplanned * uutot)


def blanket_lifetime_fpy_neutron_fluence(
    life_fw_fpy, abktflnc, pflux_fw_neutron_mw, life_plant
):
    """Blanket lifetime when the blanket is limited by its neutron fluence (the neutron-fluence blanket model)."""
    unset = unset_life(life_fw_fpy)
    # Only the 'unset' branch guards pflux_fw_neutron_mw == 0.0 (as PROCESS does).
    no_flux = pflux_fw_neutron_mw == 0.0
    safe_flux = jnp.where(no_flux, 1.0, pflux_fw_neutron_mw)
    life_if_unset = jnp.where(
        no_flux, life_plant, jnp.minimum(abktflnc / safe_flux, life_plant)
    )
    life_if_set = jnp.minimum(
        jnp.minimum(life_fw_fpy, abktflnc / pflux_fw_neutron_mw), life_plant
    )
    return jnp.where(unset, life_if_unset, life_if_set)


def blanket_lifetime_fpy_displacements_per_atom(
    life_fw_fpy, life_dpa, dpa_fpy, life_plant
):
    """Blanket lifetime when the blanket is limited by its displacement damage (the displacement-damage blanket model)."""
    unset = unset_life(life_fw_fpy)
    demo_life = jnp.minimum(life_dpa / dpa_fpy, life_plant)
    return jnp.where(unset, demo_life, jnp.minimum(life_fw_fpy, demo_life))


def unset_life(life_fw_fpy):
    """Whether the first-wall lifetime is unset (below 0.0001 years)."""
    return life_fw_fpy < 0.0001


def _avail_from_blanket_lifetime(
    life_blkt_fpy,
    pflux_div_heat_load_mw,
    adivflnc,
    life_plant,
    t_plant_pulse_total,
    t_plant_pulse_burn,
    f_t_plant_available,
):
    """Divertor lifetime, blanket cycles, cpfact and the availability-adjusted lifetimes, from the blanket lifetime."""
    pflux_div_heat_load_mw_clamped = jnp.maximum(pflux_div_heat_load_mw, 1.0e-10)
    life_div_fpy = calculate_divertor_lifetime(
        adivflnc, pflux_div_heat_load_mw_clamped, life_plant
    )

    pulse_fpy = t_plant_pulse_total / YEAR_SECONDS
    bktcycles = (life_blkt_fpy / pulse_fpy) + 1.0

    cpfact = f_t_plant_available * (t_plant_pulse_burn / t_plant_pulse_total)

    life_blkt_fpy_mod = jnp.where(
        life_blkt_fpy < life_plant,
        jnp.minimum(life_blkt_fpy / f_t_plant_available, life_plant),
        life_blkt_fpy,
    )
    life_div_fpy_mod = jnp.where(
        life_div_fpy < life_plant,
        jnp.minimum(life_div_fpy / f_t_plant_available, life_plant),
        life_div_fpy,
    )
    life_hcd_fpy = life_blkt_fpy_mod
    return life_blkt_fpy_mod, life_div_fpy_mod, bktcycles, cpfact, life_hcd_fpy


def calculate_avail_neutron_fluence(
    life_fw_fpy,
    abktflnc,
    pflux_fw_neutron_mw,
    life_plant,
    pflux_div_heat_load_mw,
    adivflnc,
    t_plant_pulse_total,
    t_plant_pulse_burn,
    f_t_plant_available,
):
    """`avail()` model with a neutron-fluence-limited blanket."""
    return _avail_from_blanket_lifetime(
        blanket_lifetime_fpy_neutron_fluence(
            life_fw_fpy, abktflnc, pflux_fw_neutron_mw, life_plant
        ),
        pflux_div_heat_load_mw,
        adivflnc,
        life_plant,
        t_plant_pulse_total,
        t_plant_pulse_burn,
        f_t_plant_available,
    )


def calculate_avail_displacements_per_atom(
    life_fw_fpy,
    p_fusion_total_mw,
    life_dpa,
    life_plant,
    pflux_div_heat_load_mw,
    adivflnc,
    t_plant_pulse_total,
    t_plant_pulse_burn,
    f_t_plant_available,
):
    """`avail()` model with a displacement-damage-limited blanket."""
    return _avail_from_blanket_lifetime(
        blanket_lifetime_fpy_displacements_per_atom(
            life_fw_fpy, life_dpa, calculate_dpa_per_fpy(p_fusion_total_mw), life_plant
        ),
        pflux_div_heat_load_mw,
        adivflnc,
        life_plant,
        t_plant_pulse_total,
        t_plant_pulse_burn,
        f_t_plant_available,
    )


# avail_2 (MORRIS) and avail_st (ST): the blanket lifetime and the fresh centrepost lifetime come from their own nodes.


def blanket_lifetime_fpy_simple_neutron_fluence(abktflnc, pflux_fw_neutron_mw, life_plant):
    """Blanket lifetime (FPY) limited by its neutron fluence, in the `avail_2` and `avail_st` models (no zero-flux guard)."""
    return jnp.minimum(abktflnc / pflux_fw_neutron_mw, life_plant)


def blanket_lifetime_fpy_simple_displacements_per_atom(life_dpa, p_fusion_total_mw, life_plant):
    """Blanket lifetime (FPY) limited by its displacement damage, in the `avail_2` and `avail_st` models."""
    return jnp.minimum(life_dpa / calculate_dpa_per_fpy(p_fusion_total_mw), life_plant)


def calculate_u_planned(life_blkt_fpy, adivflnc, pflux_div_heat_load_mw, life_plant, num_rh_systems):
    """Planned unavailability (-) of the `avail_2` model, and the divertor lifetime (FPY)."""
    life_div_fpy = calculate_divertor_lifetime(adivflnc, pflux_div_heat_load_mw, life_plant)

    mttr_blanket  = (21.0 * num_rh_systems ** (-0.9) + 2.0) / 12.0
    mttr_divertor = 0.7 * mttr_blanket

    shorter_is_div    = life_div_fpy < life_blkt_fpy
    lifetime_shortest = jnp.where(shorter_is_div, life_div_fpy, life_blkt_fpy)
    lifetime_longest  = jnp.where(shorter_is_div, life_blkt_fpy, life_div_fpy)
    mttr_shortest     = jnp.where(shorter_is_div, mttr_divertor, mttr_blanket)

    n = jnp.ceil(lifetime_longest / lifetime_shortest) - 1.0
    u_planned = (n * mttr_shortest + mttr_blanket) / (
        (n + 1.0) * lifetime_shortest + (n * mttr_shortest + mttr_blanket)
    )
    return u_planned, life_div_fpy


def _availability(
    life_blkt_fpy,
    life_div_fpy,
    u_planned,
    u_unplanned_cp,
    life_plant,
    temp_tf_superconductor_margin_min,
    temp_cs_superconductor_margin_min,
    conf_mag,
    temp_margin,
    div_prob_fail,
    div_umain_time,
    div_nu,
    div_nref,
    fwbs_prob_fail,
    fwbs_umain_time,
    fwbs_nu,
    fwbs_nref,
    num_rh_systems,
    n_vac_pumps_high,
    redun_vac,
    t_plant_pulse_burn,
    t_plant_pulse_total,
):
    """The unplanned unavailability and the availability-adjusted lifetimes shared by `avail_2` and `avail_st`.

    Returns (life_blkt_fpy, life_div_fpy, life_hcd_fpy, t_plant_operational_total_yrs, f_t_plant_available, cpfact).
    """
    t_plant_operational_total_yrs = life_plant * (1.0 - u_planned)
    u_unplanned = jnp.minimum(
        1.0,
        calculate_u_unplanned_magnets(
            temp_tf_superconductor_margin_min, temp_cs_superconductor_margin_min, t_plant_operational_total_yrs,
            conf_mag, temp_margin)
        + calculate_u_unplanned_divertor(
            life_div_fpy, t_plant_pulse_total, div_prob_fail, div_umain_time, div_nu, div_nref)
        + calculate_u_unplanned_fwbs(
            life_blkt_fpy, t_plant_pulse_total, fwbs_prob_fail, fwbs_umain_time, fwbs_nu, fwbs_nref)
        + calculate_u_unplanned_bop(t_plant_operational_total_yrs)
        + calculate_u_unplanned_hcd()
        + calculate_u_unplanned_vacuum(
            t_plant_operational_total_yrs, life_plant, num_rh_systems, n_vac_pumps_high, redun_vac)
        + u_unplanned_cp,
    )
    f_t_plant_available = jnp.maximum(1.0 - (u_planned + u_unplanned + u_planned * u_unplanned), 0.0)

    life_blkt_fpy_mod = jnp.where(
        life_blkt_fpy < life_plant, jnp.minimum(life_blkt_fpy / f_t_plant_available, life_plant), life_blkt_fpy)
    life_div_fpy_mod = jnp.where(
        life_div_fpy < life_plant, jnp.minimum(life_div_fpy / f_t_plant_available, life_plant), life_div_fpy)
    life_hcd_fpy_mod = jnp.where(life_blkt_fpy < life_plant, life_blkt_fpy_mod, life_blkt_fpy)
    cpfact = f_t_plant_available * (t_plant_pulse_burn / t_plant_pulse_total)
    return (
        life_blkt_fpy_mod,
        life_div_fpy_mod,
        life_hcd_fpy_mod,
        t_plant_operational_total_yrs,
        f_t_plant_available,
        cpfact,
    )


def calculate_avail_2(
    life_blkt_fpy,
    adivflnc,
    pflux_div_heat_load_mw,
    life_plant,
    num_rh_systems,
    temp_tf_superconductor_margin_min,
    temp_cs_superconductor_margin_min,
    conf_mag,
    temp_margin,
    div_prob_fail,
    div_umain_time,
    div_nu,
    div_nref,
    fwbs_prob_fail,
    fwbs_umain_time,
    fwbs_nu,
    fwbs_nref,
    n_vac_pumps_high,
    redun_vac,
    t_plant_pulse_burn,
    t_plant_pulse_total,
):
    """Plant availability, MORRIS model, from the unadjusted blanket lifetime `life_blkt_fpy` (FPY).

    Returns (life_blkt_fpy, life_div_fpy, life_hcd_fpy, t_plant_operational_total_yrs, f_t_plant_available, cpfact).
    """
    u_planned, life_div_fpy = calculate_u_planned(
        life_blkt_fpy, adivflnc, pflux_div_heat_load_mw, life_plant, num_rh_systems)
    return _availability(
        life_blkt_fpy, life_div_fpy, u_planned, 0.0, life_plant,
        temp_tf_superconductor_margin_min, temp_cs_superconductor_margin_min, conf_mag, temp_margin,
        div_prob_fail, div_umain_time, div_nu, div_nref, fwbs_prob_fail, fwbs_umain_time, fwbs_nu, fwbs_nref,
        num_rh_systems, n_vac_pumps_high, redun_vac, t_plant_pulse_burn, t_plant_pulse_total)


def calculate_avail_st(
    life_blkt_fpy,
    cplife,
    adivflnc,
    pflux_div_heat_load_mw,
    life_plant,
    tmain,
    temp_tf_superconductor_margin_min,
    temp_cs_superconductor_margin_min,
    conf_mag,
    temp_margin,
    div_prob_fail,
    div_umain_time,
    div_nu,
    div_nref,
    fwbs_prob_fail,
    fwbs_umain_time,
    fwbs_nu,
    fwbs_nref,
    num_rh_systems,
    n_vac_pumps_high,
    redun_vac,
    u_unplanned_cp,
    t_plant_pulse_burn,
    t_plant_pulse_total,
):
    """Plant availability, ST model, from the unadjusted blanket and centrepost lifetimes `life_blkt_fpy`, `cplife`
    (FPY); planned maintenance replaces every component at the shortest lifetime, in `tmain` years.

    Returns (life_blkt_fpy, life_div_fpy, life_hcd_fpy, t_plant_operational_total_yrs, f_t_plant_available, cpfact).
    """
    life_div_fpy = calculate_divertor_lifetime(adivflnc, pflux_div_heat_load_mw, life_plant)
    shortest_lifetime = jnp.minimum(
        jnp.minimum(jnp.minimum(life_blkt_fpy, life_div_fpy), cplife), jnp.minimum(life_blkt_fpy, life_plant))
    u_planned = tmain / (shortest_lifetime + tmain)
    return _availability(
        life_blkt_fpy, life_div_fpy, u_planned, u_unplanned_cp, life_plant,
        temp_tf_superconductor_margin_min, temp_cs_superconductor_margin_min, conf_mag, temp_margin,
        div_prob_fail, div_umain_time, div_nu, div_nref, fwbs_prob_fail, fwbs_umain_time, fwbs_nu, fwbs_nref,
        num_rh_systems, n_vac_pumps_high, redun_vac, t_plant_pulse_burn, t_plant_pulse_total)


def calculate_cplife_lifetime_adjustment(cplife, life_plant, f_t_plant_available):
    """Availability-adjusted centrepost lifetime (FPY) of a spherical tokamak, from its unadjusted lifetime `cplife`."""
    return jnp.where(
        cplife < life_plant,
        jnp.minimum(cplife / f_t_plant_available, life_plant),
        cplife,
    )
