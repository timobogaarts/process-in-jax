"""Stellarator coil geometry, winding-pack sizing and critical current density, by superconductor material."""

import jax.numpy as jnp

from processax.process.models.physics.superconductors import (
    bi2212,
    gl_nbti,
    gl_rebco,
    itersc,
    jcrit_nbti,
    jcrit_rebco,
    western_superconducting_nb3sn,
)
from processax.process.models.stellarator.coils.coils import bmax_from_awp


def calculate_coil_toroidal_thickness(
    dx_tf_wp_primary_toroidal, dx_tf_side_case_min, dx_tf_wp_insulation
):
    """Inboard coil leg thickness in the toroidal direction (m)."""
    return (
        dx_tf_wp_primary_toroidal + 2.0 * dx_tf_side_case_min + 2.0 * dx_tf_wp_insulation
    )


def calculate_coil_radial_thickness(
    dr_tf_nose_case, dr_tf_wp_with_insulation, dr_tf_plasma_case, dx_tf_wp_insulation
):
    """Inboard and outboard coil leg thickness in the radial direction (m): the same value for both."""
    return (
        dr_tf_nose_case
        + dr_tf_wp_with_insulation
        + dr_tf_plasma_case
        + 2.0 * dx_tf_wp_insulation
    )


def calculate_coil_cross_sectional_area(
    a_tf_wp_with_insulation, dr_tf_inboard, dx_tf_inboard_out_toroidal
):
    """Coil leg and case cross-sectional areas (m^2): `(a_tf_leg_outboard, a_tf_coil_inboard_case)`, the legs being identical."""
    a_tf_leg_outboard = dr_tf_inboard * dx_tf_inboard_out_toroidal
    a_tf_coil_inboard_case = a_tf_leg_outboard - a_tf_wp_with_insulation
    return a_tf_leg_outboard, a_tf_coil_inboard_case


def calculate_coil_half_widths(dx_tf_inboard_out_toroidal):
    """Half-widths (m) of the coil side nearest the torus centreline and the plasma: `(tfocrn, tficrn)`."""
    half = 0.5 * dx_tf_inboard_out_toroidal
    return half, half


def calculate_plasma_facing_coil_area(
    n_tf_coils, dx_tf_inboard_out_toroidal, len_tf_coil
):
    """Surface area (m^2) of the plasma-facing coil side, inboard and outboard, taken as equal."""
    area = n_tf_coils * dx_tf_inboard_out_toroidal * 0.5 * len_tf_coil
    return area, area


def calculate_coil_coil_toroidal_gap(
    dmin,
    r_coil_major,
    r_coil_minor,
    coil_rmajor,
    coil_rminor,
    dx_tf_inboard_out_toroidal,
):
    """Toroidal gap (m) between two stellarator coils, and the leftover gap: `(coilcoilgap, toroidalgap)`."""
    toroidalgap = (
        dmin
        * (r_coil_major - r_coil_minor)
        / (coil_rmajor - coil_rminor)
    )
    coilcoilgap = toroidalgap - dx_tf_inboard_out_toroidal
    return coilcoilgap, toroidalgap


def select_coil_coil_toroidal_gap(
    dmin,
    r_coil_major,
    r_coil_minor,
    coil_rmajor,
    coil_rminor,
    dx_tf_inboard_out_toroidal,
):
    """Leftover toroidal gap (m) between stellarator coils."""
    _coilcoilgap, toroidalgap = calculate_coil_coil_toroidal_gap(
        dmin,
        r_coil_major,
        r_coil_minor,
        coil_rmajor,
        coil_rminor,
        dx_tf_inboard_out_toroidal,
    )
    return toroidalgap


def calculate_coils_summary_variables(
    n_tf_coils, a_tf_leg_outboard, coilcurrent, r_coil_major, r_coil_minor, awp_rad
):
    """Aggregate coil quantities over all coils: total inboard area (m^2), total current (A), current density and peak-field radius."""
    a_tf_inboard_total = n_tf_coils * a_tf_leg_outboard
    c_tf_total = n_tf_coils * coilcurrent * 1.0e6
    j_tf_coil_full_area = c_tf_total / a_tf_inboard_total
    r_b_tf_inboard_peak_symmetric = r_coil_major - r_coil_minor + awp_rad
    return (
        a_tf_inboard_total,
        c_tf_total,
        j_tf_coil_full_area,
        r_b_tf_inboard_peak_symmetric,
    )


def calculate_inductance(
    inductance,
    f_st_rmajor,
    r_coil_minor,
    coil_rminor,
    f_st_n_coils,
):
    """Coil inductance, scaled by a^2/R, in PROCESS's `inductance` units. Reporting only."""
    return (
        inductance
        / f_st_rmajor
        * (r_coil_minor / coil_rminor) ** 2
        * f_st_n_coils**2
    )


def calculate_stored_magnetic_energy(
    inductance,
    f_st_rmajor,
    r_coil_minor,
    coil_rminor,
    f_st_n_coils,
    c_tf_total,
    n_tf_coils,
):
    """Total magnetic energy stored in the TF coil set (GJ)."""
    inductance_scaled = calculate_inductance(
        inductance,
        f_st_rmajor,
        r_coil_minor,
        coil_rminor,
        f_st_n_coils,
    )
    return 0.5 * inductance_scaled * (c_tf_total / n_tf_coils) ** 2 * 1.0e-9


def calculate_winding_pack_geometry(
    dx_tf_turn_general, dx_tf_turn_steel, dx_tf_turn_insulation
):
    """Cross-sectional areas (m^2) of the cable space and steel conduit, per turn: `(a_tf_turn_cable_space_no_void, a_tf_turn_steel)`."""
    dx_tf_turn_cable_space_average = dx_tf_turn_general - 2.0 * (
        dx_tf_turn_steel + dx_tf_turn_insulation
    )
    a_tf_turn_cable_space_no_void = 0.9 * dx_tf_turn_cable_space_average**2
    a_tf_turn_steel = (
        dx_tf_turn_cable_space_average + 2.0 * dx_tf_turn_steel
    ) ** 2 - a_tf_turn_cable_space_no_void
    return a_tf_turn_cable_space_no_void, a_tf_turn_steel


def calculate_current(f_st_b, i0, f_st_rmajor, f_st_n_coils):
    """Total coil current (A) and its ratio to the reference current: `(coilcurrent, f_st_i_total)`."""
    coilcurrent = f_st_b * i0 * f_st_rmajor / f_st_n_coils
    f_st_i_total = coilcurrent / i0
    return coilcurrent, f_st_i_total


_STRAIN = -0.005
"""Strain passed to every critical-surface branch that takes a strain argument."""


def jcrit_iter_nb3sn(b_max, t_helium):
    """Critical current density (MA/m^2), ITER Nb3Sn model (`i_tf_sc_mat == 1`)."""
    bc20m, tc0m = 32.97, 16.06
    j_crit_sc, _bcrit, _tcrit = itersc(t_helium, b_max, _STRAIN, bc20m, tc0m)
    j_crit_sc = jnp.where(b_max > bc20m, 1.0e-9, j_crit_sc)
    return jnp.maximum(1.0e-9, j_crit_sc) * 1.0e-6


def jcrit_bi2212(
    b_max,
    t_helium,
    f_a_tf_turn_cable_copper,
    f_hts,
    f_a_tf_turn_cable_space_extra_void,
    j_wp,
):
    """Critical current density (MA/m^2), Bi-2212 model (`i_tf_sc_mat == 2`). The only material whose value reads `j_tf_wp`."""
    jstrand = j_wp / (1.0 - f_a_tf_turn_cable_space_extra_void)
    j_crit_cable, _tmarg = bi2212(b_max, jstrand, t_helium, f_hts)
    return (j_crit_cable / (1.0 - f_a_tf_turn_cable_copper)) * 1.0e-6


def jcrit_old_lubell_nbti(b_max, t_helium):
    """Critical current density (MA/m^2), NbTi Lubell model (`i_tf_sc_mat == 3`)."""
    bc20m, tc0m, c0 = 15.0, 9.3, 1.0
    j_crit_sc, _tcrit = jcrit_nbti(t_helium, b_max, c0, bc20m, tc0m)
    j_crit_sc = jnp.where(b_max > bc20m, 1.0e-9, j_crit_sc)
    return jnp.maximum(1.0e-9, j_crit_sc) * 1.0e-6


def jcrit_user_defined_nb3sn(b_max, t_helium, b_crit_sc, t_crit_sc):
    """Critical current density (MA/m^2), ITER Nb3Sn model with user-defined `bc20m`/`tc0m` (`i_tf_sc_mat == 4`)."""
    j_crit_sc, _bcrit, _tcrit = itersc(t_helium, b_max, _STRAIN, b_crit_sc, t_crit_sc)
    return j_crit_sc * 1.0e-6


def jcrit_wst_nb3sn(b_max, t_helium):
    """Critical current density (MA/m^2), WST Nb3Sn model (`i_tf_sc_mat == 5`)."""
    bc20m, tc0m = 32.97, 16.06
    j_crit_sc, _bcrit, _tcrit = western_superconducting_nb3sn(
        t_helium, b_max, _STRAIN, bc20m, tc0m
    )
    return j_crit_sc * 1.0e-6


def jcrit_croco_rebco(b_max, t_helium):
    """Critical current density (MA/m^2), CROCO REBCO model (`i_tf_sc_mat == 6`).

    The source call passes a third argument that `jcrit_rebco` does not accept. This port calls it with two.
    """
    j_crit_sc, _validity, _, _ = jcrit_rebco(t_helium, b_max)
    return jnp.maximum(1.0e-9, j_crit_sc) * 1.0e-6


def jcrit_durham_nbti(b_max, t_helium, b_crit_upper_nbti, t_crit_nbti):
    """Critical current density (MA/m^2), Durham Ginzburg-Landau NbTi model (`i_tf_sc_mat == 7`)."""
    j_crit_sc, _bcrit, _tcrit = gl_nbti(
        t_helium, b_max, _STRAIN, b_crit_upper_nbti, t_crit_nbti
    )
    return j_crit_sc * 1.0e-6


def jcrit_durham_rebco(b_max, t_helium):
    """Critical current density (MA/m^2), Durham Ginzburg-Landau REBCO model (`i_tf_sc_mat == 8`)."""
    bc20m, tc0m = 429.0, 185.0
    j_crit_sc, _bcrit, _tcrit = gl_rebco(t_helium, b_max, _STRAIN, bc20m, tc0m)
    return j_crit_sc * 1.0e-6


_N_WINDING_PACK_SAMPLES = 200


def winding_pack_pre_intersect_for(
    jcrit,
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
):
    """Sampled winding-pack curves for one material's critical current law: `(wp_width_r, lhs, rhs,
    fraction_area_superconductor_of_wp, wp_width_r_min_guess)`."""
    n_it = _N_WINDING_PACK_SAMPLES
    k = jnp.arange(n_it, dtype=float)
    lo = r_coil_minor / sample_lower_divisor
    hi = r_coil_minor / 1.0
    wp_width_r = lo + (k / (n_it - 1.0)) * (hi - lo)

    b_max_k = bmax_from_awp(
        wp_width_r,
        coilcurrent,
        n_tf_coils,
        r_coil_major,
        r_coil_minor,
        a1,
        a2,
    )

    lhs = f_j_tf_wp_critical_max * jcrit(b_max_k, tftmp + tmargmin)

    fraction_area_superconductor_of_wp = (
        (a_tf_turn_cable_space_no_void * (1.0 - f_a_tf_turn_cable_space_extra_void))
        * (1.0 - f_a_tf_turn_cable_copper)
        / (dx_tf_turn_general**2)
    )

    rhs = coilcurrent / (
        wp_width_r**2 / wp_ratio * fraction_area_superconductor_of_wp
    )

    wp_width_r_min_guess = (r_coil_minor / guess_divisor) ** 2
    return wp_width_r, lhs, rhs, fraction_area_superconductor_of_wp, wp_width_r_min_guess


def winding_pack_post_intersect(
    wp_width_r_min,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    f_a_tf_turn_cable_space_extra_void,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
    dx_tf_wp_insulation,
    a_tf_turn_steel,
):
    """Winding-pack sizing after the intersection: peak field (T), conductor, cable and turn dimensions, and current density."""
    # Turn-size floor on the crossing point.
    wp_width_r_min = jnp.maximum(dx_tf_turn_general**2, wp_width_r_min)

    b_tf_inboard_peak_symmetric = bmax_from_awp(
        wp_width_r_min,
        coilcurrent,
        n_tf_coils,
        r_coil_major,
        r_coil_minor,
        a1,
        a2,
    )

    awp_tor = wp_width_r_min / wp_ratio
    dx_tf_wp_primary_toroidal = awp_tor
    dx_tf_wp_secondary_toroidal = awp_tor
    dr_tf_wp_with_insulation = wp_width_r_min

    a_tf_wp_with_insulation = (dr_tf_wp_with_insulation + 2.0 * dx_tf_wp_insulation) * (
        dx_tf_wp_primary_toroidal + 2.0 * dx_tf_wp_insulation
    )
    a_tf_wp_no_insulation = awp_tor * wp_width_r_min

    j_tf_wp_new = coilcurrent * 1.0e6 / a_tf_wp_no_insulation
    n_tf_coil_turns = a_tf_wp_no_insulation / dx_tf_turn_general**2
    c_tf_turn = coilcurrent * 1.0e6 / n_tf_coil_turns
    a_tf_wp_conductor = (
        a_tf_turn_cable_space_no_void
        * n_tf_coil_turns
        * (1.0 - f_a_tf_turn_cable_space_extra_void)
    )
    a_tf_wp_extra_void = (
        a_tf_turn_cable_space_no_void
        * n_tf_coil_turns
        * f_a_tf_turn_cable_space_extra_void
    )
    a_tf_coil_wp_turn_insulation = n_tf_coil_turns * (
        dx_tf_turn_general**2 - a_tf_turn_steel - a_tf_turn_cable_space_no_void
    )
    a_tf_wp_steel = n_tf_coil_turns * a_tf_turn_steel

    return (
        b_tf_inboard_peak_symmetric,
        dx_tf_wp_primary_toroidal,
        dx_tf_wp_secondary_toroidal,
        dr_tf_wp_with_insulation,
        j_tf_wp_new,
        n_tf_coil_turns,
        c_tf_turn,
        a_tf_wp_conductor,
        a_tf_wp_extra_void,
        a_tf_coil_wp_turn_insulation,
        a_tf_wp_steel,
        a_tf_wp_no_insulation,
        a_tf_wp_with_insulation,
    )


def winding_pack_intersect_inputs_curves(
    jcrit,
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
):
    """Sampled curves `(wp_width_r, lhs, rhs, wp_width_r_min_guess)` for one material, from its own critical current law."""
    wp_width_r, lhs, rhs, _fraction, wp_width_r_min_guess = (
        winding_pack_pre_intersect_for(
            jcrit,
            sample_lower_divisor,
            guess_divisor,
            r_coil_major,
            r_coil_minor,
            coilcurrent,
            n_tf_coils,
            a1,
            a2,
            wp_ratio,
            tftmp,
            tmargmin,
            f_a_tf_turn_cable_copper,
            f_a_tf_turn_cable_space_extra_void,
            f_j_tf_wp_critical_max,
            a_tf_turn_cable_space_no_void,
            dx_tf_turn_general,
        )
    )
    return wp_width_r, lhs, rhs, wp_width_r_min_guess


def calculate_iter_nb3sn_winding_pack_intersect_inputs(
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
):
    """Winding-pack intersection inputs for ITER Nb3Sn (`i_tf_sc_mat == 1`)."""
    return winding_pack_intersect_inputs_curves(
        jcrit_iter_nb3sn,
        sample_lower_divisor,
        guess_divisor,
        r_coil_major,
        r_coil_minor,
        coilcurrent,
        n_tf_coils,
        a1,
        a2,
        wp_ratio,
        tftmp,
        tmargmin,
        f_a_tf_turn_cable_copper,
        f_a_tf_turn_cable_space_extra_void,
        f_j_tf_wp_critical_max,
        a_tf_turn_cable_space_no_void,
        dx_tf_turn_general,
    )


def calculate_old_lubell_nbti_winding_pack_intersect_inputs(
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
):
    """Winding-pack intersection inputs for old Lubell NbTi (`i_tf_sc_mat == 3`)."""
    return winding_pack_intersect_inputs_curves(
        jcrit_old_lubell_nbti,
        sample_lower_divisor,
        guess_divisor,
        r_coil_major,
        r_coil_minor,
        coilcurrent,
        n_tf_coils,
        a1,
        a2,
        wp_ratio,
        tftmp,
        tmargmin,
        f_a_tf_turn_cable_copper,
        f_a_tf_turn_cable_space_extra_void,
        f_j_tf_wp_critical_max,
        a_tf_turn_cable_space_no_void,
        dx_tf_turn_general,
    )


def calculate_wst_nb3sn_winding_pack_intersect_inputs(
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
):
    """Winding-pack intersection inputs for WST Nb3Sn (`i_tf_sc_mat == 5`)."""
    return winding_pack_intersect_inputs_curves(
        jcrit_wst_nb3sn,
        sample_lower_divisor,
        guess_divisor,
        r_coil_major,
        r_coil_minor,
        coilcurrent,
        n_tf_coils,
        a1,
        a2,
        wp_ratio,
        tftmp,
        tmargmin,
        f_a_tf_turn_cable_copper,
        f_a_tf_turn_cable_space_extra_void,
        f_j_tf_wp_critical_max,
        a_tf_turn_cable_space_no_void,
        dx_tf_turn_general,
    )


def calculate_croco_rebco_winding_pack_intersect_inputs(
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
):
    """Winding-pack intersection inputs for CroCo REBCO (`i_tf_sc_mat == 6`)."""
    return winding_pack_intersect_inputs_curves(
        jcrit_croco_rebco,
        sample_lower_divisor,
        guess_divisor,
        r_coil_major,
        r_coil_minor,
        coilcurrent,
        n_tf_coils,
        a1,
        a2,
        wp_ratio,
        tftmp,
        tmargmin,
        f_a_tf_turn_cable_copper,
        f_a_tf_turn_cable_space_extra_void,
        f_j_tf_wp_critical_max,
        a_tf_turn_cable_space_no_void,
        dx_tf_turn_general,
    )


def calculate_durham_rebco_winding_pack_intersect_inputs(
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
):
    """Winding-pack intersection inputs for Durham REBCO (`i_tf_sc_mat == 8`)."""
    return winding_pack_intersect_inputs_curves(
        jcrit_durham_rebco,
        sample_lower_divisor,
        guess_divisor,
        r_coil_major,
        r_coil_minor,
        coilcurrent,
        n_tf_coils,
        a1,
        a2,
        wp_ratio,
        tftmp,
        tmargmin,
        f_a_tf_turn_cable_copper,
        f_a_tf_turn_cable_space_extra_void,
        f_j_tf_wp_critical_max,
        a_tf_turn_cable_space_no_void,
        dx_tf_turn_general,
    )


def calculate_bi2212_winding_pack_intersect_inputs(
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
    fhts,
    j_tf_wp,
):
    """Winding-pack intersection inputs for Bi-2212 (`i_tf_sc_mat == 2`)."""

    def jcrit(b_max, t_helium):
        return jcrit_bi2212(
            b_max,
            t_helium,
            f_a_tf_turn_cable_copper,
            fhts,
            f_a_tf_turn_cable_space_extra_void,
            j_tf_wp,
        )

    return winding_pack_intersect_inputs_curves(
        jcrit,
        sample_lower_divisor,
        guess_divisor,
        r_coil_major,
        r_coil_minor,
        coilcurrent,
        n_tf_coils,
        a1,
        a2,
        wp_ratio,
        tftmp,
        tmargmin,
        f_a_tf_turn_cable_copper,
        f_a_tf_turn_cable_space_extra_void,
        f_j_tf_wp_critical_max,
        a_tf_turn_cable_space_no_void,
        dx_tf_turn_general,
    )


def calculate_user_defined_nb3sn_winding_pack_intersect_inputs(
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
    bcritsc,
    tcritsc,
):
    """Winding-pack intersection inputs for user-defined Nb3Sn (`i_tf_sc_mat == 4`)."""

    def jcrit(b_max, t_helium):
        return jcrit_user_defined_nb3sn(b_max, t_helium, bcritsc, tcritsc)

    return winding_pack_intersect_inputs_curves(
        jcrit,
        sample_lower_divisor,
        guess_divisor,
        r_coil_major,
        r_coil_minor,
        coilcurrent,
        n_tf_coils,
        a1,
        a2,
        wp_ratio,
        tftmp,
        tmargmin,
        f_a_tf_turn_cable_copper,
        f_a_tf_turn_cable_space_extra_void,
        f_j_tf_wp_critical_max,
        a_tf_turn_cable_space_no_void,
        dx_tf_turn_general,
    )


def calculate_durham_nbti_winding_pack_intersect_inputs(
    sample_lower_divisor,
    guess_divisor,
    r_coil_major,
    r_coil_minor,
    coilcurrent,
    n_tf_coils,
    a1,
    a2,
    wp_ratio,
    tftmp,
    tmargmin,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    f_j_tf_wp_critical_max,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
    b_crit_upper_nbti,
    t_crit_nbti,
):
    """Winding-pack intersection inputs for Durham NbTi (`i_tf_sc_mat == 7`)."""

    def jcrit(b_max, t_helium):
        return jcrit_durham_nbti(b_max, t_helium, b_crit_upper_nbti, t_crit_nbti)

    return winding_pack_intersect_inputs_curves(
        jcrit,
        sample_lower_divisor,
        guess_divisor,
        r_coil_major,
        r_coil_minor,
        coilcurrent,
        n_tf_coils,
        a1,
        a2,
        wp_ratio,
        tftmp,
        tmargmin,
        f_a_tf_turn_cable_copper,
        f_a_tf_turn_cable_space_extra_void,
        f_j_tf_wp_critical_max,
        a_tf_turn_cable_space_no_void,
        dx_tf_turn_general,
    )


def calculate_casing(dr_tf_nose_case):
    """Coil case thickness (m), radial and toroidal: `(dr_tf_plasma_case, dx_tf_side_case_min)`, both equal to the nose case."""
    return dr_tf_nose_case, dr_tf_nose_case


def calculate_vertical_ports(
    max_portsize_width, f_st_rmajor, f_st_n_coils
):
    """Maximal vertical port size (m) and clearance area (m^2): `(vporttmax, vportpmax, vportamax)`."""
    vporttmax = 0.4 * max_portsize_width * f_st_rmajor / f_st_n_coils
    vportpmax = 2.0 * vporttmax
    vportamax = vporttmax * vportpmax
    return vporttmax, vportpmax, vportamax


def calculate_horizontal_ports(
    max_portsize_width, f_st_rmajor, f_st_n_coils
):
    """Maximal horizontal port size (m) and clearance area (m^2): `(hporttmax, hportpmax, hportamax)`."""
    hporttmax = 0.8 * max_portsize_width * f_st_rmajor / f_st_n_coils
    hportpmax = 2.0 * hporttmax
    hportamax = hporttmax * hportpmax
    return hporttmax, hportpmax, hportamax


def calculate_z_tf_inside_half(
    maximal_coil_height, r_coil_minor, coil_rminor
):
    """Half-height (m) to the inside edge of the TF coil, from the reference configuration."""
    return (
        0.5
        * maximal_coil_height
        * (r_coil_minor / coil_rminor)
    )


def calculate_len_tf_coil(
    coillength, r_coil_minor, coil_rminor, n_tf_coils
):
    """Estimated average length of one coil (m)."""
    return (
        coillength
        * (r_coil_minor / coil_rminor)
        / n_tf_coils
    )


def calculate_tfcryoarea(
    coilsurface, f_st_rmajor, r_coil_minor, coil_rminor
):
    """Total surface area (m^2) of the toroidal shells covering the coils.

    The factor 1.1 makes the shell bigger than the winding pack.
    """
    return (
        coilsurface
        * f_st_rmajor
        * (r_coil_minor / coil_rminor)
        * 1.1
    )

