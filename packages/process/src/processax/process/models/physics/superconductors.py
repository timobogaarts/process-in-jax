"""Critical current density fits for the superconductors in the TF and CS coils.
The jnp.where guards keep each untaken branch finite under jacfwd.
"""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow, safe_sqrt


def jcrit_rebco(temp_conductor, b_conductor):
    """Critical current density (A/m^2) of REBCO. Valid for 4.2 K <= T <= 72 K; the field limit depends on T.
    Outside that range the formula is still evaluated; validity reports it.
    """
    temp_c0max = 90.0
    b_c20max = 132.5

    c = 1.82962e8
    p = 0.5875
    q = 1.7
    alpha = 1.54121
    beta = 1.96679
    one_over_alpha = 1.0 / alpha

    in_temperature_range = (temp_conductor >= 4.2) & (temp_conductor <= 72.0)
    low_temperature = temp_conductor < 65.0
    in_field_range = jnp.where(
        low_temperature,
        (b_conductor >= 0.0) & (b_conductor <= 15.0),
        (b_conductor >= 0.0) & (b_conductor <= 11.5),
    )
    validity = in_temperature_range & in_field_range

    below_curie = temp_conductor < temp_c0max
    safe_ratio = jnp.where(below_curie, 1.0 - temp_conductor / temp_c0max, 1.0)
    birr = jnp.where(
        below_curie,
        b_c20max * safe_ratio**alpha,
        b_c20max * (1.0 - temp_conductor / temp_c0max),
    )

    below_birr = b_conductor < birr
    safe_b_ratio = jnp.where(below_birr, b_conductor / birr, 0.5)
    factor = safe_b_ratio**p * (1.0 - safe_b_ratio) ** q
    # tcb: critical temperature at field b, used only on the b_conductor >= birr arm.
    tcb = temp_c0max * (1.0 - (b_conductor / b_c20max) ** one_over_alpha)
    j_critical = jnp.where(
        below_birr,
        (c / b_conductor) * (birr**beta) * factor,
        -(temp_conductor - tcb),
    )

    return j_critical, validity, b_c20max, temp_c0max


def bottura_scaling(
    csc,
    p,
    q,
    c_a1,
    c_a2,
    epsilon_0a,
    temp_conductor,
    b_conductor,
    epsilon,
    b_c20max,
    temp_c0max,
):
    """Jc(B, T, epsilon) scaling shared by the ITER and WST Nb3Sn fits."""
    epsilon_sh = (c_a2 * epsilon_0a) / safe_sqrt(c_a1**2 - c_a2**2)

    strain_func = safe_sqrt(epsilon_sh**2 + epsilon_0a**2) - safe_sqrt(
        (epsilon - epsilon_sh) ** 2 + epsilon_0a**2
    )
    strain_func = strain_func * c_a1 - (c_a2 * epsilon)
    strain_func = 1.0 + (1.0 / (1.0 - c_a1 * epsilon_0a)) * strain_func

    b_c20_eps = b_c20max * strain_func
    temp_c0_eps = temp_c0max * safe_pow(strain_func, 1.0 / 3.0)

    f_temp_conductor_critical_no_field = temp_conductor / temp_c0_eps
    f_b_conductor_critical_no_temp = b_conductor / b_c20_eps

    normal_field = f_b_conductor_critical_no_temp < 1.0
    safe_complement = jnp.where(normal_field, 1.0 - f_b_conductor_critical_no_temp, 1.0)
    temp_critical = jnp.where(
        normal_field,
        temp_c0_eps * safe_pow(safe_complement, 1.0 / 1.52),
        -temp_c0_eps
        * safe_pow(jnp.abs(1.0 - f_b_conductor_critical_no_temp), 1.0 / 1.52),
    )

    b_critical = b_c20_eps * (1.0 - f_temp_conductor_critical_no_field**1.52)

    jc1 = (csc / b_conductor) * strain_func

    inside_critical_surface = (
        (f_temp_conductor_critical_no_field > 0.0)
        & (f_temp_conductor_critical_no_field < 1.0)
        & (b_conductor > 0.0)
        & (b_conductor < b_critical)
        & (b_critical > 0.0)
    )
    # Guard the inside arm's divisor: b_critical may be <= 0 on the untaken branch.
    safe_b_critical = jnp.where(inside_critical_surface, b_critical, 1.0)
    b_reduced = b_conductor / safe_b_critical

    jc2_inside = (1.0 - f_temp_conductor_critical_no_field**1.52) * (
        1.0 - f_temp_conductor_critical_no_field**2
    )
    # Guard the base too: (negative) ** q is nan on the untaken branch and breaks jacrev.
    safe_b_reduced = jnp.where(inside_critical_surface, b_reduced, 0.5)
    jc3_inside = safe_b_reduced**p * (1.0 - safe_b_reduced) ** q
    j_scaling_inside = jc1 * jc2_inside * jc3_inside

    jc2_outside = f_temp_conductor_critical_no_field
    jc3_outside = b_conductor / jnp.maximum(b_critical, 1.0e-8)
    j_scaling_outside = -jnp.abs(jc1 * jc2_outside * jc3_outside)

    j_scaling = jnp.where(inside_critical_surface, j_scaling_inside, j_scaling_outside)

    return j_scaling, b_critical, temp_critical


def current_sharing_temperature_start(temp_operating, j_operating, j_critical, temp_critical):
    """A start for the current-sharing temperature's root find (K): where the chord from `(temp_operating, j_critical)` to
    `(temp_critical, 0)` reaches `j_operating`, held inside the critical surface, as Newton leaves the fit's domain from outside it.

    Parameters
    ----------
    temp_operating :
        Operating temperature (K).
    j_operating :
        Operating current density in the superconductor (A/m^2).
    j_critical :
        Critical current density at the operating temperature (A/m^2).
    temp_critical :
        Critical temperature at the conductor's field (K).
    """
    inside = j_critical > 0.0
    chord = temp_operating + (temp_critical - temp_operating) * (1.0 - j_operating / jnp.where(inside, j_critical, 1.0))
    return jnp.where(inside, jnp.clip(chord, 0.2 * temp_critical, 0.9 * temp_critical), 0.9 * temp_critical)


def itersc(temp_conductor, b_conductor, strain, b_c20max, temp_c0max):
    """Critical current density, field and temperature for an ITER Nb3Sn strand."""
    csc = 19922.0
    p = 0.63
    q = 2.1
    ca1 = 44.48
    ca2 = 0.0
    epsilon_0a = 0.00256

    diter = 0.82
    f_a_strand_copper = 0.5

    j_scaling, b_critical, temp_critical = bottura_scaling(
        csc=csc,
        p=p,
        q=q,
        c_a1=ca1,
        c_a2=ca2,
        epsilon_0a=epsilon_0a,
        temp_conductor=temp_conductor,
        b_conductor=b_conductor,
        epsilon=strain,
        b_c20max=b_c20max,
        temp_c0max=temp_c0max,
    )

    scalefac = jnp.pi * (0.5 * diter) ** 2 * (1.0 - f_a_strand_copper) / 1.0e6
    j_critical = j_scaling / scalefac

    return j_critical, b_critical, temp_critical


def jcrit_nbti(temp_conductor, b_conductor, c0, b_c20max, temp_c0max):
    """Critical current density and temperature for NbTi (Lubell scaling)."""
    bratio = b_conductor / b_c20max
    below_critical_field = bratio < 1.0

    safe_complement = jnp.where(below_critical_field, 1.0 - bratio, 0.0)
    temp_critical = jnp.where(
        below_critical_field,
        temp_c0max * safe_pow(safe_complement, 0.59),
        temp_c0max * (1.0 - bratio),
    )

    tbar = 1.0 - temp_conductor / temp_critical
    j_critical = c0 * (1.0 - bratio) * tbar

    return j_critical, temp_critical


def bi2212(b_conductor, jstrand, temp_conductor, f_strain):
    """Critical current density and temperature margin for Bi-2212. Both are nan outside the fit's
    validity range.
    """
    b = b_conductor / jnp.exp(-0.168 * (temp_conductor - 4.2))

    j_critical = f_strain * (1.175e9 * jnp.exp(-0.02115 * b) - 1.288e8)

    temp_margin = (
        (1.0 / 0.168)
        * jnp.log(
            jnp.log(1.175e9 / (jstrand / f_strain + 1.288e8)) / (0.02115 * b_conductor)
        )
        + 4.2
        - temp_conductor
    )

    out_of_range = (temp_conductor > 20.0) | (b_conductor < 6.0) | (b > 104.0)
    j_critical = jnp.where(out_of_range, jnp.nan, j_critical)
    temp_margin = jnp.where(out_of_range, jnp.nan, temp_margin)

    return j_critical, temp_margin


def gl_nbti(temp_conductor, b_conductor, strain, b_c20max, t_c0):
    """Critical current density, field and temperature for NbTi (Ginzburg-Landau)."""
    a_0 = 1102e6
    p = 0.49
    q = 0.56
    n = 1.83
    v = 1.42
    u = 0.0
    w = 2.2

    c2 = -0.0025
    c3 = -0.0003
    c4 = -0.0001
    epsilon_m = -0.002e-2

    epsilon_i = strain - epsilon_m
    strain_func = 1.0 + c2 * epsilon_i**2 + c3 * epsilon_i**3 + c4 * epsilon_i**4

    t_e = t_c0 * strain_func ** (1.0 / w)
    t_reduced = temp_conductor / t_e
    a_e = a_0 * strain_func ** (u / w)

    b_critical = b_c20max * (1.0 - t_reduced**v) * strain_func
    b_reduced = b_conductor / b_critical
    t_critical = t_e

    below_bc2 = b_reduced <= 1.0
    safe_complement = jnp.where(below_bc2, 1.0 - b_reduced, 1.0)
    field_factor = jnp.where(below_bc2, safe_complement**q, (1.0 - b_reduced) ** 1.0)

    j_critical = (
        a_e
        * (t_e * (1.0 - t_reduced**2)) ** 2
        * b_critical ** (n - 3.0)
        * b_reduced ** (p - 1.0)
        * field_factor
    )

    return j_critical, b_critical, t_critical


def gl_rebco(temp_conductor, b_conductor, strain, b_c20max, t_c0):
    """Critical current density, field and temperature for SuperPower REBCO tape (Ginzburg-Landau).
    The corner b_reduced > 1 is unphysical and not tested.
    """
    a_0 = 2.95e2

    p = 0.32
    q = 2.50
    n = 3.33
    s = 5.27

    c2 = -0.0191
    c3 = 0.0039
    c4 = 0.00103
    epsilon_m = 0.058

    u = 0.0
    w = 2.2

    epsilon_i = strain - epsilon_m
    strain_func = 1.0 + c2 * epsilon_i**2 + c3 * epsilon_i**3 + c4 * epsilon_i**4

    t_e = t_c0 * strain_func ** (1.0 / w)
    t_reduced = temp_conductor / t_e
    a_e = a_0 * strain_func ** (u / w)

    b_critical = b_c20max * (1.0 - t_reduced) ** s * strain_func
    b_reduced = b_conductor / b_critical
    temp_critical = t_e

    j_critical = (
        a_e
        * (t_e * (1.0 - t_reduced**2)) ** 2
        * b_critical ** (n - 3.0)
        * b_reduced ** (p - 1.0)
        * (1.0 - b_reduced) ** q
    )

    return j_critical, b_critical, temp_critical


def hijc_rebco(
    temp_conductor,
    b_conductor,
    b_c20max,
    t_c0,
    dr_hts_tape,
    dx_hts_tape_rebco,
    dx_hts_tape_total,
):
    """Engineering critical current density per tape (A/m^2), field and temperature for
    high-current-density REBCO (Wolf/Hazelton/Zhai). Non-finite above t_c0, where
    the real-domain power has no real value.
    """
    a = 1.4
    b = 2.005
    a_0 = 2.2e8
    p = 0.39
    q = 0.9
    u = 33450.0
    v = -176577.0

    b_critical = b_c20max * safe_pow(1.0 - temp_conductor / t_c0, a)

    temp_critical = 0.999965 * t_c0

    a_t = a_0 + (u * temp_conductor**2) + (v * temp_conductor)

    ratio = b_conductor / b_critical
    q_base = jnp.where(b_critical > b_conductor, 1.0 - ratio, ratio - 1.0)

    cur_critical = (
        (a_t / b_conductor)
        * safe_pow(b_critical, b)
        * safe_pow(ratio, p)
        * safe_pow(q_base, q)
    )

    j_critical = (
        cur_critical
        * (dr_hts_tape * dx_hts_tape_rebco)
        / (dr_hts_tape * dx_hts_tape_total)
    )

    return j_critical, b_critical, temp_critical


def western_superconducting_nb3sn(
    temp_conductor, b_conductor, strain, b_c20max, temp_c0max
):
    """Critical current density, field and temperature for WST Nb3Sn."""
    csc = 83075.0
    p = 0.593
    q = 2.156
    c_a1 = 50.06
    c_a2 = 0.0
    epsilon_0a = 0.00312

    j_scaling, b_critical, t_critical = bottura_scaling(
        csc=csc,
        p=p,
        q=q,
        c_a1=c_a1,
        c_a2=c_a2,
        epsilon_0a=epsilon_0a,
        temp_conductor=temp_conductor,
        b_conductor=b_conductor,
        epsilon=strain,
        b_c20max=b_c20max,
        temp_c0max=temp_c0max,
    )

    scalefac = 1.0e6
    j_critical = j_scaling * scalefac

    return j_critical, b_critical, t_critical


