"""Stellarator TF coil critical current density, by superconductor model, and monotone interpolation helpers."""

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


def j_crit_cable_from_fraction(j_crit_sc, f_tf_conductor_copper, f_he):
    """Critical current density (A/m^2) of a cable: superconductor value times the non-copper and conductor fractions."""
    return j_crit_sc * (1.0 - f_tf_conductor_copper) * (1.0 - f_he)


def bmax_from_awp(
    wp_width_radial,
    current,
    n_tf_coils,
    r_coil_major,
    r_coil_minor,
    a1,
    a2,
):
    """Fitted peak field (T) on the TF coil winding pack, as a function of its width."""
    return (
        2e-1  # mu x 1e6, to use current in MA
        * current
        * n_tf_coils
        / (r_coil_major - r_coil_minor)
        * (a1 + a2 * r_coil_major / wp_width_radial)
    )


# No graph node for these two: they are called only inside the winding-pack solve in `calculate.py`.
# `jcrit_from_material` is split into one function per `i_tf_sc_mat` value. Each returns `j_crit_sc` in MA/m^2.


def jcrit_from_material_iter_nb3sn(t_helium, b_max):
    """Critical current density (MA/m^2), ITER Nb3Sn model (`i_tf_sc_mat == 1`), floored at 1e-9."""
    bc20m, tc0m = 32.97, 16.06
    strain = -0.005
    j_crit_sc, _b_critical, _temp_critical = itersc(t_helium, b_max, strain, bc20m, tc0m)
    j_crit_sc = jnp.where(b_max > bc20m, 1.0e-9, j_crit_sc)
    j_crit_sc = jnp.maximum(1.0e-9, j_crit_sc)
    return j_crit_sc * 1.0e-6


def jcrit_from_material_bi2212(
    t_helium,
    b_max,
    j_tf_wp,
    f_a_tf_turn_cable_space_extra_void,
    fhts,
    f_a_tf_turn_cable_copper,
):
    """Critical current density (MA/m^2), Bi-2212 model (`i_tf_sc_mat == 2`), backed out of the cable current density. No floor."""
    f_he = f_a_tf_turn_cable_space_extra_void
    jstrand = j_tf_wp / (1.0 - f_he)
    j_crit_cable, _t_margin = bi2212(b_max, jstrand, t_helium, fhts)
    j_crit_sc = j_crit_cable / (1.0 - f_a_tf_turn_cable_copper)
    return j_crit_sc * 1.0e-6


def jcrit_from_material_nbti_lubell(t_helium, b_max):
    """Critical current density (MA/m^2), NbTi Lubell model (`i_tf_sc_mat == 3`), floored at 1e-9."""
    bc20m, tc0m, c0 = 15.0, 9.3, 1.0
    j_crit_sc, _t_critical = jcrit_nbti(t_helium, b_max, c0, bc20m, tc0m)
    j_crit_sc = jnp.where(b_max > bc20m, 1.0e-9, j_crit_sc)
    j_crit_sc = jnp.maximum(1.0e-9, j_crit_sc)
    return j_crit_sc * 1.0e-6


def jcrit_from_material_iter_nb3sn_user_defined(t_helium, b_max, bcritsc, tcritsc):
    """Critical current density (MA/m^2), ITER Nb3Sn model with user-defined `bc20m`/`tc0m` (`i_tf_sc_mat == 4`). No floor."""
    strain = -0.005
    j_crit_sc, _b_critical, _temp_critical = itersc(
        t_helium, b_max, strain, bcritsc, tcritsc
    )
    return j_crit_sc * 1.0e-6


def jcrit_from_material_wst_nb3sn(t_helium, b_max):
    """Critical current density (MA/m^2), WST Nb3Sn model (`i_tf_sc_mat == 5`). No floor."""
    bc20m, tc0m = 32.97, 16.06
    strain = -0.005
    j_crit_sc, _b_critical, _t_critical = western_superconducting_nb3sn(
        t_helium, b_max, strain, bc20m, tc0m
    )
    return j_crit_sc * 1.0e-6


def jcrit_from_material_rebco(t_helium, b_max):
    """Critical current density (MA/m^2), REBCO HTS model (`i_tf_sc_mat == 6`).

    The source calls `jcrit_rebco` with three arguments, but it takes two. This port uses the two-argument form.
    """
    j_crit_sc, _validity, _b_c20max, _temp_c0max = jcrit_rebco(t_helium, b_max)
    j_crit_sc = jnp.maximum(1.0e-9, j_crit_sc)
    return j_crit_sc * 1.0e-6


def jcrit_from_material_gl_nbti(t_helium, b_max, b_crit_upper_nbti, t_crit_nbti):
    """Critical current density (MA/m^2), Durham Ginzburg-Landau NbTi model (`i_tf_sc_mat == 7`). No floor."""
    strain = -0.005
    j_crit_sc, _b_critical, _t_critical = gl_nbti(
        t_helium, b_max, strain, b_crit_upper_nbti, t_crit_nbti
    )
    return j_crit_sc * 1.0e-6


def jcrit_from_material_gl_rebco(t_helium, b_max):
    """Critical current density (MA/m^2), Durham Ginzburg-Landau REBCO model (`i_tf_sc_mat == 8`). No floor."""
    bc20m, tc0m = 429.0, 185.0
    strain = -0.005
    j_crit_sc, _b_critical, _temp_critical = gl_rebco(
        t_helium, b_max, strain, bc20m, tc0m
    )
    return j_crit_sc * 1.0e-6


def _pchip_slopes(xp, fp):
    """Fritsch-Carlson tangents of a monotone cubic Hermite interpolant."""
    h = xp[1:] - xp[:-1]
    delta = (fp[1:] - fp[:-1]) / h

    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    same_sign = delta[:-1] * delta[1:] > 0.0
    harmonic = (w1 + w2) / (
        w1 / jnp.where(delta[:-1] == 0, 1.0, delta[:-1])
        + w2 / jnp.where(delta[1:] == 0, 1.0, delta[1:])
    )
    d_interior = jnp.where(same_sign, harmonic, 0.0)

    def _edge(h0, h1, d0, d1):
        d = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        d = jnp.where(jnp.sign(d) != jnp.sign(d0), 0.0, d)
        d = jnp.where(
            (jnp.sign(d0) != jnp.sign(d1)) & (jnp.abs(d) > 3.0 * jnp.abs(d0)),
            3.0 * d0,
            d,
        )
        return d

    d_first = _edge(h[0], h[1], delta[0], delta[1])
    d_last = _edge(h[-1], h[-2], delta[-1], delta[-2])
    return jnp.concatenate([d_first[None], d_interior, d_last[None]])


def pchip_interp(x, xp, fp):
    """Monotone cubic interpolation (C1). Flat extrapolation outside `[xp[0], xp[-1]]`, as `jnp.interp`."""
    d = _pchip_slopes(xp, fp)
    n = xp.shape[0]
    xc = jnp.clip(x, xp[0], xp[-1])
    i = jnp.clip(jnp.searchsorted(xp, xc, side="right") - 1, 0, n - 2)
    x0, x1 = xp[i], xp[i + 1]
    y0, y1 = fp[i], fp[i + 1]
    d0, d1 = d[i], d[i + 1]
    h = x1 - x0
    t = (xc - x0) / h
    t2 = t * t
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * h * d0
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * h * d1
    )


def intersect_residual(x, x1, y1, x2, y2):
    """Residual `y1(x) - y2(x)` of two tabulated curves, interpolated with a monotone cubic.

    A deliberate divergence from PROCESS, which interpolates linearly: a linear residual has derivative jumps at every
    breakpoint, and those stall the solver.
    """
    return pchip_interp(x, x1, y1) - pchip_interp(x, x2, y2)


