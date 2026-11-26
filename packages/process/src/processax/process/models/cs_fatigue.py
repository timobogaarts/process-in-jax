"""Central solenoid crack-growth fatigue: allowable cycles `n_cycle`, and the surface stress-intensity factor.

`embedded_stress_intensity_factor` is not implemented. `n_cycle` integrates in at most `_MAX_CRACK_STEPS` steps
(a masked `lax.scan`, so it can be differentiated); a geometry beyond that bound returns `nan`.
"""

import jax.numpy as jnp
from jax import lax

from processax.process.models.safe_math import safe_pow, safe_sqrt



def surface_stress_intensity_factor(hoop_stress, t, w, a, c, phi):
    """Surface (semi-elliptical) crack stress-intensity factor (MPa m^1/2).

    Returns `nan` where the `cos` term's argument exceeds pi/2, which happens for large `a`, `c` and `t`.
    This is a domain gap of PROCESS's formula and is not guarded.
    """
    bending_stress = 0.0

    a_t = a / t
    a_t_2 = a_t**2.0
    sin_phi = jnp.sin(phi)
    cos_phi_2 = jnp.cos(phi) ** 2.0

    # `a <= c` formula
    a_c = a / c
    q_le = 1.0 + 1.464 * safe_pow(a_c, 1.65)
    m1_le = 1.13 - 0.09 * a_c
    m2_le = -0.54 + 0.89 / (0.2 + a_c)
    m3_le = 0.5 - 1.0 / (0.65 + a_c) + 14.0 * safe_pow(1.0 - a_c, 24.0)
    g_le = 1.0 + (0.1 + 0.35 * a_t_2) * (1.0 - sin_phi) ** 2.0
    f_phi_le = safe_pow(a_c**2.0 * cos_phi_2 + sin_phi**2.0, 0.25)
    p_le = 0.2 + a_c + 0.6 * a_t
    h1_le = 1.0 - 0.34 * a_t - 0.11 * a * a / (c * t)
    h2_le = (
        1.0
        + (-1.22 - 0.12 * a_c) * a_t
        + (0.55 - 1.05 * safe_pow(a_c, 0.75) + 0.47 * safe_pow(a_c, 1.5)) * a_t_2
    )

    # `a > c` formula
    c_a = c / a
    c_a_4 = c_a**4.0
    q_gt = 1.0 + 1.464 * safe_pow(c_a, 1.65)
    m1_gt = safe_sqrt(c_a) * (1.0 + 0.04 * c_a)
    m2_gt = 0.2 * c_a_4
    m3_gt = -0.11 * c_a_4
    g_gt = 1.0 + (0.1 + 0.35 * c_a * a_t_2) * (1.0 - sin_phi) ** 2.0
    f_phi_gt = safe_pow(c_a**2.0 * sin_phi**2.0 + cos_phi_2, 0.25)
    p_gt = 0.2 + c_a + 0.6 * a_t
    h1_gt = (
        1.0
        + (-0.04 - 0.41 * c_a) * a_t
        + (0.55 - 1.93 * safe_pow(c_a, 0.75) + 1.38 * safe_pow(c_a, 1.5)) * a_t_2
    )
    h2_gt = (
        1.0
        + (-2.11 + 0.77 * c_a) * a_t
        + (0.55 - 0.72 * safe_pow(c_a, 0.75) + 0.14 * c_a * 1.5) * a_t_2
    )

    a_le_c = a <= c
    q = jnp.where(a_le_c, q_le, q_gt)
    m1 = jnp.where(a_le_c, m1_le, m1_gt)
    m2 = jnp.where(a_le_c, m2_le, m2_gt)
    m3 = jnp.where(a_le_c, m3_le, m3_gt)
    g = jnp.where(a_le_c, g_le, g_gt)
    f_phi = jnp.where(a_le_c, f_phi_le, f_phi_gt)
    p = jnp.where(a_le_c, p_le, p_gt)
    h1 = jnp.where(a_le_c, h1_le, h1_gt)
    h2 = jnp.where(a_le_c, h2_le, h2_gt)

    return (
        (hoop_stress + (h1 + (h2 - h1) * safe_pow(sin_phi, p)) * bending_stress)
        * (
            (m1 + m2 * a_t_2 + m3 * a_t**4.0)
            * g
            * f_phi
            * jnp.sqrt(1.0 / jnp.cos(safe_sqrt(a_t) * jnp.pi * c / (2.0 * w)))
        )
        * safe_sqrt(jnp.pi * a / q)
    )



_DELTA = 1.0e-4
"""The fixed crack-size increment of the integration (m). Fixed by PROCESS, so not an input.
"""

_MAX_CRACK_STEPS = 512
"""Static trip bound for the crack-growth integration.

The trip count is `max(dz_cs_turn_conduit / sf_vertical_crack, dr_cs_turn_conduit / sf_radial_crack) / 1e-4`.
512 covers any conduit up to 0.051 m at a safety factor of 1; the worst case measured over the tested range is 264.
"""

_PHI = (jnp.pi / 2.0, 0.0)
"""Crack-front angles (rad) at which `k_a` and `k_c` are evaluated.
"""


def calculate_n_cycle(
    max_hoop_stress,
    residual_stress,
    t_crack_vertical,
    dz_cs_turn_conduit,
    dr_cs_turn_conduit,
    paris_coefficient,
    paris_power_law,
    walker_coefficient,
    sf_vertical_crack,
    sf_radial_crack,
    fracture_toughness,
    sf_fast_fracture,
):
    """Allowable CS load cycles, by Euler integration of crack growth (Paris law, Walker mean-stress correction).

    Returns `nan` if the crack is still growing after `_MAX_CRACK_STEPS` steps.
    """
    walker_exponent = -paris_power_law * (walker_coefficient - 1.0)

    max_hoop_stress_mpa = max_hoop_stress / 1.0e6
    residual_stress_mpa = residual_stress / 1.0e6

    # Mean stress ratio, and the Walker-corrected Paris coefficient it gives.
    r = residual_stress_mpa / (max_hoop_stress_mpa + residual_stress_mpa)
    cr = paris_coefficient / safe_pow(1.0 - r, walker_exponent)

    a_limit = dz_cs_turn_conduit / sf_vertical_crack
    c_limit = dr_cs_turn_conduit / sf_radial_crack
    k_limit = fracture_toughness / sf_fast_fracture

    def growing(state):
        a, c, _, k_max = state
        return (a <= a_limit) & (c <= c_limit) & (k_max <= k_limit)

    def step(state):
        a, c, n_pulse, _ = state
        phi_a, phi_c = _PHI
        k_a = surface_stress_intensity_factor(
            max_hoop_stress_mpa, dz_cs_turn_conduit, dr_cs_turn_conduit, a, c, phi_a
        )
        k_c = surface_stress_intensity_factor(
            max_hoop_stress_mpa, dz_cs_turn_conduit, dr_cs_turn_conduit, a, c, phi_c
        )
        k_max = jnp.maximum(k_a, k_c)
        return (
            a + _DELTA * safe_pow(k_a / k_max, paris_power_law),
            c + _DELTA * safe_pow(k_c / k_max, paris_power_law),
            n_pulse + _DELTA / (cr * safe_pow(k_max, paris_power_law)),
            k_max,
        )

    # Initial crack sizes: `a` vertical, `c` radial at three times that.
    start = (
        jnp.asarray(t_crack_vertical, float),
        jnp.asarray(3.0 * t_crack_vertical, float),
        jnp.zeros_like(jnp.asarray(t_crack_vertical, float)),
        jnp.zeros_like(jnp.asarray(t_crack_vertical, float)),
    )
    # Static bound so the loop is a `scan` (see `_MAX_CRACK_STEPS`); steps after the guard fails are no-ops.

    def masked_step(state, _):
        advanced = step(state)
        keep = growing(state)
        return tuple(
            jnp.where(keep, new, old) for old, new in zip(state, advanced, strict=True)
        ), None

    final, _ = lax.scan(masked_step, start, None, length=_MAX_CRACK_STEPS)
    # Still growing after `_MAX_CRACK_STEPS` steps: the integration was truncated.
    _, _, n_pulse, _ = final
    return jnp.where(growing(final), jnp.nan, n_pulse / 2.0)
