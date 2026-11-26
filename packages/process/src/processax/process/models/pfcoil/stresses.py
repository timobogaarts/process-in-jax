"""Pure functions for CS coil stresses: hoop, radial, self-field axial, and Tresca and von Mises."""

import jax.numpy as jnp

from processax.process.models import constants

RMU0 = constants.RMU0
"""Vacuum permeability (H/m)."""


_N_AGM = 12
"""Arithmetic-geometric mean iterations in `_ellipk` and `_ellipe`.

Twelve iterations give double precision for every m in [0, 1). Fixed rather than adaptive so the trip count is static.
"""


_RADIAL_TERM_SNAP = 1e-8
"""Numerical snap of the radial stress terms to zero at the coil's inner radius, where they are algebraically zero.

Keeps the inner radial stress exactly 0.0 rather than ~1e-12.
"""


def _ellipk(m):
    """Complete elliptic integral of the first kind K(m), by the arithmetic-geometric mean.

    Uses the parameter convention m = k^2, as scipy.special.ellipk does.

    Parameters
    ----------
    m :
        Parameter, 0 <= m < 1.
    """
    a = jnp.ones_like(jnp.asarray(m, float))
    b = jnp.sqrt(1.0 - m)
    for _ in range(_N_AGM):
        a, b = 0.5 * (a + b), jnp.sqrt(a * b)
    return jnp.pi / (2.0 * a)


def _ellipe(m):
    """Complete elliptic integral of the second kind E(m), by the arithmetic-geometric mean.

    Uses the parameter convention m = k^2, as scipy.special.ellipe does.

    Parameters
    ----------
    m :
        Parameter, 0 <= m < 1.
    """
    m = jnp.asarray(m, float)
    a = jnp.ones_like(m)
    b = jnp.sqrt(1.0 - m)
    total = 0.5 * m
    for n in range(1, _N_AGM + 1):
        a_next = 0.5 * (a + b)
        b_next = jnp.sqrt(a * b)
        total = total + (2.0 ** (n - 1)) * (0.5 * (a - b)) ** 2
        a, b = a_next, b_next
    return (jnp.pi / (2.0 * a)) * (1.0 - total)


def calculate_cs_hoop_stress(
    r_stress_point,
    r_cs_inner,
    r_cs_outer,
    j_cs,
    b_cs_inner,
    f_poisson_cs_structure,
    f_a_cs_turn_steel,
):
    """Hoop stress in the CS at one radius (Pa).

    Wilson, Superconducting Magnets. The field at the outer radius is taken as 0.0.

    Parameters
    ----------
    r_stress_point :
        Radius at which the stress is wanted (m).
    r_cs_inner, r_cs_outer :
        CS inner and outer radii (m).
    j_cs :
        CS current density (A/m^2).
    b_cs_inner :
        Field at the CS inner radius (T).
    f_poisson_cs_structure :
        Poisson's ratio of the CS structure.
    f_a_cs_turn_steel :
        Steel area fraction of the CS turn cross-section; the result is divided by it.
    """
    alpha = r_cs_outer / r_cs_inner
    epsilon = r_stress_point / r_cs_inner
    b_cs_outer = 0.0

    k = ((alpha * b_cs_inner - b_cs_outer) * j_cs * r_cs_inner) / (alpha - 1.0)
    m = ((b_cs_inner - b_cs_outer) * j_cs * r_cs_inner) / (alpha - 1.0)

    hp_term_1 = k * ((2.0 + f_poisson_cs_structure) / (3.0 * (alpha + 1.0)))
    hp_term_2 = (
        alpha**2
        + alpha
        + 1.0
        + alpha**2 / epsilon**2
        - epsilon
        * (
            ((1.0 + 2.0 * f_poisson_cs_structure) * (alpha + 1.0))
            / (2.0 + f_poisson_cs_structure)
        )
    )
    hp_term_3 = m * ((3.0 + f_poisson_cs_structure) / 8.0)
    hp_term_4 = (
        alpha**2
        + 1.0
        + alpha**2 / epsilon**2
        - epsilon**2
        * ((1.0 + 3.0 * f_poisson_cs_structure) / (3.0 + f_poisson_cs_structure))
    )

    return (hp_term_1 * hp_term_2 - hp_term_3 * hp_term_4) / f_a_cs_turn_steel


def calculate_cs_radial_stress(
    r_stress_point,
    r_cs_inner,
    r_cs_outer,
    j_cs,
    b_cs_inner,
    f_poisson_cs_structure,
):
    """Radial stress in the CS at one radius (Pa).

    Not divided by the steel area fraction, unlike the hoop stress.

    Parameters
    ----------
    r_stress_point :
        Radius at which the stress is wanted (m).
    r_cs_inner, r_cs_outer :
        CS inner and outer radii (m).
    j_cs :
        CS current density (A/m^2).
    b_cs_inner :
        Field at the CS inner radius (T).
    f_poisson_cs_structure :
        Poisson's ratio of the CS structure.
    """
    alpha = r_cs_outer / r_cs_inner
    epsilon = r_stress_point / r_cs_inner
    b_cs_outer = 0.0

    k = ((alpha * b_cs_inner - b_cs_outer) * j_cs * r_cs_inner) / (alpha - 1.0)
    m = ((b_cs_inner - b_cs_outer) * j_cs * r_cs_inner) / (alpha - 1.0)

    hp_term_1 = k * ((2.0 + f_poisson_cs_structure) / (3.0 * (alpha + 1.0)))
    hp_term_2 = (
        alpha**2 + alpha + 1.0 - (alpha**2 / epsilon**2) - epsilon * (alpha + 1.0)
    )
    hp_term_2 = jnp.where(jnp.abs(hp_term_2) <= _RADIAL_TERM_SNAP, 0.0, hp_term_2)

    hp_term_3 = m * ((3.0 + f_poisson_cs_structure) / 8.0)
    hp_term_4 = alpha**2 + 1.0 - alpha**2 / epsilon**2 - epsilon**2
    hp_term_4 = jnp.where(jnp.abs(hp_term_4) <= _RADIAL_TERM_SNAP, 0.0, hp_term_4)

    return hp_term_1 * hp_term_2 - hp_term_3 * hp_term_4


def calculate_cs_self_peak_midplane_axial_stress(
    r_cs_outer, dz_cs_half, c_cs_peak, a_cs_toroidal
):
    """Axial self-force at the CS midplane and the stress it produces.

    Iwasa, Case Studies in Superconducting Magnets.

    Parameters
    ----------
    r_cs_outer :
        CS outer radius (m).
    dz_cs_half :
        CS half-height (m).
    c_cs_peak :
        Peak CS coil current (A).
    a_cs_toroidal :
        CS top-down toroidal area (m^2).

    Returns
    -------
    tuple
        (axial stress (Pa), axial force (N)).
    """
    kb2 = (4.0 * r_cs_outer**2) / (4.0 * r_cs_outer**2 + dz_cs_half**2)
    k2b2 = (4.0 * r_cs_outer**2) / (4.0 * r_cs_outer**2 + 4.0 * dz_cs_half**2)

    axial_term_1 = -(RMU0 / 2.0) * (c_cs_peak / (2.0 * dz_cs_half)) ** 2
    axial_term_2 = (
        2.0
        * dz_cs_half
        * jnp.sqrt(4.0 * r_cs_outer**2 + dz_cs_half**2)
        * (_ellipk(kb2) - _ellipe(kb2))
    )
    axial_term_3 = (
        2.0
        * dz_cs_half
        * jnp.sqrt(4.0 * r_cs_outer**2 + 4.0 * dz_cs_half**2)
        * (_ellipk(k2b2) - _ellipe(k2b2))
    )

    force = axial_term_1 * (axial_term_2 - axial_term_3)
    return force / (0.5 * a_cs_toroidal), force


def calculate_tresca_stress(stress_x, stress_y, stress_z):
    """Tresca (maximum shear) stress from three principal stresses (Pa).

    Parameters
    ----------
    stress_x, stress_y, stress_z :
        The three principal stresses (Pa).
    """
    return jnp.maximum(
        jnp.maximum(jnp.abs(stress_x - stress_y), jnp.abs(stress_y - stress_z)),
        jnp.abs(stress_x - stress_z),
    )


def calculate_von_mises_stress(
    stress_x,
    stress_y,
    stress_z,
    stress_shear_xy,
    stress_shear_yz,
    stress_shear_zx,
):
    """Von Mises stress from three principal stresses and three shear stresses (Pa).

    Parameters
    ----------
    stress_x, stress_y, stress_z :
        The three principal stresses (Pa).
    stress_shear_xy, stress_shear_yz, stress_shear_zx :
        The three shear stresses (Pa).
    """
    return jnp.sqrt(
        0.5
        * (
            (stress_x - stress_y) ** 2
            + (stress_y - stress_z) ** 2
            + (stress_z - stress_x) ** 2
            + 6 * (stress_shear_xy**2 + stress_shear_yz**2 + stress_shear_zx**2)
        )
    )


def calculate_cs_stresses(
    r_cs_inner,
    r_cs_outer,
    r_cs_middle,
    dz_cs_full,
    a_cs_toroidal,
    j_cs_pulse_start,
    b_cs_peak_pulse_start,
    c_cs_peak_ma,
    f_poisson_cs_structure,
    f_a_cs_turn_steel,
):
    """The CS stress state at the beginning of pulse (Pa, and N for the axial force).

    Returns (hoop at the inner radius, axial stress, axial force, peak radial stress at the mean radius,
    radial stress at the inner radius, peak shear stress, peak von Mises stress).

    Parameters
    ----------
    r_cs_inner, r_cs_outer, r_cs_middle :
        CS inner, outer and mean radii (m).
    dz_cs_full :
        CS full height (m).
    a_cs_toroidal :
        CS top-down toroidal area (m^2).
    j_cs_pulse_start :
        CS current density at the beginning of pulse (A/m^2).
    b_cs_peak_pulse_start :
        Peak CS field at the beginning of pulse (T).
    c_cs_peak_ma :
        Peak CS coil current (MA).
    f_poisson_cs_structure :
        Poisson's ratio of the CS structure.
    f_a_cs_turn_steel :
        Steel area fraction of the CS turn cross-section.
    """
    stress_hoop_cs_inner = calculate_cs_hoop_stress(
        r_stress_point=r_cs_inner,
        r_cs_inner=r_cs_inner,
        r_cs_outer=r_cs_outer,
        j_cs=j_cs_pulse_start,
        b_cs_inner=b_cs_peak_pulse_start,
        f_poisson_cs_structure=f_poisson_cs_structure,
        f_a_cs_turn_steel=f_a_cs_turn_steel,
    )

    stress_z, force_z = calculate_cs_self_peak_midplane_axial_stress(
        r_cs_outer=r_cs_outer,
        dz_cs_half=dz_cs_full / 2.0,
        c_cs_peak=c_cs_peak_ma * 1.0e6,
        a_cs_toroidal=a_cs_toroidal,
    )

    stress_radial_cs_peak = calculate_cs_radial_stress(
        r_stress_point=r_cs_middle,
        r_cs_inner=r_cs_inner,
        r_cs_outer=r_cs_outer,
        j_cs=j_cs_pulse_start,
        b_cs_inner=b_cs_peak_pulse_start,
        f_poisson_cs_structure=f_poisson_cs_structure,
    )
    stress_radial_cs_inner = calculate_cs_radial_stress(
        r_stress_point=r_cs_inner,
        r_cs_inner=r_cs_inner,
        r_cs_outer=r_cs_outer,
        j_cs=j_cs_pulse_start,
        b_cs_inner=b_cs_peak_pulse_start,
        f_poisson_cs_structure=f_poisson_cs_structure,
    )

    return (
        stress_hoop_cs_inner,
        stress_z,
        force_z,
        stress_radial_cs_peak,
        stress_radial_cs_inner,
        calculate_tresca_stress(
            stress_x=stress_hoop_cs_inner,
            stress_y=stress_z,
            stress_z=stress_radial_cs_peak,
        ),
        calculate_von_mises_stress(
            stress_x=stress_hoop_cs_inner,
            stress_y=stress_z,
            stress_z=stress_radial_cs_peak,
            stress_shear_xy=0.0,
            stress_shear_yz=0.0,
            stress_shear_zx=0.0,
        ),
    )


def calculate_cs_stresses_from_full_width_current(
    r_cs_inner,
    r_cs_outer,
    r_cs_middle,
    dz_cs_full,
    a_cs_toroidal,
    j_cs_pulse_start,
    b_cs_peak_pulse_start,
    c_pf_cs_coils_peak_ma,
    f_poisson_cs_structure,
    f_a_cs_turn_steel,
    topology,
):
    """`CSCoilStresses`: picks the CS's own peak current out of the full-width array."""
    return calculate_cs_stresses(
        r_cs_inner=r_cs_inner,
        r_cs_outer=r_cs_outer,
        r_cs_middle=r_cs_middle,
        dz_cs_full=dz_cs_full,
        a_cs_toroidal=a_cs_toroidal,
        j_cs_pulse_start=j_cs_pulse_start,
        b_cs_peak_pulse_start=b_cs_peak_pulse_start,
        c_cs_peak_ma=c_pf_cs_coils_peak_ma[topology.cs_index],
        f_poisson_cs_structure=f_poisson_cs_structure,
        f_a_cs_turn_steel=f_a_cs_turn_steel,
    )
