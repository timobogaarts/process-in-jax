"""Superconducting TF coil functions: winding pack and case geometry, masses, and superconductor temperature margins."""

import jax.numpy as jnp

from processax.process.models.physics.superconductors import (
    current_sharing_temperature_start,
    gl_nbti,
    itersc,
    jcrit_nbti,
    western_superconducting_nb3sn,
)
from processax.process.models.safe_math import safe_sqrt
from processax.process.models import constants

_RIPPLE_FLAT_ALLOWANCE = 1.09
"""Ripple factor for the `else` arm of the ripple calculation."""


def _wp_common_geometry(
    *,
    r_tf_inboard_in,
    dr_tf_nose_case,
    dr_tf_wp_with_insulation,
    tan_theta_coil,
    dx_tf_side_case_min,
    dx_tf_wp_insulation,
    dx_tf_wp_insertion_gap,
):
    """Five winding-pack quantities shared by the winding-pack geometry variants."""
    r_tf_wp_inboard_inner = r_tf_inboard_in + dr_tf_nose_case
    r_tf_wp_inboard_outer = r_tf_wp_inboard_inner + dr_tf_wp_with_insulation
    r_tf_wp_inboard_centre = 0.5 * (r_tf_wp_inboard_inner + r_tf_wp_inboard_outer)

    dx_tf_wp_inner_toroidal = 2.0 * r_tf_wp_inboard_inner * tan_theta_coil
    dx_tf_wp_toroidal_min = dx_tf_wp_inner_toroidal - 2.0 * dx_tf_side_case_min

    dr_tf_wp_no_insulation = dr_tf_wp_with_insulation - 2.0 * (
        dx_tf_wp_insulation + dx_tf_wp_insertion_gap
    )
    return (
        r_tf_wp_inboard_inner,
        r_tf_wp_inboard_outer,
        r_tf_wp_inboard_centre,
        dx_tf_wp_toroidal_min,
        dr_tf_wp_no_insulation,
    )


def superconducting_tf_wp_geometry_rectangular(
    r_tf_inboard_in,
    dr_tf_nose_case,
    dr_tf_wp_with_insulation,
    tan_theta_coil,
    dx_tf_side_case_min,
    dx_tf_wp_insulation,
    dx_tf_wp_insertion_gap,
):
    """Winding-pack geometry (m, m2) for a rectangular winding pack.

    Returns the radii, toroidal widths and areas of the winding pack.
    """
    (
        r_tf_wp_inboard_inner,
        r_tf_wp_inboard_outer,
        r_tf_wp_inboard_centre,
        dx_tf_wp_toroidal_min,
        dr_tf_wp_no_insulation,
    ) = _wp_common_geometry(
        r_tf_inboard_in=r_tf_inboard_in,
        dr_tf_nose_case=dr_tf_nose_case,
        dr_tf_wp_with_insulation=dr_tf_wp_with_insulation,
        tan_theta_coil=tan_theta_coil,
        dx_tf_side_case_min=dx_tf_side_case_min,
        dx_tf_wp_insulation=dx_tf_wp_insulation,
        dx_tf_wp_insertion_gap=dx_tf_wp_insertion_gap,
    )

    dx_tf_wp_primary_toroidal = dx_tf_wp_toroidal_min
    dx_tf_wp_secondary_toroidal = dx_tf_wp_toroidal_min
    dx_tf_wp_toroidal_average = dx_tf_wp_toroidal_min

    a_tf_wp_with_insulation = dr_tf_wp_with_insulation * dx_tf_wp_primary_toroidal

    a_tf_wp_no_insulation = (
        dr_tf_wp_with_insulation - 2.0 * (dx_tf_wp_insulation + dx_tf_wp_insertion_gap)
    ) * (
        dx_tf_wp_primary_toroidal - 2.0 * (dx_tf_wp_insulation + dx_tf_wp_insertion_gap)
    )

    a_tf_wp_ground_insulation = (
        dr_tf_wp_with_insulation - 2.0 * dx_tf_wp_insertion_gap
    ) * (
        dx_tf_wp_primary_toroidal - 2.0 * dx_tf_wp_insertion_gap
    ) - a_tf_wp_no_insulation

    return (
        r_tf_wp_inboard_inner,
        r_tf_wp_inboard_outer,
        r_tf_wp_inboard_centre,
        dx_tf_wp_toroidal_min,
        dr_tf_wp_no_insulation,
        dx_tf_wp_primary_toroidal,
        dx_tf_wp_secondary_toroidal,
        dx_tf_wp_toroidal_average,
        a_tf_wp_with_insulation,
        a_tf_wp_no_insulation,
        a_tf_wp_ground_insulation,
    )


def superconducting_tf_wp_geometry_double_rectangular(
    r_tf_inboard_in,
    dr_tf_nose_case,
    dr_tf_wp_with_insulation,
    tan_theta_coil,
    dx_tf_side_case_min,
    dx_tf_wp_insulation,
    dx_tf_wp_insertion_gap,
):
    """Winding-pack geometry (m, m2) for a double-rectangular winding pack, same outputs as the rectangular one."""
    (
        r_tf_wp_inboard_inner,
        r_tf_wp_inboard_outer,
        r_tf_wp_inboard_centre,
        dx_tf_wp_toroidal_min,
        dr_tf_wp_no_insulation,
    ) = _wp_common_geometry(
        r_tf_inboard_in=r_tf_inboard_in,
        dr_tf_nose_case=dr_tf_nose_case,
        dr_tf_wp_with_insulation=dr_tf_wp_with_insulation,
        tan_theta_coil=tan_theta_coil,
        dx_tf_side_case_min=dx_tf_side_case_min,
        dx_tf_wp_insulation=dx_tf_wp_insulation,
        dx_tf_wp_insertion_gap=dx_tf_wp_insertion_gap,
    )

    dx_tf_wp_primary_toroidal = 2.0 * (
        r_tf_wp_inboard_centre * tan_theta_coil - dx_tf_side_case_min
    )
    dx_tf_wp_secondary_toroidal = 2.0 * (
        r_tf_wp_inboard_inner * tan_theta_coil - dx_tf_side_case_min
    )
    dx_tf_wp_toroidal_average = 0.5 * (
        dx_tf_wp_primary_toroidal + dx_tf_wp_secondary_toroidal
    )

    a_tf_wp_with_insulation = dr_tf_wp_with_insulation * dx_tf_wp_toroidal_average

    a_tf_wp_no_insulation = (
        0.5
        * (
            dr_tf_wp_with_insulation
            - 2.0 * (dx_tf_wp_insulation + dx_tf_wp_insertion_gap)
        )
        * (
            dx_tf_wp_primary_toroidal
            + dx_tf_wp_secondary_toroidal
            - 4.0 * (dx_tf_wp_insulation + dx_tf_wp_insertion_gap)
        )
    )

    a_tf_wp_ground_insulation = (
        0.5
        * (dr_tf_wp_with_insulation - 2.0 * dx_tf_wp_insertion_gap)
        * (
            dx_tf_wp_primary_toroidal
            + dx_tf_wp_secondary_toroidal
            - 4.0 * dx_tf_wp_insertion_gap
        )
        - a_tf_wp_no_insulation
    )

    return (
        r_tf_wp_inboard_inner,
        r_tf_wp_inboard_outer,
        r_tf_wp_inboard_centre,
        dx_tf_wp_toroidal_min,
        dr_tf_wp_no_insulation,
        dx_tf_wp_primary_toroidal,
        dx_tf_wp_secondary_toroidal,
        dx_tf_wp_toroidal_average,
        a_tf_wp_with_insulation,
        a_tf_wp_no_insulation,
        a_tf_wp_ground_insulation,
    )


def superconducting_tf_wp_geometry_trapezoidal(
    r_tf_inboard_in,
    dr_tf_nose_case,
    dr_tf_wp_with_insulation,
    tan_theta_coil,
    dx_tf_side_case_min,
    dx_tf_wp_insulation,
    dx_tf_wp_insertion_gap,
):
    """Winding-pack geometry (m, m2) for a trapezoidal winding pack."""
    (
        r_tf_wp_inboard_inner,
        r_tf_wp_inboard_outer,
        r_tf_wp_inboard_centre,
        dx_tf_wp_toroidal_min,
        dr_tf_wp_no_insulation,
    ) = _wp_common_geometry(
        r_tf_inboard_in=r_tf_inboard_in,
        dr_tf_nose_case=dr_tf_nose_case,
        dr_tf_wp_with_insulation=dr_tf_wp_with_insulation,
        tan_theta_coil=tan_theta_coil,
        dx_tf_side_case_min=dx_tf_side_case_min,
        dx_tf_wp_insulation=dx_tf_wp_insulation,
        dx_tf_wp_insertion_gap=dx_tf_wp_insertion_gap,
    )

    dx_tf_wp_primary_toroidal = 2.0 * (
        r_tf_wp_inboard_outer * tan_theta_coil - dx_tf_side_case_min
    )
    dx_tf_wp_secondary_toroidal = 2.0 * (
        r_tf_wp_inboard_inner * tan_theta_coil - dx_tf_side_case_min
    )
    dx_tf_wp_toroidal_average = 0.5 * (
        dx_tf_wp_primary_toroidal + dx_tf_wp_secondary_toroidal
    )

    a_tf_wp_with_insulation = (
        dr_tf_wp_with_insulation
        * 0.5
        * (dx_tf_wp_primary_toroidal + dx_tf_wp_secondary_toroidal)
    )

    a_tf_wp_no_insulation = (
        (dr_tf_wp_with_insulation - 2.0 * (dx_tf_wp_insulation + dx_tf_wp_insertion_gap))
        * (
            (
                dx_tf_wp_secondary_toroidal
                - 2.0 * (dx_tf_wp_insulation + dx_tf_wp_insertion_gap)
            )
            + (
                dx_tf_wp_primary_toroidal
                - 2.0 * (dx_tf_wp_insulation + dx_tf_wp_insertion_gap)
            )
        )
        / 2
    )

    a_tf_wp_ground_insulation = (
        dr_tf_wp_with_insulation - 2.0 * dx_tf_wp_insertion_gap
    ) * (
        (
            (dx_tf_wp_primary_toroidal - 2.0 * dx_tf_wp_insertion_gap)
            + (dx_tf_wp_secondary_toroidal - 2.0 * dx_tf_wp_insertion_gap)
        )
        / 2
    ) - a_tf_wp_no_insulation

    return (
        r_tf_wp_inboard_inner,
        r_tf_wp_inboard_outer,
        r_tf_wp_inboard_centre,
        dx_tf_wp_toroidal_min,
        dr_tf_wp_no_insulation,
        dx_tf_wp_primary_toroidal,
        dx_tf_wp_secondary_toroidal,
        dx_tf_wp_toroidal_average,
        a_tf_wp_with_insulation,
        a_tf_wp_no_insulation,
        a_tf_wp_ground_insulation,
    )


def _tf_case_areas(
    *,
    a_tf_inboard_total,
    n_tf_coils,
    a_tf_wp_with_insulation,
    a_tf_leg_outboard,
    rad_tf_coil_inboard_toroidal_half,
    tan_theta_coil,
    r_tf_wp_inboard_inner,
    r_tf_inboard_in,
    a_tf_plasma_case,
):
    """Case areas (m2) shared by the circular and straight plasma-facing cases, plus the front area the caller supplies."""
    a_tf_coil_inboard_case = (a_tf_inboard_total / n_tf_coils) - a_tf_wp_with_insulation
    a_tf_coil_outboard_case = a_tf_leg_outboard - a_tf_wp_with_insulation
    a_tf_coil_nose_case = (
        tan_theta_coil * r_tf_wp_inboard_inner**2
        - rad_tf_coil_inboard_toroidal_half * r_tf_inboard_in**2
    )
    return (
        a_tf_coil_inboard_case,
        a_tf_coil_outboard_case,
        a_tf_plasma_case,
        a_tf_coil_nose_case,
    )


def tf_case_areas_circular_front(
    a_tf_inboard_total,
    n_tf_coils,
    a_tf_wp_with_insulation,
    a_tf_leg_outboard,
    rad_tf_coil_inboard_toroidal_half,
    r_tf_inboard_out,
    tan_theta_coil,
    r_tf_wp_inboard_outer,
    r_tf_wp_inboard_inner,
    r_tf_inboard_in,
):
    """Case areas (m2) for the circular plasma-facing case.

    Does not read dr_tf_plasma_case.

    Returns (a_tf_coil_inboard_case, a_tf_coil_outboard_case, a_tf_plasma_case, a_tf_coil_nose_case).
    """
    a_tf_plasma_case = (rad_tf_coil_inboard_toroidal_half * r_tf_inboard_out**2) - (
        tan_theta_coil * r_tf_wp_inboard_outer**2
    )
    return _tf_case_areas(
        a_tf_inboard_total=a_tf_inboard_total,
        n_tf_coils=n_tf_coils,
        a_tf_wp_with_insulation=a_tf_wp_with_insulation,
        a_tf_leg_outboard=a_tf_leg_outboard,
        rad_tf_coil_inboard_toroidal_half=rad_tf_coil_inboard_toroidal_half,
        tan_theta_coil=tan_theta_coil,
        r_tf_wp_inboard_inner=r_tf_wp_inboard_inner,
        r_tf_inboard_in=r_tf_inboard_in,
        a_tf_plasma_case=a_tf_plasma_case,
    )


def tf_case_areas_straight_front(
    a_tf_inboard_total,
    n_tf_coils,
    a_tf_wp_with_insulation,
    a_tf_leg_outboard,
    rad_tf_coil_inboard_toroidal_half,
    tan_theta_coil,
    r_tf_wp_inboard_outer,
    dr_tf_plasma_case,
    r_tf_wp_inboard_inner,
    r_tf_inboard_in,
):
    """Case areas (m2) for the straight plasma-facing case.

    Reads dr_tf_plasma_case and does not read r_tf_inboard_out.
    """
    a_tf_plasma_case = (
        (r_tf_wp_inboard_outer + dr_tf_plasma_case) ** 2 - r_tf_wp_inboard_outer**2
    ) * tan_theta_coil
    return _tf_case_areas(
        a_tf_inboard_total=a_tf_inboard_total,
        n_tf_coils=n_tf_coils,
        a_tf_wp_with_insulation=a_tf_wp_with_insulation,
        a_tf_leg_outboard=a_tf_leg_outboard,
        rad_tf_coil_inboard_toroidal_half=rad_tf_coil_inboard_toroidal_half,
        tan_theta_coil=tan_theta_coil,
        r_tf_wp_inboard_inner=r_tf_wp_inboard_inner,
        r_tf_inboard_in=r_tf_inboard_in,
        a_tf_plasma_case=a_tf_plasma_case,
    )


def dx_tf_side_case_rectangular(
    dx_tf_side_case_min, tan_theta_coil, dr_tf_wp_with_insulation
):
    """Sidewall case thickness (m) for the rectangular arm.

    Returns (dx_tf_side_case_average, dx_tf_side_case_peak).
    """
    return (
        dx_tf_side_case_min + 0.5 * tan_theta_coil * dr_tf_wp_with_insulation,
        dx_tf_side_case_min + tan_theta_coil * dr_tf_wp_with_insulation,
    )


def dx_tf_side_case_double_rectangular(
    dx_tf_side_case_min, tan_theta_coil, dr_tf_wp_with_insulation
):
    """Sidewall case thickness (m) for the double-rectangular arm."""
    return (
        dx_tf_side_case_min + 0.25 * tan_theta_coil * dr_tf_wp_with_insulation,
        dx_tf_side_case_min + 0.5 * tan_theta_coil * dr_tf_wp_with_insulation,
    )


def dx_tf_side_case_trapezoidal(dx_tf_side_case_min):
    """Sidewall case thickness (m) for the trapezoidal arm, constant so peak equals average."""
    return dx_tf_side_case_min, dx_tf_side_case_min


def tf_wp_currents(c_tf_total, n_tf_coils, a_tf_wp_no_insulation):
    """Winding-pack engineering current density (A/m2), floored at 1."""
    return jnp.maximum(1.0, c_tf_total / (n_tf_coils * a_tf_wp_no_insulation))


def peak_b_tf_inboard_with_ripple_kovari(
    n_tf_coils,
    dx_tf_wp_primary_toroidal,
    dr_tf_wp_no_insulation,
    r_tf_wp_inboard_centre,
    b_tf_inboard_peak_symmetric,
    coefficients,
):
    """Peak inboard field with ripple (T) from a MAGINT fit, for 16, 18 or 20 coils.

    Returns (tf_fit_t, tf_fit_z, f_b_tf_inboard_peak_ripple_symmetric, b_tf_inboard_peak_with_ripple): the two dimensionless winding-pack widths, the ripple factor, and the peak field (T).
    """
    a0, a1, a2, a3 = coefficients

    dx_tf_wp_toroidal_max = (
        2.0 * r_tf_wp_inboard_centre + dr_tf_wp_no_insulation
    ) * jnp.tan(jnp.pi / n_tf_coils)

    tf_fit_t = dx_tf_wp_primary_toroidal / dx_tf_wp_toroidal_max
    tf_fit_z = dr_tf_wp_no_insulation / dx_tf_wp_toroidal_max

    f_b_tf_inboard_peak_ripple_symmetric = (
        a0 + a1 * jnp.exp(-tf_fit_t) + a2 * tf_fit_z + a3 * tf_fit_z * tf_fit_t
    )
    return (
        tf_fit_t,
        tf_fit_z,
        f_b_tf_inboard_peak_ripple_symmetric,
        f_b_tf_inboard_peak_ripple_symmetric * b_tf_inboard_peak_symmetric,
    )


def peak_b_tf_inboard_with_ripple_flat(b_tf_inboard_peak_symmetric):
    """Peak inboard field ripple for coil counts other than 16, 18 or 20: a flat 9 percent allowance.

    The fit ratios tf_fit_t and tf_fit_z are not set on this arm.
    """
    return _RIPPLE_FLAT_ALLOWANCE * b_tf_inboard_peak_symmetric


def _cicc_averaged_turn_geometry_from_turn_area(
    *,
    a_tf_turn,
    dx_tf_turn_general,
    dx_tf_turn_steel,
    dx_tf_turn_insulation,
    layer_ins,
    a_tf_wp_no_insulation,
    dia_tf_turn_coolant_channel,
    f_a_tf_turn_cable_space_extra_void,
):
    """Averaged cable-in-conduit turn geometry, common to all three arms (m, m2).

    PROCESS's degenerate-cable fallback is kept as upstream: it runs after the cooling fraction is computed, so a_tf_turn_cable_space_effective and f_a_tf_turn_cable_space_cooling use the uncorrected value while a_tf_turn_steel uses the corrected one.
    """
    dr_tf_turn = dx_tf_turn_general
    dx_tf_turn = dx_tf_turn_general

    dx_tf_turn_conduit_full_average = (
        -layer_ins + safe_sqrt(layer_ins**2 + 4.0 * a_tf_turn)
    ) / 2 - 2.0 * dx_tf_turn_insulation

    n_tf_coil_turns = a_tf_wp_no_insulation / a_tf_turn
    a_tf_turn_insulation = a_tf_turn - dx_tf_turn_conduit_full_average**2

    radius_tf_turn_cable_space_corners = dx_tf_turn_steel * 0.75
    dx_tf_turn_cable_space_average = (
        dx_tf_turn_conduit_full_average - 2.0 * dx_tf_turn_steel
    )

    a_tf_turn_cable_space_no_void = (
        dx_tf_turn_cable_space_average**2
        - (4.0 - jnp.pi) * radius_tf_turn_cable_space_corners**2
    )

    a_tf_turn_cable_space_effective = (
        a_tf_turn_cable_space_no_void
        - ((jnp.pi / 4.0) * dia_tf_turn_coolant_channel * dia_tf_turn_coolant_channel)
        - (a_tf_turn_cable_space_no_void * f_a_tf_turn_cable_space_extra_void)
    )
    f_a_tf_turn_cable_space_cooling = 1 - (
        a_tf_turn_cable_space_effective / a_tf_turn_cable_space_no_void
    )

    degenerate = (a_tf_turn_cable_space_no_void <= 0.0) & (
        dx_tf_turn_conduit_full_average >= 0.0
    )
    radius_tf_turn_cable_space_corners = jnp.where(
        degenerate, 0.0, radius_tf_turn_cable_space_corners
    )
    a_tf_turn_cable_space_no_void = jnp.where(
        degenerate,
        dx_tf_turn_cable_space_average**2,
        a_tf_turn_cable_space_no_void,
    )

    a_tf_turn_steel = dx_tf_turn_conduit_full_average**2 - a_tf_turn_cable_space_no_void

    return (
        a_tf_turn_cable_space_no_void,
        a_tf_turn_steel,
        a_tf_turn_insulation,
        n_tf_coil_turns,
        dx_tf_turn_general,
        dr_tf_turn,
        dx_tf_turn,
        dx_tf_turn_conduit_full_average,
        radius_tf_turn_cable_space_corners,
        dx_tf_turn_cable_space_average,
        a_tf_turn_cable_space_effective,
        f_a_tf_turn_cable_space_cooling,
    )


def cicc_averaged_turn_geometry_from_current_per_turn(
    j_tf_wp,
    c_tf_turn,
    dx_tf_turn_steel,
    dx_tf_turn_insulation,
    layer_ins,
    a_tf_wp_no_insulation,
    dia_tf_turn_coolant_channel,
    f_a_tf_turn_cable_space_extra_void,
):
    """Averaged turn geometry (m, m2) for a fixed turn size.

    c_tf_turn is an input on this arm and is not returned.
    """
    a_tf_turn = c_tf_turn / j_tf_wp
    dx_tf_turn_general = safe_sqrt(a_tf_turn)

    return _cicc_averaged_turn_geometry_from_turn_area(
        a_tf_turn=a_tf_turn,
        dx_tf_turn_general=dx_tf_turn_general,
        dx_tf_turn_steel=dx_tf_turn_steel,
        dx_tf_turn_insulation=dx_tf_turn_insulation,
        layer_ins=layer_ins,
        a_tf_wp_no_insulation=a_tf_wp_no_insulation,
        dia_tf_turn_coolant_channel=dia_tf_turn_coolant_channel,
        f_a_tf_turn_cable_space_extra_void=f_a_tf_turn_cable_space_extra_void,
    )


def cicc_integer_turn_geometry(
    dr_tf_wp_with_insulation,
    dx_tf_wp_insulation,
    dx_tf_wp_insertion_gap,
    n_tf_wp_layers,
    dx_tf_wp_toroidal_min,
    n_tf_wp_pancakes,
    c_tf_coil,
    dx_tf_turn_steel,
    dx_tf_turn_insulation,
    dia_tf_turn_coolant_channel,
    f_a_tf_turn_cable_space_extra_void,
):
    """Integer-turn cable-in-conduit geometry (m, m2) with integer turns.

    The turn is rectangular: the radial pitch is the winding-pack radial extent over n_tf_wp_layers, and the toroidal pitch is the minimum toroidal extent over n_tf_wp_pancakes.

    The degenerate-cable fallback is kept as upstream, with the same ordering as the averaged arm.

    c_tf_turn is c_tf_coil divided by the turn count n_tf_wp_layers * n_tf_wp_pancakes.
    """
    radius_tf_turn_cable_space_corners = dx_tf_turn_steel * 0.75

    dr_tf_turn = (
        dr_tf_wp_with_insulation - 2.0 * (dx_tf_wp_insulation + dx_tf_wp_insertion_gap)
    ) / n_tf_wp_layers
    dx_tf_turn = (
        dx_tf_wp_toroidal_min - 2.0 * (dx_tf_wp_insulation + dx_tf_wp_insertion_gap)
    ) / n_tf_wp_pancakes

    dx_tf_turn_general = safe_sqrt(dr_tf_turn * dx_tf_turn)

    n_tf_coil_turns = jnp.asarray(n_tf_wp_layers * n_tf_wp_pancakes, dtype=float)
    c_tf_turn = c_tf_coil / n_tf_coil_turns

    dr_tf_turn_conduit_full = dr_tf_turn - 2.0 * dx_tf_turn_insulation
    dx_tf_turn_conduit_full_toroidal = dx_tf_turn - 2.0 * dx_tf_turn_insulation
    dx_tf_turn_conduit_full_average = safe_sqrt(
        dr_tf_turn_conduit_full * dx_tf_turn_conduit_full_toroidal
    )

    dr_tf_turn_cable_space = dr_tf_turn_conduit_full - 2.0 * dx_tf_turn_steel
    dx_tf_turn_cable_space = dx_tf_turn_conduit_full_toroidal - 2.0 * dx_tf_turn_steel
    dx_tf_turn_cable_space_average = safe_sqrt(
        dr_tf_turn_cable_space * dx_tf_turn_cable_space
    )

    a_tf_turn_cable_space_no_void = (dr_tf_turn_cable_space * dx_tf_turn_cable_space) - (
        4.0 - jnp.pi
    ) * radius_tf_turn_cable_space_corners**2

    a_tf_turn_cable_space_effective = (
        a_tf_turn_cable_space_no_void
        - ((jnp.pi / 4.0) * dia_tf_turn_coolant_channel * dia_tf_turn_coolant_channel)
        - (a_tf_turn_cable_space_no_void * f_a_tf_turn_cable_space_extra_void)
    )
    f_a_tf_turn_cable_space_cooling = 1 - (
        a_tf_turn_cable_space_effective / a_tf_turn_cable_space_no_void
    )

    degenerate = (
        (a_tf_turn_cable_space_no_void <= 0.0)
        & (dr_tf_turn_cable_space >= 0.0)
        & (dx_tf_turn_cable_space >= 0.0)
    )
    radius_tf_turn_cable_space_corners = jnp.where(
        degenerate, 0.0, radius_tf_turn_cable_space_corners
    )
    a_tf_turn_cable_space_no_void = jnp.where(
        degenerate,
        dr_tf_turn_cable_space * dx_tf_turn_cable_space,
        a_tf_turn_cable_space_no_void,
    )

    a_tf_turn_steel = (
        dr_tf_turn_conduit_full * dx_tf_turn_conduit_full_toroidal
        - a_tf_turn_cable_space_no_void
    )
    a_tf_turn_insulation = (
        dr_tf_turn * dx_tf_turn - a_tf_turn_steel - a_tf_turn_cable_space_no_void
    )

    return (
        radius_tf_turn_cable_space_corners,
        dr_tf_turn,
        dx_tf_turn,
        a_tf_turn_cable_space_no_void,
        a_tf_turn_steel,
        a_tf_turn_insulation,
        c_tf_turn,
        n_tf_coil_turns,
        dr_tf_turn_conduit_full,
        dx_tf_turn_conduit_full_toroidal,
        dx_tf_turn_conduit_full_average,
        dr_tf_turn_cable_space,
        dx_tf_turn_cable_space,
        dx_tf_turn_cable_space_average,
        a_tf_turn_cable_space_effective,
        f_a_tf_turn_cable_space_cooling,
        dx_tf_turn_general,
    )


def tf_cicc_inboard_areas_and_fractions(
    n_tf_coil_turns,
    dia_tf_turn_coolant_channel,
    a_tf_turn_cable_space_no_void,
    f_a_tf_turn_cable_space_extra_void,
    a_tf_turn_insulation,
    a_tf_turn_steel,
    n_tf_coils,
    a_tf_inboard_total,
    a_tf_coil_inboard_case,
    a_tf_wp_ground_insulation,
):
    """Inboard winding-pack areas (m2) and steel/insulation fractions."""
    a_tf_wp_coolant_channels = (
        0.25 * n_tf_coil_turns * jnp.pi * dia_tf_turn_coolant_channel**2
    )

    a_tf_wp_conductor = (
        a_tf_turn_cable_space_no_void
        * n_tf_coil_turns
        * (1.0 - f_a_tf_turn_cable_space_extra_void)
        - a_tf_wp_coolant_channels
    )

    a_tf_wp_extra_void = (
        a_tf_turn_cable_space_no_void
        * n_tf_coil_turns
        * f_a_tf_turn_cable_space_extra_void
    )

    a_tf_coil_wp_turn_insulation = n_tf_coil_turns * a_tf_turn_insulation
    a_tf_wp_steel = n_tf_coil_turns * a_tf_turn_steel

    a_tf_coil_inboard_steel = a_tf_coil_inboard_case + a_tf_wp_steel
    f_a_tf_coil_inboard_steel = n_tf_coils * a_tf_coil_inboard_steel / a_tf_inboard_total

    a_tf_coil_inboard_insulation = (
        a_tf_coil_wp_turn_insulation + a_tf_wp_ground_insulation
    )
    f_a_tf_coil_inboard_insulation = (
        n_tf_coils * a_tf_coil_inboard_insulation / a_tf_inboard_total
    )

    return (
        a_tf_wp_coolant_channels,
        a_tf_wp_conductor,
        a_tf_wp_extra_void,
        a_tf_coil_wp_turn_insulation,
        a_tf_wp_steel,
        a_tf_coil_inboard_steel,
        f_a_tf_coil_inboard_steel,
        a_tf_coil_inboard_insulation,
        f_a_tf_coil_inboard_insulation,
    )


def calculate_a_tf_turn(c_tf_total, j_tf_wp, n_tf_coils, n_tf_coil_turns):
    """Cross-sectional area per turn (m2)."""
    return c_tf_total / (j_tf_wp * n_tf_coils * n_tf_coil_turns)


def superconducting_tf_coil_areas_and_masses_conventional(
    len_tf_coil,
    a_tf_wp_with_insulation,
    a_tf_wp_no_insulation,
    den_tf_wp_turn_insulation,
    z_tf_inside_half,
    dr_tf_inboard,
    den_tf_coil_case,
    a_tf_coil_inboard_case,
    a_tf_coil_outboard_case,
    n_tf_coil_turns,
    a_tf_turn_cable_space_no_void,
    f_a_tf_turn_cable_space_extra_void,
    f_a_tf_turn_cable_copper,
    a_tf_wp_coolant_channels,
    den_tf_sc_material,
    a_tf_turn_steel,
    den_steel,
    a_tf_coil_wp_turn_insulation,
    n_tf_coils,
):
    """Superconducting TF coil component masses (kg) and centrepost length cplen (m), conventional aspect ratio.

    The shared mass algebra lives in _superconducting_tf_coil_masses; the spherical-tokamak variant is superconducting_tf_coil_areas_and_masses_spherical_tokamak.

    den_tf_sc_material is the density (kg/m3) of the selected superconductor.
    """
    cplen = calculate_cplen(
        z_tf_inside_half=z_tf_inside_half, dr_tf_inboard=dr_tf_inboard
    )
    return _superconducting_tf_coil_masses(
        len_tf_coil=len_tf_coil,
        cplen=cplen,
        len_tf_coil_case_outboard=len_tf_coil - cplen,
        a_tf_wp_with_insulation=a_tf_wp_with_insulation,
        a_tf_wp_no_insulation=a_tf_wp_no_insulation,
        den_tf_wp_turn_insulation=den_tf_wp_turn_insulation,
        den_tf_coil_case=den_tf_coil_case,
        a_tf_coil_inboard_case=a_tf_coil_inboard_case,
        a_tf_coil_outboard_case=a_tf_coil_outboard_case,
        n_tf_coil_turns=n_tf_coil_turns,
        a_tf_turn_cable_space_no_void=a_tf_turn_cable_space_no_void,
        f_a_tf_turn_cable_space_extra_void=f_a_tf_turn_cable_space_extra_void,
        f_a_tf_turn_cable_copper=f_a_tf_turn_cable_copper,
        a_tf_wp_coolant_channels=a_tf_wp_coolant_channels,
        den_tf_sc_material=den_tf_sc_material,
        a_tf_turn_steel=a_tf_turn_steel,
        den_steel=den_steel,
        a_tf_coil_wp_turn_insulation=a_tf_coil_wp_turn_insulation,
        n_tf_coils=n_tf_coils,
    )


def superconducting_tf_coil_areas_and_masses_spherical_tokamak(
    len_tf_coil,
    a_tf_wp_with_insulation,
    a_tf_wp_no_insulation,
    den_tf_wp_turn_insulation,
    z_tf_inside_half,
    dr_tf_inboard,
    den_tf_coil_case,
    a_tf_coil_inboard_case,
    a_tf_coil_outboard_case,
    n_tf_coil_turns,
    a_tf_turn_cable_space_no_void,
    f_a_tf_turn_cable_space_extra_void,
    f_a_tf_turn_cable_copper,
    a_tf_wp_coolant_channels,
    den_tf_sc_material,
    a_tf_turn_steel,
    den_steel,
    a_tf_coil_wp_turn_insulation,
    n_tf_coils,
):
    """Superconducting TF coil masses (kg), split centrepost and outboard legs (spherical tokamak).

    Differs from the conventional arm in the outboard case length, which excludes the centrepost, and in the apportioning of the coil-set mass into whtcp and whttflgs by leg length. The apportioning denominator is cplen + len_tf_coil.

    Returns the conventional arm's values, then (whtcp, whttflgs): centrepost and outboard-leg mass (kg), for the whole coil set.
    """
    cplen = calculate_cplen(
        z_tf_inside_half=z_tf_inside_half, dr_tf_inboard=dr_tf_inboard
    )
    masses = _superconducting_tf_coil_masses(
        len_tf_coil=len_tf_coil,
        cplen=cplen,
        len_tf_coil_case_outboard=len_tf_coil,
        a_tf_wp_with_insulation=a_tf_wp_with_insulation,
        a_tf_wp_no_insulation=a_tf_wp_no_insulation,
        den_tf_wp_turn_insulation=den_tf_wp_turn_insulation,
        den_tf_coil_case=den_tf_coil_case,
        a_tf_coil_inboard_case=a_tf_coil_inboard_case,
        a_tf_coil_outboard_case=a_tf_coil_outboard_case,
        n_tf_coil_turns=n_tf_coil_turns,
        a_tf_turn_cable_space_no_void=a_tf_turn_cable_space_no_void,
        f_a_tf_turn_cable_space_extra_void=f_a_tf_turn_cable_space_extra_void,
        f_a_tf_turn_cable_copper=f_a_tf_turn_cable_copper,
        a_tf_wp_coolant_channels=a_tf_wp_coolant_channels,
        den_tf_sc_material=den_tf_sc_material,
        a_tf_turn_steel=a_tf_turn_steel,
        den_steel=den_steel,
        a_tf_coil_wp_turn_insulation=a_tf_coil_wp_turn_insulation,
        n_tf_coils=n_tf_coils,
    )

    m_tf_coils_total = masses[-1]

    tfleng_sph = cplen + len_tf_coil
    whtcp = m_tf_coils_total * (cplen / tfleng_sph)
    whttflgs = m_tf_coils_total * (len_tf_coil / tfleng_sph)

    return (*masses, whtcp, whttflgs)


def calculate_cplen(*, z_tf_inside_half, dr_tf_inboard):
    """Length of the vertical (inboard) TF segment (m)."""
    return (2.0 * z_tf_inside_half) + (2.0 * dr_tf_inboard)


def _superconducting_tf_coil_masses(
    *,
    len_tf_coil,
    cplen,
    len_tf_coil_case_outboard,
    a_tf_wp_with_insulation,
    a_tf_wp_no_insulation,
    den_tf_wp_turn_insulation,
    den_tf_coil_case,
    a_tf_coil_inboard_case,
    a_tf_coil_outboard_case,
    n_tf_coil_turns,
    a_tf_turn_cable_space_no_void,
    f_a_tf_turn_cable_space_extra_void,
    f_a_tf_turn_cable_copper,
    a_tf_wp_coolant_channels,
    den_tf_sc_material,
    a_tf_turn_steel,
    den_steel,
    a_tf_coil_wp_turn_insulation,
    n_tf_coils,
):
    """Superconducting TF coil masses (kg), common to the conventional and spherical-tokamak variants.

    See superconducting_tf_coil_areas_and_masses_conventional for the outputs.

    Parameters
    ----------
    cplen :
        Centrepost length (m).
    len_tf_coil_case_outboard :
        Outboard length used in the 2.2-factor case mass (m).
    """
    m_tf_coil_wp_insulation = (
        len_tf_coil
        * (a_tf_wp_with_insulation - a_tf_wp_no_insulation)
        * den_tf_wp_turn_insulation
    )

    # The 2.2 factor is an empirical fit to the ITER-FDR 450 t case mass.
    m_tf_coil_case = (
        2.2
        * den_tf_coil_case
        * (
            cplen * a_tf_coil_inboard_case
            + len_tf_coil_case_outboard * a_tf_coil_outboard_case
        )
    )

    m_tf_coil_superconductor = (
        len_tf_coil
        * n_tf_coil_turns
        * a_tf_turn_cable_space_no_void
        * (1.0 - f_a_tf_turn_cable_space_extra_void)
        * (1.0 - f_a_tf_turn_cable_copper)
        - len_tf_coil * a_tf_wp_coolant_channels
    ) * den_tf_sc_material

    m_tf_coil_copper = jnp.maximum(
        0.0,
        (
            len_tf_coil
            * n_tf_coil_turns
            * a_tf_turn_cable_space_no_void
            * (1.0 - f_a_tf_turn_cable_space_extra_void)
            * f_a_tf_turn_cable_copper
            - len_tf_coil * a_tf_wp_coolant_channels
        )
        * constants.DEN_COPPER,
    )

    m_tf_wp_steel_conduit = len_tf_coil * n_tf_coil_turns * a_tf_turn_steel * den_steel

    m_tf_coil_wp_turn_insulation = (
        len_tf_coil * a_tf_coil_wp_turn_insulation * den_tf_wp_turn_insulation
    )

    m_tf_coil_conductor = (
        m_tf_coil_superconductor
        + m_tf_coil_copper
        + m_tf_wp_steel_conduit
        + m_tf_coil_wp_turn_insulation
    )

    m_tf_coil = m_tf_coil_case + m_tf_coil_conductor + m_tf_coil_wp_insulation
    m_tf_coils_total = m_tf_coil * n_tf_coils

    return (
        m_tf_coil_wp_insulation,
        cplen,
        m_tf_coil_case,
        m_tf_coil_superconductor,
        m_tf_coil_copper,
        m_tf_wp_steel_conduit,
        m_tf_coil_wp_turn_insulation,
        m_tf_coil_conductor,
        m_tf_coil,
        m_tf_coils_total,
    )


def _safe_arcsin(x):
    """jnp.arcsin(x) with a finite derivative at x == +-1.

    arcsin' is infinite at the edge, which the itoh_lambda_term arguments reach exactly. Both where arms are substituted so the untaken arm leaks no NaN into the tangent.
    """
    at_edge = jnp.abs(x) == 1.0
    return jnp.where(
        at_edge,
        jnp.sign(x) * (jnp.pi / 2.0),
        jnp.arcsin(jnp.where(at_edge, 0.0, x)),
    )


def itoh_lambda_term(*, tau, omega):
    """Itoh appendix-A lambda integral, with the arcsin or log branch chosen by p = 1 - omega**2.

    Both branches divide by sqrt(|p|). Guards: at |tau| == 1, p * (1 - tau**2) is identically zero, so safe_sqrt is used; and (1 + omega * tau) / (tau + omega) is identically +-1, so _safe_arcsin is used. Without them the derivative is nan.
    """
    p = 1.0 - omega**2.0
    negative = p < 0.0
    scale = 1.0 / jnp.sqrt(jnp.abs(p))

    arcsin_argument = jnp.where(negative, (1.0 + omega * tau) / (tau + omega), 0.0)
    radicand = jnp.where(negative, 0.0, p * (1.0 - tau**2.0))
    log_argument = jnp.where(
        negative,
        1.0,
        (2.0 * (1.0 + tau * omega - safe_sqrt(radicand))) / (tau + omega),
    )
    return scale * jnp.where(
        negative, _safe_arcsin(arcsin_argument), jnp.log(log_argument)
    )


def itoh_theta_factor_integral(*, ro_vv, ri_vv, rm_vv, h_vv, theta1_vv):
    """Theta factor of Itoh et al. Eq 4 (-).

    theta1_vv is in radians here; vv_stress_on_quench converts before calling this, and does not convert before calling itoh_inductance_factor, which divides by 90.
    """
    theta2 = jnp.pi / 2.0 + theta1_vv
    a = (ro_vv - ri_vv) / 2.0
    rbar = (ro_vv + ri_vv) / 2.0
    delta = (rbar - rm_vv) / a
    kappa = h_vv / a
    iota = (1.0 + delta) / kappa

    denom = jnp.cos(theta1_vv) + jnp.sin(theta1_vv) - 1.0

    r1 = h_vv * ((jnp.cos(theta1_vv) + iota * (jnp.sin(theta1_vv) - 1.0)) / denom)
    r2 = h_vv * ((jnp.cos(theta1_vv) - 1.0 + iota * jnp.sin(theta1_vv)) / denom)
    r3 = h_vv * (1 - delta) / kappa

    rc1 = (h_vv / kappa) * ((rbar / a) + 1.0) - r1
    rc2 = rc1 + (r1 - r2) * jnp.cos(theta1_vv)
    rc3 = rc2
    zc2 = (r1 - r2) * jnp.sin(theta1_vv)
    zc3 = zc2 + r2 - r3

    tau_upper = jnp.stack([
        jnp.cos(theta1_vv),
        jnp.cos(theta1_vv + theta2),
        jnp.asarray(-1.0),
    ])
    tau_lower = jnp.stack([
        jnp.asarray(1.0),
        jnp.cos(theta1_vv),
        jnp.cos(theta1_vv + theta2),
    ])
    omega = jnp.stack([rc1 / r1, rc2 / r2, rc3 / r3])

    # Up-down symmetry is assumed: Zc6 = -Zc3.
    chi1 = (zc3 + jnp.abs(-zc3)) / ri_vv
    chi2 = jnp.sum(
        jnp.abs(
            itoh_lambda_term(tau=tau_lower, omega=omega)
            - itoh_lambda_term(tau=tau_upper, omega=omega)
        )
    )
    return (chi1 + 2.0 * chi2) / (2.0 * jnp.pi)


def itoh_inductance_factor(*, h, ri, ro, rm, theta1):
    """Surrogate-2 inductance factor (-).

    theta1 is in degrees: the body divides it by 90.
    """
    major_radius = (ro + ri) / 2.0
    minor_radius = (ro - ri) / 2.0

    aspect_ratio = major_radius / minor_radius
    triangularity = (major_radius - rm) / minor_radius
    elongation = h / minor_radius

    return (
        4.933
        + 0.03728 * elongation
        + 0.06980 * triangularity
        - 3.551 * aspect_ratio
        + 0.7629 * aspect_ratio**2
        - 0.06298 * (theta1 / 90)
    )


def vv_stress_on_quench(
    *,
    h_coil,
    ri_coil,
    ro_coil,
    rm_coil,
    ccl_length_coil,
    theta1_coil,
    h_vv,
    ri_vv,
    ro_vv,
    rm_vv,
    theta1_vv,
    n_tf_coils,
    n_tf_coil_turns,
    s_rp,
    s_cc,
    taud,
    i_op,
    d_vv,
):
    """Tresca stress on the vacuum vessel during a TF quench (Pa)."""
    theta1_vv_rad = jnp.pi * (theta1_vv / 180.0)

    theta_vv = itoh_theta_factor_integral(
        ro_vv=ro_vv, ri_vv=ri_vv, rm_vv=rm_vv, h_vv=h_vv, theta1_vv=theta1_vv_rad
    )
    plr_coil = ((0.5 * ccl_length_coil) / (n_tf_coils * (s_cc + s_rp))) * 1e-6
    plr_vv = ((0.84 / d_vv) * theta_vv) * 1e-6

    coil_structure_self_inductance = (
        (constants.RMU0 / jnp.pi)
        * h_coil
        * itoh_inductance_factor(
            h=h_coil, ri=ri_coil, ro=ro_coil, rm=rm_coil, theta1=theta1_coil
        )
    )
    vv_self_inductance = (
        (constants.RMU0 / jnp.pi)
        * h_vv
        * itoh_inductance_factor(h=h_vv, ri=ri_vv, ro=ro_vv, rm=rm_vv, theta1=theta1_vv)
    )

    lambda0 = 1 / taud
    lambda1 = plr_coil / coil_structure_self_inductance
    lambda2 = plr_vv / vv_self_inductance

    tmaxforce = jnp.log((lambda0 + lambda1) / (2 * lambda0)) / (lambda1 - lambda0)

    i0 = i_op * jnp.exp(-lambda0 * tmaxforce)
    i1 = (
        lambda0
        * n_tf_coils
        * n_tf_coil_turns
        * i_op
        * (
            (jnp.exp(-lambda1 * tmaxforce) - jnp.exp(-lambda0 * tmaxforce))
            / (lambda0 - lambda1)
        )
    )
    i2 = (lambda1 / lambda2) * i1

    a_vv = (ro_vv + ri_vv) / (ro_vv - ri_vv)
    b_vvi = (constants.RMU0 * (n_tf_coils * n_tf_coil_turns * i0 + i1 + (i2 / 2))) / (
        2 * jnp.pi * ri_vv
    )
    j_vvi = i2 / (2 * jnp.pi * d_vv * ri_vv)

    zeta = 1 + ((a_vv - 1) * jnp.log((a_vv + 1) / (a_vv - 1)) / (2 * a_vv))

    return zeta * b_vvi * j_vvi * ri_vv


def vv_stress_quench_from_build(
    *,
    z_tf_inside_half,
    dr_tf_inboard,
    r_tf_inboard_mid,
    r_tf_outboard_mid,
    r_tf_inboard_out,
    tfa_first_arc,
    z_plasma_xpoint_upper,
    dz_xpoint_divertor,
    dz_divertor,
    dz_shld_upper,
    dz_vv_upper,
    r_vv_inboard_out,
    dr_vv_outboard,
    dr_tf_outboard,
    dr_tf_shld_gap,
    dr_shld_thermal_outboard,
    dr_shld_vv_gap_outboard,
    len_tf_coil,
    theta1_coil,
    theta1_vv,
    n_tf_coils,
    n_tf_coil_turns,
    a_tf_coil_inboard_steel,
    a_tf_plasma_case,
    a_tf_coil_nose_case,
    dx_tf_side_case_average,
    t_tf_superconductor_quench,
    c_tf_coil,
    dr_vv_shells,
):
    """Vacuum vessel quench stress (Pa) from the build fields.

    The geometry prologue for vv_stress_on_quench. s_rp is clipped at zero, and i_op is c_tf_coil / n_tf_coil_turns, both as upstream.

    tfa_first_arc is the first arc radius of the D-shaped coil (m).
    """
    h_coil = z_tf_inside_half + (dr_tf_inboard / 2)
    ri_coil = r_tf_inboard_mid
    ro_coil = r_tf_outboard_mid
    rm_coil = r_tf_inboard_out + tfa_first_arc

    h_vv = (
        z_plasma_xpoint_upper
        + dz_xpoint_divertor
        + dz_divertor
        + dz_shld_upper
        + (dz_vv_upper / 2)
    )
    ri_vv = r_vv_inboard_out - (dr_vv_outboard / 2)
    ro_vv = (
        r_tf_outboard_mid
        - (dr_tf_outboard / 2)
        - dr_tf_shld_gap
        - dr_shld_thermal_outboard
        - dr_shld_vv_gap_outboard
        - (dr_vv_outboard / 2)
    )

    tf_vv_frac = r_tf_inboard_out / r_vv_inboard_out
    rm_vv = r_vv_inboard_out + (tfa_first_arc * tf_vv_frac)

    return vv_stress_on_quench(
        h_coil=h_coil,
        ri_coil=ri_coil,
        ro_coil=ro_coil,
        rm_coil=rm_coil,
        ccl_length_coil=len_tf_coil,
        theta1_coil=theta1_coil,
        h_vv=h_vv,
        ri_vv=ri_vv,
        ro_vv=ro_vv,
        rm_vv=rm_vv,
        theta1_vv=theta1_vv,
        n_tf_coils=n_tf_coils,
        n_tf_coil_turns=n_tf_coil_turns,
        s_rp=jnp.clip(a_tf_coil_inboard_steel, 0.0, None),
        s_cc=a_tf_plasma_case + a_tf_coil_nose_case + 2.0 * dx_tf_side_case_average,
        taud=t_tf_superconductor_quench,
        i_op=c_tf_coil / n_tf_coil_turns,
        d_vv=dr_vv_shells,
    )


_STRAIN_LIMIT = 0.5e-2
"""Strain limit of the Nb3Sn critical-surface fits' region of applicability. Beyond it
the strain is clamped to `sign(strain) * 0.5e-2`."""


def clip_nb3sn_strain(strain):
    """Strain clipped to plus or minus 0.5e-2 outside the fit range; unchanged inside."""
    return jnp.where(
        jnp.abs(strain) > _STRAIN_LIMIT, jnp.sign(strain) * _STRAIN_LIMIT, strain
    )


def cicc_superconductor_properties(
    *,
    j_superconductor_critical,
    a_tf_turn_cable_space_effective,
    a_tf_turn,
    f_a_tf_turn_cable_copper,
    c_tf_turn,
):
    """Shared tail of the cable-in-conduit superconductor properties.

    Returns (j_tf_wp_critical, j_crit_str_tf, f_c_tf_turn_operating_critical, j_tf_coil_turn, j_superconductor, c_turn_cables_critical).

    A non-positive f_c_tf_turn_operating_critical is not flagged.
    """
    j_cables_critical = j_superconductor_critical * (1.0 - f_a_tf_turn_cable_copper)

    c_turn_cables_critical = j_cables_critical * a_tf_turn_cable_space_effective

    j_crit_str_tf = j_superconductor_critical * (1.0 - f_a_tf_turn_cable_copper)

    j_tf_wp_critical = c_turn_cables_critical / a_tf_turn

    f_c_tf_turn_operating_critical = c_tf_turn / c_turn_cables_critical

    j_tf_coil_turn = c_tf_turn / a_tf_turn

    j_superconductor = f_c_tf_turn_operating_critical * j_superconductor_critical

    return (
        j_tf_wp_critical,
        j_crit_str_tf,
        f_c_tf_turn_operating_critical,
        j_tf_coil_turn,
        j_superconductor,
        c_turn_cables_critical,
    )


def cicc_superconductor_properties_itersc(
    a_tf_turn_cable_space_effective,
    a_tf_turn,
    b_tf_inboard_peak,
    f_a_tf_turn_cable_copper,
    c_tf_turn,
    strain,
    temp_tf_coolant_peak_field,
    b_c20max,
    temp_c0max,
):
    """Superconductor properties for the ITER-Nb3Sn fit, and for user-defined Nb3Sn with its own (bc20m, tc0m).

    Returns the cable-in-conduit properties, then (b_c20max, temp_c0max): the two critical-surface constants.
    """
    j_superconductor_critical, _, _ = itersc(
        temp_conductor=temp_tf_coolant_peak_field,
        b_conductor=b_tf_inboard_peak,
        strain=clip_nb3sn_strain(strain),
        b_c20max=b_c20max,
        temp_c0max=temp_c0max,
    )
    return (
        *cicc_superconductor_properties(
            j_superconductor_critical=j_superconductor_critical,
            a_tf_turn_cable_space_effective=a_tf_turn_cable_space_effective,
            a_tf_turn=a_tf_turn,
            f_a_tf_turn_cable_copper=f_a_tf_turn_cable_copper,
            c_tf_turn=c_tf_turn,
        ),
        j_superconductor_critical,
        b_c20max,
        temp_c0max,
    )


def cicc_superconductor_properties_wst_nb3sn(
    a_tf_turn_cable_space_effective,
    a_tf_turn,
    b_tf_inboard_peak,
    f_a_tf_turn_cable_copper,
    c_tf_turn,
    strain,
    temp_tf_coolant_peak_field,
):
    """Superconductor properties for the WST-Nb3Sn fit."""
    b_c20max = 32.97
    temp_c0max = 16.06
    j_superconductor_critical, _, _ = western_superconducting_nb3sn(
        temp_conductor=temp_tf_coolant_peak_field,
        b_conductor=b_tf_inboard_peak,
        strain=clip_nb3sn_strain(strain),
        b_c20max=b_c20max,
        temp_c0max=temp_c0max,
    )
    return (
        *cicc_superconductor_properties(
            j_superconductor_critical=j_superconductor_critical,
            a_tf_turn_cable_space_effective=a_tf_turn_cable_space_effective,
            a_tf_turn=a_tf_turn,
            f_a_tf_turn_cable_copper=f_a_tf_turn_cable_copper,
            c_tf_turn=c_tf_turn,
        ),
        j_superconductor_critical,
        b_c20max,
        temp_c0max,
    )


def cicc_superconductor_properties_lubell_nbti(
    a_tf_turn_cable_space_effective,
    a_tf_turn,
    b_tf_inboard_peak,
    f_a_tf_turn_cable_copper,
    c_tf_turn,
    temp_tf_coolant_peak_field,
):
    """Superconductor properties for the old Lubell NbTi fit. The fit takes no strain."""
    b_c20max = 15.0
    temp_c0max = 9.3
    c0 = 1.0e10
    j_superconductor_critical, _ = jcrit_nbti(
        temp_conductor=temp_tf_coolant_peak_field,
        b_conductor=b_tf_inboard_peak,
        c0=c0,
        b_c20max=b_c20max,
        temp_c0max=temp_c0max,
    )
    return (
        *cicc_superconductor_properties(
            j_superconductor_critical=j_superconductor_critical,
            a_tf_turn_cable_space_effective=a_tf_turn_cable_space_effective,
            a_tf_turn=a_tf_turn,
            f_a_tf_turn_cable_copper=f_a_tf_turn_cable_copper,
            c_tf_turn=c_tf_turn,
        ),
        j_superconductor_critical,
        b_c20max,
        temp_c0max,
    )


def cicc_superconductor_properties_durham_nbti(
    a_tf_turn_cable_space_effective,
    a_tf_turn,
    b_tf_inboard_peak,
    f_a_tf_turn_cable_copper,
    c_tf_turn,
    strain,
    temp_tf_coolant_peak_field,
    b_crit_upper_nbti,
    t_crit_nbti,
):
    """Superconductor properties for the Durham Ginzburg-Landau NbTi fit.

    The strain is not clipped on this arm, as upstream.
    """
    j_superconductor_critical, _, _ = gl_nbti(
        temp_conductor=temp_tf_coolant_peak_field,
        b_conductor=b_tf_inboard_peak,
        strain=strain,
        b_c20max=b_crit_upper_nbti,
        t_c0=t_crit_nbti,
    )
    return (
        *cicc_superconductor_properties(
            j_superconductor_critical=j_superconductor_critical,
            a_tf_turn_cable_space_effective=a_tf_turn_cable_space_effective,
            a_tf_turn=a_tf_turn,
            f_a_tf_turn_cable_copper=f_a_tf_turn_cable_copper,
            c_tf_turn=c_tf_turn,
        ),
        j_superconductor_critical,
        b_crit_upper_nbti,
        t_crit_nbti,
    )


def tf_current_sharing_start_iter_nb3sn(
    j_tf_superconductor,
    b_tf_inboard_peak_with_ripple,
    str_wp,
    b_tf_superconductor_critical_zero_temp_strain,
    temp_tf_superconductor_critical_zero_field_strain,
    tftmp,
):
    """Where the current-sharing temperature's root find starts (K), ITER-Nb3Sn fit (also user-defined Nb3Sn)."""
    j_critical, _, temp_critical = itersc(
        tftmp,
        b_tf_inboard_peak_with_ripple,
        str_wp,
        b_tf_superconductor_critical_zero_temp_strain,
        temp_tf_superconductor_critical_zero_field_strain,
    )
    return current_sharing_temperature_start(tftmp, j_tf_superconductor, j_critical, temp_critical)


def tf_current_sharing_residual_iter_nb3sn(
    temp_tf_current_sharing,
    j_tf_superconductor,
    b_tf_inboard_peak_with_ripple,
    str_wp,
    b_tf_superconductor_critical_zero_temp_strain,
    temp_tf_superconductor_critical_zero_field_strain,
):
    """`j_critical(T) / j_operating - 1`, zero at the current-sharing temperature, ITER-Nb3Sn fit (also user-defined Nb3Sn).

    The strain is not clipped here, unlike in cicc_superconductor_properties_itersc, so the two evaluate the fit at different strains when |strain| > 0.5e-2. This is upstream behaviour, kept.
    """
    j_critical, _, _ = itersc(
        temp_tf_current_sharing,
        b_tf_inboard_peak_with_ripple,
        str_wp,
        b_tf_superconductor_critical_zero_temp_strain,
        temp_tf_superconductor_critical_zero_field_strain,
    )
    return j_critical / j_tf_superconductor - 1.0


def tf_current_sharing_start_wst_nb3sn(
    j_tf_superconductor,
    b_tf_inboard_peak_with_ripple,
    str_wp,
    b_tf_superconductor_critical_zero_temp_strain,
    temp_tf_superconductor_critical_zero_field_strain,
    tftmp,
):
    """Where the current-sharing temperature's root find starts (K), WST-Nb3Sn fit."""
    j_critical, _, temp_critical = western_superconducting_nb3sn(
        tftmp,
        b_tf_inboard_peak_with_ripple,
        str_wp,
        b_tf_superconductor_critical_zero_temp_strain,
        temp_tf_superconductor_critical_zero_field_strain,
    )
    return current_sharing_temperature_start(tftmp, j_tf_superconductor, j_critical, temp_critical)


def tf_current_sharing_residual_wst_nb3sn(
    temp_tf_current_sharing,
    j_tf_superconductor,
    b_tf_inboard_peak_with_ripple,
    str_wp,
    b_tf_superconductor_critical_zero_temp_strain,
    temp_tf_superconductor_critical_zero_field_strain,
):
    """`j_critical(T) / j_operating - 1`, zero at the current-sharing temperature, WST-Nb3Sn fit."""
    j_critical, _, _ = western_superconducting_nb3sn(
        temp_tf_current_sharing,
        b_tf_inboard_peak_with_ripple,
        str_wp,
        b_tf_superconductor_critical_zero_temp_strain,
        temp_tf_superconductor_critical_zero_field_strain,
    )
    return j_critical / j_tf_superconductor - 1.0


_LUBELL_NBTI_C0 = 1.0e10
"""Lubell scaling constant of the margin (A/m^2)."""


def tf_current_sharing_start_lubell_nbti(
    j_tf_superconductor,
    b_tf_inboard_peak_with_ripple,
    b_tf_superconductor_critical_zero_temp_strain,
    temp_tf_superconductor_critical_zero_field_strain,
    tftmp,
):
    """Where the current-sharing temperature's root find starts (K), old Lubell NbTi fit."""
    j_critical, temp_critical = jcrit_nbti(
        tftmp,
        b_tf_inboard_peak_with_ripple,
        _LUBELL_NBTI_C0,
        b_tf_superconductor_critical_zero_temp_strain,
        temp_tf_superconductor_critical_zero_field_strain,
    )
    return current_sharing_temperature_start(tftmp, j_tf_superconductor, j_critical, temp_critical)


def tf_current_sharing_residual_lubell_nbti(
    temp_tf_current_sharing,
    j_tf_superconductor,
    b_tf_inboard_peak_with_ripple,
    b_tf_superconductor_critical_zero_temp_strain,
    temp_tf_superconductor_critical_zero_field_strain,
):
    """`j_critical(T) / j_operating - 1`, zero at the current-sharing temperature, old Lubell NbTi fit. It takes no strain."""
    j_critical, _ = jcrit_nbti(
        temp_tf_current_sharing,
        b_tf_inboard_peak_with_ripple,
        _LUBELL_NBTI_C0,
        b_tf_superconductor_critical_zero_temp_strain,
        temp_tf_superconductor_critical_zero_field_strain,
    )
    return j_critical / j_tf_superconductor - 1.0


def tf_temperature_margin(temp_tf_current_sharing, tftmp):
    """Temperature margin (K), written to both temp_tf_superconductor_margin and temp_margin."""
    margin = temp_tf_current_sharing - tftmp
    return margin, margin


def calculate_vv_stress_on_quench(
    z_tf_inside_half,
    dr_tf_inboard,
    r_tf_inboard_mid,
    r_tf_outboard_mid,
    r_tf_inboard_out,
    tfa,
    z_plasma_xpoint_upper,
    dz_xpoint_divertor,
    dz_divertor,
    dz_shld_upper,
    dz_vv_upper,
    r_vv_inboard_out,
    dr_vv_outboard,
    dr_tf_outboard,
    dr_tf_shld_gap,
    dr_shld_thermal_outboard,
    dr_shld_vv_gap_outboard,
    len_tf_coil,
    theta1_coil,
    theta1_vv,
    n_tf_coils,
    n_tf_coil_turns,
    a_tf_coil_inboard_steel,
    a_tf_plasma_case,
    a_tf_coil_nose_case,
    dx_tf_side_case_average,
    t_tf_superconductor_quench,
    c_tf_coil,
    dr_vv_shells,
):
    """Vacuum vessel quench stress (Pa) on the whole tfa vector; tfa[0] is the first arc."""
    return vv_stress_quench_from_build(
        z_tf_inside_half=z_tf_inside_half,
        dr_tf_inboard=dr_tf_inboard,
        r_tf_inboard_mid=r_tf_inboard_mid,
        r_tf_outboard_mid=r_tf_outboard_mid,
        r_tf_inboard_out=r_tf_inboard_out,
        tfa_first_arc=tfa[0],
        z_plasma_xpoint_upper=z_plasma_xpoint_upper,
        dz_xpoint_divertor=dz_xpoint_divertor,
        dz_divertor=dz_divertor,
        dz_shld_upper=dz_shld_upper,
        dz_vv_upper=dz_vv_upper,
        r_vv_inboard_out=r_vv_inboard_out,
        dr_vv_outboard=dr_vv_outboard,
        dr_tf_outboard=dr_tf_outboard,
        dr_tf_shld_gap=dr_tf_shld_gap,
        dr_shld_thermal_outboard=dr_shld_thermal_outboard,
        dr_shld_vv_gap_outboard=dr_shld_vv_gap_outboard,
        len_tf_coil=len_tf_coil,
        theta1_coil=theta1_coil,
        theta1_vv=theta1_vv,
        n_tf_coils=n_tf_coils,
        n_tf_coil_turns=n_tf_coil_turns,
        a_tf_coil_inboard_steel=a_tf_coil_inboard_steel,
        a_tf_plasma_case=a_tf_plasma_case,
        a_tf_coil_nose_case=a_tf_coil_nose_case,
        dx_tf_side_case_average=dx_tf_side_case_average,
        t_tf_superconductor_quench=t_tf_superconductor_quench,
        c_tf_coil=c_tf_coil,
        dr_vv_shells=dr_vv_shells,
    )


_CICC_REFUSED = {
    2: "Bi-2212: PROCESS's own branch raises `UnboundLocalError` (`bc20m`/`tc0m` never "
    "assigned), so there is nothing to port",
}


_MARGIN_REFUSED = {
    2: "Bi-2212: PROCESS returns 0.0 and leaves `.tfcoil.temp_margin` unwritten, "
    "unreachable because the properties arm raises first",
    6: "CROCO_REBCO: PROCESS raises `Unknown superconductor type` (superconducting.py:"
    "1290-1292)",
    7: "Durham NbTi: PROCESS's secant search leaves the reals (a complex margin, or a "
    "`TypeError`), so there is no real answer to agree with",
}

