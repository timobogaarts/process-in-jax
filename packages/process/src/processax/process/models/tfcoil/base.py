"""Geometry, current and inductance functions for the TF coil base layer."""

import jax
import jax.numpy as jnp

from processax.process.models import constants

N_TF_INDUCTANCE_INTERVALS = 100
"""Quadrature intervals for the TF coil self-inductance.

A quadrature resolution, not a model choice, so it stays a module constant.
"""


F_STRAIGHT_TF_INBOARD = 0.6
"""Fraction of the inboard TF half-height that is straight."""


def circumference(aaa, bbb):
    """Ramanujan approximation to the circumference of an ellipse (m).

    Parameters
    ----------
    aaa, bbb :
        Semi-axes of the ellipse (m).
    """
    hh = (aaa - bbb) ** 2 / (aaa + bbb) ** 2
    return jnp.pi * (aaa + bbb) * (1.0 + (3.0 * hh) / (10.0 + jnp.sqrt(4.0 - 3.0 * hh)))


def calculate_tf_global_geometry(
    *,
    n_tf_coils,
    r_tf_inboard_out,
    r_tf_inboard_in,
    r_tf_outboard_mid,
    dr_tf_outboard,
    a_tf_inboard_total,
):
    """Nine outputs of tf_global_geometry shared by the front-case variants.

    `a_tf_inboard_total` is an argument: the front-case variant supplies it.
    """
    rad_tf_coil_inboard_toroidal_half = jnp.pi / n_tf_coils
    tan_theta_coil = jnp.tan(rad_tf_coil_inboard_toroidal_half)

    dx_tf_inboard_out_toroidal = (
        2.0 * r_tf_inboard_out * jnp.sin(rad_tf_coil_inboard_toroidal_half)
    )

    r_tf_outboard_in = r_tf_outboard_mid - (dr_tf_outboard * 0.5)
    r_tf_outboard_out = r_tf_outboard_mid + (dr_tf_outboard * 0.5)

    a_tf_leg_outboard = dx_tf_inboard_out_toroidal * dr_tf_outboard

    dr_tf_full_midplane = r_tf_outboard_out - r_tf_inboard_in
    dr_tf_internal_midplane = r_tf_outboard_in - r_tf_inboard_out

    return (
        rad_tf_coil_inboard_toroidal_half,
        tan_theta_coil,
        a_tf_inboard_total,
        r_tf_outboard_in,
        r_tf_outboard_out,
        dx_tf_inboard_out_toroidal,
        a_tf_leg_outboard,
        dr_tf_full_midplane,
        dr_tf_internal_midplane,
    )


def a_tf_inboard_total_circular_case(*, r_tf_inboard_out, r_tf_inboard_in):
    """Total inboard-leg cross-section (m2) for the circular front case."""
    return jnp.pi * (r_tf_inboard_out**2 - r_tf_inboard_in**2)


def a_tf_inboard_total_straight_case(*, n_tf_coils, r_tf_inboard_out, r_tf_inboard_in):
    """Total inboard-leg cross-section (m2) for the straight front case."""
    rad_tf_coil_inboard_toroidal_half = jnp.pi / n_tf_coils
    return (
        n_tf_coils
        * jnp.sin(rad_tf_coil_inboard_toroidal_half)
        * jnp.cos(rad_tf_coil_inboard_toroidal_half)
        * r_tf_inboard_out**2
        - jnp.pi * r_tf_inboard_in**2
    )


def calculate_tf_global_geometry_circular_case(
    n_tf_coils,
    r_tf_inboard_out,
    r_tf_inboard_in,
    r_tf_outboard_mid,
    dr_tf_outboard,
):
    """Nine shared outputs of tf_global_geometry, circular front case."""
    return calculate_tf_global_geometry(
        n_tf_coils=n_tf_coils,
        r_tf_inboard_out=r_tf_inboard_out,
        r_tf_inboard_in=r_tf_inboard_in,
        r_tf_outboard_mid=r_tf_outboard_mid,
        dr_tf_outboard=dr_tf_outboard,
        a_tf_inboard_total=a_tf_inboard_total_circular_case(
            r_tf_inboard_out=r_tf_inboard_out, r_tf_inboard_in=r_tf_inboard_in
        ),
    )


def calculate_tf_global_geometry_straight_case(
    n_tf_coils,
    r_tf_inboard_out,
    r_tf_inboard_in,
    r_tf_outboard_mid,
    dr_tf_outboard,
):
    """Nine shared outputs of tf_global_geometry, straight front case."""
    return calculate_tf_global_geometry(
        n_tf_coils=n_tf_coils,
        r_tf_inboard_out=r_tf_inboard_out,
        r_tf_inboard_in=r_tf_inboard_in,
        r_tf_outboard_mid=r_tf_outboard_mid,
        dr_tf_outboard=dr_tf_outboard,
        a_tf_inboard_total=a_tf_inboard_total_straight_case(
            n_tf_coils=n_tf_coils,
            r_tf_inboard_out=r_tf_inboard_out,
            r_tf_inboard_in=r_tf_inboard_in,
        ),
    )


def dr_tf_plasma_case_minimum(*, r_tf_inboard_in, dr_tf_inboard, n_tf_coils):
    """Minimum thickness of the plasma-facing case (m).

    Enough radial room that the winding pack does not clip the case edges.
    """
    return (r_tf_inboard_in + dr_tf_inboard) * (1.0 - jnp.cos(jnp.pi / n_tf_coils))


def dr_tf_plasma_case_from_input(
    dr_tf_plasma_case, r_tf_inboard_in, dr_tf_inboard, n_tf_coils
):
    """Plasma-facing case thickness (m) taken from the input, with a lower clamp."""
    return jnp.maximum(
        dr_tf_plasma_case,
        dr_tf_plasma_case_minimum(
            r_tf_inboard_in=r_tf_inboard_in,
            dr_tf_inboard=dr_tf_inboard,
            n_tf_coils=n_tf_coils,
        ),
    )


def dr_tf_plasma_case_from_fraction(
    f_dr_tf_plasma_case, dr_tf_inboard, r_tf_inboard_in, n_tf_coils
):
    """Plasma-facing case thickness (m) as a fraction of the inboard thickness, with a lower clamp."""
    return jnp.maximum(
        f_dr_tf_plasma_case * dr_tf_inboard,
        dr_tf_plasma_case_minimum(
            r_tf_inboard_in=r_tf_inboard_in,
            dr_tf_inboard=dr_tf_inboard,
            n_tf_coils=n_tf_coils,
        ),
    )


def dx_tf_side_case_min_from_fraction(
    casths_fraction, r_tf_inboard_in, dr_tf_nose_case, n_tf_coils
):
    """Minimum sidewall thickness (m) as a fraction of the inboard leg."""
    return (
        casths_fraction
        * (r_tf_inboard_in + dr_tf_nose_case)
        * jnp.tan(jnp.pi / n_tf_coils)
    )


def calculate_r_b_tf_inboard_peak(
    r_tf_inboard_out,
    dr_tf_plasma_case,
    dx_tf_wp_insulation,
    dx_tf_wp_insertion_gap,
):
    """Radius (m) at which the peak inboard toroidal field occurs."""
    return (
        r_tf_inboard_out
        - dr_tf_plasma_case
        - dx_tf_wp_insulation
        - dx_tf_wp_insertion_gap
    )


def tf_current(
    n_tf_coils,
    b_plasma_toroidal_on_axis,
    rmajor,
    r_b_tf_inboard_peak,
    a_tf_inboard_total,
):
    """Peak inboard field (T) and the TF current (A) that produces it.

    Returns (b_tf_inboard_peak_symmetric, c_tf_total, c_tf_coil, j_tf_coil_full_area).
    """
    b_tf_inboard_peak_symmetric = (
        b_plasma_toroidal_on_axis * rmajor / r_b_tf_inboard_peak
    )
    c_tf_total = (
        b_tf_inboard_peak_symmetric * r_b_tf_inboard_peak * (2 * jnp.pi / constants.RMU0)
    )
    c_tf_coil = c_tf_total / n_tf_coils
    j_tf_coil_full_area = c_tf_total / a_tf_inboard_total

    return b_tf_inboard_peak_symmetric, c_tf_total, c_tf_coil, j_tf_coil_full_area


def _d_shape_length_and_arcs(*, r_tf_arc, z_tf_arc, dr_tf_inboard):
    """Four-arc sum for the D-shape, conventional aspect ratio (m).

    Returns the length of the inner edge and its arc points.
    """
    tfa = jnp.abs(r_tf_arc[1:] - r_tf_arc[:-1])
    tfb = jnp.abs(z_tf_arc[1:] - z_tf_arc[:-1])

    len_tf_coil = z_tf_arc[0] - z_tf_arc[4]
    for ii in range(4):
        aa = tfa[ii] + 0.5 * dr_tf_inboard
        bb = tfb[ii] + 0.5 * dr_tf_inboard
        len_tf_coil = len_tf_coil + 0.25 * circumference(aa, bb)

    return len_tf_coil, tfa, tfb


def tf_coil_shape_inner_d_shape_single_null(
    r_tf_inboard_out,
    rmajor,
    rminor,
    r_tf_outboard_in,
    z_tf_inside_half,
    z_tf_top,
    dr_tf_inboard,
):
    """D-shape inner edge, single null, conventional aspect ratio.

    Returns (len_tf_coil, tfa, tfb, r_tf_arc, z_tf_arc): inner-edge length (m),
    the four arc semi-axes in R and Z (m), and the five arc points (m).
    """
    r_arc_1 = rmajor - 0.2 * rminor
    r_tf_arc = jnp.stack([
        r_tf_inboard_out,
        r_arc_1,
        r_tf_outboard_in,
        r_arc_1,
        r_tf_inboard_out,
    ])
    z_tf_arc = jnp.stack([
        F_STRAIGHT_TF_INBOARD * (z_tf_top - dr_tf_inboard),
        z_tf_top - dr_tf_inboard,
        jnp.zeros_like(z_tf_top),
        -z_tf_inside_half,
        -F_STRAIGHT_TF_INBOARD * z_tf_inside_half,
    ])

    len_tf_coil, tfa, tfb = _d_shape_length_and_arcs(
        r_tf_arc=r_tf_arc, z_tf_arc=z_tf_arc, dr_tf_inboard=dr_tf_inboard
    )
    return len_tf_coil, tfa, tfb, r_tf_arc, z_tf_arc


def tf_coil_shape_inner_d_shape_double_null(
    r_tf_inboard_out,
    rmajor,
    rminor,
    r_tf_outboard_in,
    z_tf_inside_half,
    dr_tf_inboard,
):
    """D-shape inner edge, double null, conventional aspect ratio.

    Reads z_tf_inside_half only, not z_tf_top.
    """
    r_arc_1 = rmajor - 0.2 * rminor
    r_tf_arc = jnp.stack([
        r_tf_inboard_out,
        r_arc_1,
        r_tf_outboard_in,
        r_arc_1,
        r_tf_inboard_out,
    ])
    z_tf_arc = jnp.stack([
        F_STRAIGHT_TF_INBOARD * z_tf_inside_half,
        z_tf_inside_half,
        jnp.zeros_like(z_tf_inside_half),
        -z_tf_inside_half,
        -F_STRAIGHT_TF_INBOARD * z_tf_inside_half,
    ])

    len_tf_coil, tfa, tfb = _d_shape_length_and_arcs(
        r_tf_arc=r_tf_arc, z_tf_arc=z_tf_arc, dr_tf_inboard=dr_tf_inboard
    )
    return len_tf_coil, tfa, tfb, r_tf_arc, z_tf_arc


def tf_coil_shape_inner_picture_frame_tart(
    r_cp_top,
    r_tf_outboard_in,
    z_tf_inside_half,
    z_tf_top,
    dr_tf_inboard,
    r_tf_outboard_mid,
):
    """Picture-frame inner edge, spherical tokamak.

    tfa and tfb are identically zero here: there are no elliptical arcs.
    Points 1 to 3 share a radius, so the outboard "arc" is a straight leg.

    Returns (len_tf_coil, tfa, tfb, r_tf_arc, z_tf_arc), as for the D-shape arm.
    """
    r_tf_arc = jnp.stack([
        r_cp_top,
        r_tf_outboard_in,
        r_tf_outboard_in,
        r_tf_outboard_in,
        r_cp_top,
    ])
    z_tf_arc = jnp.stack([
        z_tf_top - dr_tf_inboard,
        z_tf_top - dr_tf_inboard,
        jnp.zeros_like(z_tf_top),
        -z_tf_inside_half,
        -z_tf_inside_half,
    ])

    len_tf_coil = z_tf_inside_half + z_tf_top + 2.0 * (r_tf_outboard_mid - r_cp_top)

    tfa = jnp.zeros_like(r_tf_arc[:4])
    tfb = jnp.zeros_like(z_tf_arc[:4])

    return len_tf_coil, tfa, tfb, r_tf_arc, z_tf_arc


def _inductance_arc_sum(*, x0, y0, ai, bi, ao, bo, z_straight, outward):
    """One 100-interval sweep of the inductance integral in tf_coil_self_inductance.

    Uses lax.scan over the intervals.

    Parameters
    ----------
    x0, y0 :
        Arc-join point (m).
    ai, bi, ao, bo :
        Inner and outer semi-axes of the arc (m).
    z_straight :
        Straight-section contribution added outside the bore (m).
    outward :
        True to step r outward, False inward.
    """
    dr = ao / N_TF_INDUCTANCE_INTERVALS
    step = dr if outward else -dr
    r_start = x0 + dr / 2.0 if outward else x0 - dr / 2.0

    def body(carry, _):
        r, acc = carry
        b = constants.RMU0 / (2.0 * jnp.pi * r)

        offset = (r - x0) if outward else (x0 - r)
        in_bore = offset < ai

        # sqrt guarded by substitution (double-where), so the untaken branch carries no NaN gradient.
        inner_arg = 1.0 - ((r - x0) / ai) ** 2
        s_inner = bi * jnp.sqrt(jnp.where(in_bore, inner_arg, 1.0))
        s_outer = bo * jnp.sqrt(1.0 - ((r - x0) / ao) ** 2)

        h_bore = jnp.where(in_bore, y0 + s_inner, 0.0)
        h_thick = jnp.where(in_bore, s_outer - (y0 + s_inner), s_outer + z_straight)

        acc = acc + b * dr * (2.0 * h_bore + h_thick)
        return (r + step, acc), None

    (_, total), _ = jax.lax.scan(
        body,
        (r_start, jnp.zeros_like(x0 * ao)),
        None,
        length=N_TF_INDUCTANCE_INTERVALS,
    )
    return total


def tf_coil_self_inductance_d_shape(dr_tf_inboard, r_tf_arc, z_tf_arc):
    """Self-inductance of one TF coil (H), D-shape, conventional aspect ratio.

    Numerical integration over the coil arc geometry and the inboard thickness.
    """
    x0 = r_tf_arc[1]
    y0 = z_tf_arc[1]

    ai_in = r_tf_arc[1] - r_tf_arc[0]
    bi_in = (z_tf_arc[1] - z_tf_arc[3]) / 2.0 - z_tf_arc[0]

    ai_out = r_tf_arc[2] - r_tf_arc[1]
    bi_out = (z_tf_arc[1] - z_tf_arc[3]) / 2.0

    inboard = _inductance_arc_sum(
        x0=x0,
        y0=y0,
        ai=ai_in,
        bi=bi_in,
        ao=ai_in + dr_tf_inboard,
        bo=bi_in + dr_tf_inboard,
        z_straight=z_tf_arc[0],
        outward=False,
    )
    outboard = _inductance_arc_sum(
        x0=x0,
        y0=y0,
        ai=ai_out,
        bi=bi_out,
        ao=ai_out + dr_tf_inboard,
        bo=bi_out + dr_tf_inboard,
        z_straight=0.0,
        outward=True,
    )
    return inboard + outboard


def tf_coil_self_inductance_picture_frame(
    z_tf_inside_half, dr_tf_outboard, r_tf_outboard_mid, r_tf_inboard_mid
):
    """Self-inductance of one TF coil (H), closed form for the picture-frame and ST arm."""
    return (
        (z_tf_inside_half + dr_tf_outboard)
        * constants.RMU0
        / jnp.pi
        * jnp.log(r_tf_outboard_mid / r_tf_inboard_mid)
    )


def tf_stored_magnetic_energy(ind_tf_coil, c_tf_total, n_tf_coils):
    """Stored magnetic energy of the TF coil set.

    Returns (e_tf_magnetic_stored_total (J), e_tf_magnetic_stored_total_gj (GJ),
    e_tf_coil_magnetic_stored (J, per coil)).
    """
    e_tf_magnetic_stored_total = 0.5 * ind_tf_coil * c_tf_total**2
    e_tf_magnetic_stored_total_gj = e_tf_magnetic_stored_total * 1.0e-9
    e_tf_coil_magnetic_stored = e_tf_magnetic_stored_total / n_tf_coils

    return (
        e_tf_magnetic_stored_total,
        e_tf_magnetic_stored_total_gj,
        e_tf_coil_magnetic_stored,
    )


def generic_tf_coil_area_and_masses(
    r_tf_inboard_out,
    r_tf_inboard_in,
    rad_tf_coil_inboard_toroidal_half,
    tan_theta_coil,
    len_tf_coil,
    r_tf_inboard_mid,
    r_tf_outboard_mid,
):
    """Cryostat-facing TF surface areas (m2) and corner half-widths (m).

    Returns (tfocrn, tficrn, tfcryoarea). Mass is computed in superconducting_tf_coil_areas_and_masses.
    """
    wbtf = (
        r_tf_inboard_out * jnp.sin(rad_tf_coil_inboard_toroidal_half)
        - r_tf_inboard_in * tan_theta_coil
    )
    tfocrn = r_tf_inboard_in * tan_theta_coil
    tficrn = tfocrn + wbtf

    tfcryoarea = (
        2.0 * len_tf_coil * 2.0 * jnp.pi * 0.5 * (r_tf_inboard_mid + r_tf_outboard_mid)
    )
    return tfocrn, tficrn, tfcryoarea
