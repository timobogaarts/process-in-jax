"""TF coil in-plane force, vertical tension, and bucked-case stress models."""

import jax.numpy as jnp

from processax.process.models import constants

N_RADIAL_ARRAY = 500
"""`n_radial_array`: test points per stress layer.

Set to 500 by `SuperconductingTFCoil.tf_stress` before `stresscl` runs, overriding any
input value. A quadrature resolution, so a module constant.
"""


N_TF_BUCKING = 1
"""The bucking layer index of a superconducting coil.

`1` means "the nose casing
is the bucking cylinder"; there is no separate central-solenoid layer. Also the number
of layers before the winding pack, which is what `stresscl` uses it for.
"""




def eyoung_parallel(
    eyoung_j_1, a_1, poisson_j_perp_1, eyoung_j_2, a_2, poisson_j_perp_2
):
    """Smeared Young's modulus (Pa), area (m2) and Poisson's ratio of two members in parallel.

    Area-weighted average of both moduli and both Poisson's ratios.
    """
    poisson_j_perp_3 = (poisson_j_perp_1 * a_1 + poisson_j_perp_2 * a_2) / (a_1 + a_2)
    eyoung_j_3 = (eyoung_j_1 * a_1 + eyoung_j_2 * a_2) / (a_1 + a_2)
    return eyoung_j_3, a_1 + a_2, poisson_j_perp_3


def eyoung_series(eyoung_j_1, l_1, poisson_j_perp_1, eyoung_j_2, l_2, poisson_j_perp_2):
    """Smeared Young's modulus (Pa), length (m) and Poisson's ratio of two members in series.

    Harmonic mean weighted by length; a zero-modulus member gives a zero composite modulus. The divisor is guarded so the untaken branch has no inf in its gradient.
    """
    either_is_zero = (eyoung_j_1 * eyoung_j_2) == 0.0
    safe_1 = jnp.where(eyoung_j_1 == 0.0, 1.0, eyoung_j_1)
    safe_2 = jnp.where(eyoung_j_2 == 0.0, 1.0, eyoung_j_2)
    compliance = l_1 / safe_1 + l_2 / safe_2

    eyoung_j_3 = jnp.where(either_is_zero, 0.0, (l_1 + l_2) / compliance)
    poisson_j_perp_3 = jnp.where(
        either_is_zero,
        jnp.where(eyoung_j_1 == 0.0, poisson_j_perp_1, poisson_j_perp_2),
        (poisson_j_perp_1 * l_1 / safe_1 + poisson_j_perp_2 * l_2 / safe_2) / compliance,
    )
    return eyoung_j_3, l_1 + l_2, poisson_j_perp_3


def eyoung_parallel_array(eyoung_j_in, a_in, poisson_j_perp_in):
    """Smeared Young's modulus (Pa), area (m2) and Poisson's ratio of n members in parallel, composited by repeated eyoung_parallel.

    The first member's area must be non-zero.
    """
    eyoung_j_out, a_out, poisson_j_perp_out = 0.0, 0.0, 0.0
    for eyoung_j, a, poisson_j_perp in zip(
        eyoung_j_in, a_in, poisson_j_perp_in, strict=True
    ):
        eyoung_j_out, a_out, poisson_j_perp_out = eyoung_parallel(
            eyoung_j, a, poisson_j_perp, eyoung_j_out, a_out, poisson_j_perp_out
        )
    return eyoung_j_out, a_out, poisson_j_perp_out


def eyoung_t_nested_squares(eyoung_j_in, l_in, poisson_j_perp_in):
    """Smeared transverse Young's modulus (Pa), length (m) and Poisson's ratio of n nested square cross-sections.

    Each leg is a series stack and the legs are composited in parallel. The stiffest leg's modulus (Pa) is also returned; stresscl divides by it to unsmear.
    """
    n = len(eyoung_j_in)
    eyoung_j_working = [eyoung_j_in[0]]
    l_working = [l_in[0]]
    poisson_j_perp_working = [poisson_j_perp_in[0]]

    for ii in range(1, n):
        eyoung_j_working.append(eyoung_j_in[ii])
        l_working.append(l_working[ii - 1] + l_in[ii])
        poisson_j_perp_working.append(poisson_j_perp_in[ii])

        for jj in range(ii):
            (
                eyoung_j_working[jj],
                l_working[jj],
                poisson_j_perp_working[jj],
            ) = eyoung_series(
                eyoung_j_working[ii],
                l_in[ii],
                poisson_j_perp_working[ii],
                eyoung_j_working[jj],
                l_working[jj],
                poisson_j_perp_working[jj],
            )

    eyoung_stiffest = jnp.max(jnp.stack([jnp.asarray(e) for e in eyoung_j_working]))

    eyoung_j_out, l_out, poisson_j_perp_out = eyoung_parallel_array(
        eyoung_j_working, l_in, poisson_j_perp_working
    )
    return eyoung_j_out, l_out, poisson_j_perp_out, eyoung_stiffest




def plane_stress(*, nu, rad, ey, j, n_radial_array=N_RADIAL_ARRAY):
    """Generalised plane stress (Pa) in a stack of current-carrying cylindrical layers (CCFE model).

    Each layer has null radial stress at its faces and continuous radial stress and displacement across interfaces.

    Returns (sigr, sigt, r_deflect, rradius): radial stress (Pa), toroidal stress (Pa), radial deflection (m) and radius (m), each of length nlayers * n_radial_array.

    Parameters
    ----------
    nu :
        Per-layer Poisson's ratio between the transverse directions.
    rad :
        Layer boundary radii (m), inboard to outboard.
    ey :
        Per-layer transverse Young's modulus (Pa).
    j :
        Per-layer effective current density (A/m^2).
    """
    nlayers = len(j)
    kk = ey / (1.0 - nu**2)

    alpha = 0.5 * constants.RMU0 * j**2 / kk
    beta_terms = []
    inner_layer_curr = 0.0
    for ii in range(nlayers):
        beta_terms.append(
            0.5
            * constants.RMU0
            * j[ii]
            * (inner_layer_curr - jnp.pi * j[ii] * rad[ii] ** 2)
            / (jnp.pi * kk[ii])
        )
        inner_layer_curr += jnp.pi * (rad[ii + 1] ** 2 - rad[ii] ** 2) * j[ii]
    beta = jnp.stack(beta_terms)

    aa = jnp.zeros((2 * nlayers, 2 * nlayers))
    bb = jnp.zeros((2 * nlayers,))

    aa = aa.at[0, 0].set(kk[0] * (1.0 + nu[0]))
    aa = aa.at[0, 1].set(-kk[0] * (1.0 - nu[0]) / rad[0] ** 2)
    bb = bb.at[0].set(
        -kk[0]
        * (
            0.125 * alpha[0] * (3.0 + nu[0]) * rad[0] ** 2
            + 0.5 * beta[0] * (1.0 + (1.0 + nu[0]) * jnp.log(rad[0]))
        )
    )

    for ii in range(nlayers - 1):
        aa = aa.at[2 * ii + 1, 2 * ii].set(kk[ii] * (1.0 + nu[ii]))
        aa = aa.at[2 * ii + 1, 2 * ii + 1].set(
            -kk[ii] * (1.0 - nu[ii]) / rad[ii + 1] ** 2
        )
        aa = aa.at[2 * ii + 1, 2 * ii + 2].set(-kk[ii + 1] * (1.0 + nu[ii + 1]))
        aa = aa.at[2 * ii + 1, 2 * ii + 3].set(
            kk[ii + 1] * (1.0 - nu[ii + 1]) / rad[ii + 1] ** 2
        )

        aa = aa.at[2 * ii + 2, 2 * ii].set(rad[ii + 1])
        aa = aa.at[2 * ii + 2, 2 * ii + 1].set(1.0 / rad[ii + 1])
        aa = aa.at[2 * ii + 2, 2 * ii + 2].set(-rad[ii + 1])
        aa = aa.at[2 * ii + 2, 2 * ii + 3].set(-1.0 / rad[ii + 1])

        bb = bb.at[2 * ii + 1].set(
            -kk[ii]
            * (
                0.125 * alpha[ii] * (3.0 + nu[ii]) * rad[ii + 1] ** 2
                + 0.5 * beta[ii] * (1.0 + (1.0 + nu[ii]) * jnp.log(rad[ii + 1]))
            )
            + kk[ii + 1]
            * (
                0.125 * alpha[ii + 1] * (3.0 + nu[ii + 1]) * rad[ii + 1] ** 2
                + 0.5 * beta[ii + 1] * (1.0 + (1.0 + nu[ii + 1]) * jnp.log(rad[ii + 1]))
            )
        )
        bb = bb.at[2 * ii + 2].set(
            -0.125 * alpha[ii] * rad[ii + 1] ** 3
            - 0.5 * beta[ii] * rad[ii + 1] * jnp.log(rad[ii + 1])
            + 0.125 * alpha[ii + 1] * rad[ii + 1] ** 3
            + 0.5 * beta[ii + 1] * rad[ii + 1] * jnp.log(rad[ii + 1])
        )

    last = nlayers - 1
    aa = aa.at[2 * last + 1, 2 * last].set(kk[last] * (1.0 + nu[last]))
    aa = aa.at[2 * last + 1, 2 * last + 1].set(
        -kk[last] * (1.0 - nu[last]) / rad[nlayers] ** 2
    )
    bb = bb.at[2 * last + 1].set(
        -kk[last]
        * (
            0.125 * alpha[last] * (3.0 + nu[last]) * rad[nlayers] ** 2
            + 0.5 * beta[last] * (1.0 + (1.0 + nu[last]) * jnp.log(rad[nlayers]))
        )
    )

    # Each row is scaled so its largest element is 1 before the solve; the solution is unchanged in exact arithmetic.
    row_scale = jnp.max(jnp.abs(aa), axis=1)
    cc = jnp.linalg.solve(aa / row_scale[:, None], bb / row_scale)
    c1 = cc[0::2]
    c2 = cc[1::2]

    offsets = jnp.arange(n_radial_array)
    rradius = jnp.concatenate([
        rad[ii] + (rad[ii + 1] - rad[ii]) / n_radial_array * offsets
        for ii in range(nlayers)
    ])
    layer_of = jnp.repeat(jnp.arange(nlayers), n_radial_array)

    kk_r, nu_r = kk[layer_of], nu[layer_of]
    alpha_r, beta_r = alpha[layer_of], beta[layer_of]
    c1_r, c2_r = c1[layer_of], c2[layer_of]
    log_r = jnp.log(rradius)

    sigr = kk_r * (
        (1.0 + nu_r) * c1_r
        - ((1.0 - nu_r) * c2_r) / rradius**2
        + 0.125 * (3.0 + nu_r) * alpha_r * rradius**2
        + 0.5 * beta_r * (1.0 + (1.0 + nu_r) * log_r)
    )
    sigt = kk_r * (
        (1.0 + nu_r) * c1_r
        + (1.0 - nu_r) * c2_r / rradius**2
        + 0.125 * (1.0 + 3.0 * nu_r) * alpha_r * rradius**2
        + 0.5 * beta_r * (nu_r + (1.0 + nu_r) * log_r)
    )
    r_deflect = (
        c1_r * rradius
        + c2_r / rradius
        + 0.125 * alpha_r * rradius**3
        + 0.5 * beta_r * rradius * log_r
    )
    return sigr, sigt, r_deflect, rradius




def _lame_row(r_sq):
    """Length-5 row [r^2, 1, 0, 0, 0] used by extended_plane_strain."""
    zero = jnp.zeros_like(r_sq)
    return jnp.stack([r_sq, jnp.ones_like(r_sq), zero, zero, zero])


def extended_plane_strain(
    *,
    nu_t,
    nu_zt,
    ey_t,
    ey_z,
    rad,
    d_curr,
    v_force,
    i_tf_bucking,
    n_radial_array=N_RADIAL_ARRAY,
):
    """Axisymmetric extended plane strain in a stack of current-carrying layers.

    Layers are transversely isotropic and the total axial tension is prescribed. Layers inboard of the bucking layer are slip layers that carry no net axial force. The linear system is 4x4 whatever the layer count.

    Returns (rradius, sigr, sigt, sigz, str_r, str_t, str_z, r_deflect): radius (m), principal stresses (Pa), principal strains and radial deflection (m), each of length nlayers * n_radial_array.

    Notes
    -----
    A zero inner radius gives nan at the first point, as in PROCESS. Callers must not pass one.

    Parameters
    ----------
    v_force :
        Total axial tension of the force-carrying layers (N). On the TF coil this is the whole set's inboard tension (vforce_inboard_tot), not one coil's.
    i_tf_bucking :
        Index of the innermost force-carrying layer. Static.
    """
    nlayers = len(d_curr)
    nonslip_layer = max(int(i_tf_bucking), 1)

    nu_t = jnp.asarray(nu_t, dtype=float)
    nu_zt = jnp.asarray(nu_zt, dtype=float)
    ey_t = jnp.asarray(ey_t, dtype=float)
    ey_z = jnp.asarray(ey_z, dtype=float)
    rad = jnp.asarray(rad, dtype=float)
    d_curr = jnp.asarray(d_curr, dtype=float)

    nu_tz = nu_zt * ey_t / ey_z
    denominator = 1.0 - nu_t - 2.0 * nu_tz * nu_zt
    ey_bar_z = ey_z * (1.0 - nu_t) / denominator
    ey_bar_t = ey_t * (1.0 - nu_tz * nu_zt) / denominator / (1.0 + nu_t)
    nu_bar_t = (nu_t + nu_tz * nu_zt) / (1.0 - nu_tz * nu_zt)
    nu_bar_tz = nu_tz / (1.0 - nu_t)
    nu_bar_zt = nu_zt * (1.0 + nu_t) / (1.0 - nu_tz * nu_zt)

    r_inner = rad[:nlayers]
    r_outer = rad[1 : nlayers + 1]
    currents = jnp.pi * d_curr * (r_outer**2 - r_inner**2)
    currents_enclosed = jnp.concatenate([
        jnp.zeros(1),
        jnp.cumsum(currents)[: nlayers - 1],
    ])
    f_lin_fac = constants.RMU0 / 2.0 * d_curr**2
    f_rec_fac = (
        constants.RMU0
        / 2.0
        * (d_curr * currents_enclosed / jnp.pi - d_curr**2 * r_inner**2)
    )

    # log(r_outer / r_inner) is infinite at a zero inner radius; element 0 is overwritten as in PROCESS, and the where keeps the untaken branch's tangent finite.
    safe_r_inner = jnp.where(r_inner == 0.0, 1.0, r_inner)
    f_int_a = 0.5 * f_lin_fac * (r_outer**2 - r_inner**2) + f_rec_fac * jnp.log(
        r_outer / safe_r_inner
    )
    f_int_a = f_int_a.at[0].set(
        jnp.where(
            f_rec_fac[0] == 0.0,
            0.5 * f_lin_fac[0] * (rad[1] ** 2 - rad[0] ** 2),
            f_int_a[0],
        )
    )
    f_int_b = 0.25 * f_lin_fac * (r_outer**4 - r_inner**4) + 0.5 * f_rec_fac * (
        r_outer**2 - r_inner**2
    )

    m_int = jnp.repeat(jnp.eye(5)[None, :, :], nlayers, axis=0)
    m_int = m_int.at[:, 0, 3].set(-0.5 / ey_bar_t * f_int_a)
    m_int = m_int.at[:, 1, 3].set(0.5 / ey_bar_t * f_int_b)

    m_ext = jnp.zeros((nlayers, 5, 5))
    for kk in range(1, nonslip_layer - 1):
        ey_fac = ey_bar_t[kk] / ey_bar_t[kk - 1]
        m_ext = m_ext.at[kk, 0, 2].set(0.0)
        m_ext = m_ext.at[kk, 0, 4].set(
            0.5 * (ey_fac * nu_bar_zt[kk] - nu_bar_zt[kk - 1])
        )
    if nonslip_layer > 1:
        kk = nonslip_layer - 1
        ey_fac = ey_bar_t[kk] / ey_bar_t[kk - 1]
        m_ext = m_ext.at[kk, 0, 2].set(0.5 * ey_fac * nu_bar_zt[kk])
        m_ext = m_ext.at[kk, 0, 4].set(0.5 * (-nu_bar_zt[kk - 1]))
    for kk in range(nonslip_layer, nlayers):
        ey_fac = ey_bar_t[kk] / ey_bar_t[kk - 1]
        m_ext = m_ext.at[kk, 0, 2].set(
            0.5 * (ey_fac * nu_bar_zt[kk] - nu_bar_zt[kk - 1])
        )
        m_ext = m_ext.at[kk, 0, 4].set(0.0)
    for kk in range(1, nlayers):
        ey_fac = ey_bar_t[kk] / ey_bar_t[kk - 1]
        m_ext = m_ext.at[kk, 0, 0].set(
            0.5 * (ey_fac * (1.0 + nu_bar_t[kk]) + 1.0 - nu_bar_t[kk - 1])
        )
        # The B column is dropped at a zero interface radius (1/r^2 undefined); double where so the untaken branch never divides.
        safe_rad = jnp.where(rad[kk] > 0.0, rad[kk], 1.0)
        m_ext = m_ext.at[kk, 0, 1].set(
            jnp.where(
                rad[kk] > 0.0,
                0.5
                / safe_rad**2
                * (1.0 - nu_bar_t[kk - 1] - ey_fac * (1.0 - nu_bar_t[kk])),
                0.0,
            )
        )
        m_ext = m_ext.at[kk, 1, 0].set(rad[kk] ** 2 * (1.0 - m_ext[kk, 0, 0]))
        m_ext = m_ext.at[kk, 1, 1].set(1.0 - rad[kk] ** 2 * m_ext[kk, 0, 1])
        m_ext = m_ext.at[kk, 1, 2].set(-(rad[kk] ** 2) * m_ext[kk, 0, 2])
        m_ext = m_ext.at[kk, 1, 4].set(-(rad[kk] ** 2) * m_ext[kk, 0, 4])
        m_ext = m_ext.at[kk, 2, 2].set(1.0)
        m_ext = m_ext.at[kk, 3, 3].set(1.0)
        m_ext = m_ext.at[kk, 4, 4].set(1.0)

    m_tot_layers = [None] * nlayers
    m_tot_layers[nlayers - 1] = m_int[nlayers - 1]
    for kk in range(nlayers - 2, -1, -1):
        m_tot_layers[kk] = m_int[kk] @ (m_ext[kk + 1] @ m_tot_layers[kk + 1])
    m_tot = jnp.stack(m_tot_layers)

    ey_bar_z_area = jnp.pi * jnp.sum(
        ey_bar_z[nonslip_layer - 1 : nlayers]
        * (rad[nonslip_layer : nlayers + 1] ** 2 - rad[nonslip_layer - 1 : nlayers] ** 2)
    )
    ey_bar_z_area_slip = jnp.pi * jnp.sum(
        ey_bar_z[: nonslip_layer - 1]
        * (rad[1:nonslip_layer] ** 2 - rad[: nonslip_layer - 1] ** 2)
    )

    v_force_row = (
        2.0
        * jnp.pi
        * ey_bar_z[nlayers - 1]
        * nu_bar_tz[nlayers - 1]
        * _lame_row(rad[nlayers] ** 2)
    )
    v_force_row -= (
        2.0
        * jnp.pi
        * ey_bar_z[nonslip_layer - 1]
        * nu_bar_tz[nonslip_layer - 1]
        * (_lame_row(rad[nonslip_layer - 1] ** 2) @ m_tot[nonslip_layer - 1])
    )
    for kk in range(nonslip_layer, nlayers):
        v_force_row += (
            2.0
            * jnp.pi
            * (ey_bar_z[kk - 1] * nu_bar_tz[kk - 1] - ey_bar_z[kk] * nu_bar_tz[kk])
            * (_lame_row(rad[kk] ** 2) @ m_tot[kk])
        )
    v_force_row = v_force_row.at[2].add(ey_bar_z_area)

    if nonslip_layer > 1:
        v_force_row_slip = (
            2.0
            * jnp.pi
            * ey_bar_z[nonslip_layer - 2]
            * nu_bar_tz[nonslip_layer - 2]
            * (_lame_row(rad[nonslip_layer - 1] ** 2) @ m_tot[nonslip_layer - 1])
        )
        v_force_row_slip -= (
            2.0
            * jnp.pi
            * ey_bar_z[0]
            * nu_bar_tz[0]
            * (_lame_row(rad[0] ** 2) @ m_tot[0])
        )
        for kk in range(1, nonslip_layer - 1):
            v_force_row_slip += (
                2.0
                * jnp.pi
                * (ey_bar_z[kk - 1] * nu_bar_tz[kk - 1] - ey_bar_z[kk] * nu_bar_tz[kk])
                * (_lame_row(rad[kk] ** 2) @ m_tot[kk])
            )
        v_force_row_slip = v_force_row_slip.at[4].add(ey_bar_z_area_slip)
    else:
        # A unit eps_z_slip entry keeps the 4x4 system non-singular when there are no slip layers.
        v_force_row_slip = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0])

    zero = jnp.zeros(())
    bc_outer = jnp.stack([
        (1.0 + nu_bar_t[nlayers - 1]) * rad[nlayers] ** 2,
        -1.0 + nu_bar_t[nlayers - 1],
        nu_bar_zt[nlayers - 1] * rad[nlayers] ** 2,
        zero,
        zero,
    ])
    if nonslip_layer > 1:
        bc_inner = jnp.stack([
            (1.0 + nu_bar_t[0]) * rad[0] ** 2,
            -1.0 + nu_bar_t[0],
            zero,
            zero,
            nu_bar_zt[0] * rad[0] ** 2,
        ])
    else:
        bc_inner = jnp.stack([
            (1.0 + nu_bar_t[0]) * rad[0] ** 2,
            -1.0 + nu_bar_t[0],
            nu_bar_zt[0] * rad[0] ** 2,
            zero,
            zero,
        ])
    bc_inner @= m_tot[0]

    m_bc = jnp.stack([
        bc_outer,
        bc_inner,
        v_force_row.at[3].add(-v_force),
        v_force_row_slip,
    ])

    m_toinv = jnp.concatenate([m_bc[:, :3], m_bc[:, 4:5]], axis=1)
    solution = jnp.linalg.solve(m_toinv, -m_bc[:, 3])
    a_vec_solution = jnp.stack([
        solution[0],
        solution[1],
        solution[2],
        jnp.ones(()),
        solution[3],
    ])

    layer_vectors = [None] * nlayers
    layer_vectors[nlayers - 1] = a_vec_solution
    for ii in range(nlayers - 2, -1, -1):
        layer_vectors[ii] = m_ext[ii + 1] @ (m_tot[ii + 1] @ a_vec_solution)

    offsets = jnp.arange(n_radial_array)
    rradius_parts, sigr_parts, sigt_parts, sigz_parts = [], [], [], []
    str_r_parts, str_t_parts, str_z_parts, deflect_parts = [], [], [], []
    for ii in range(nlayers):
        a_layer = layer_vectors[ii][0]
        b_layer = layer_vectors[ii][1]
        dradius = (rad[ii + 1] - rad[ii]) / (n_radial_array - 1)
        radius = rad[ii] + dradius * offsets

        f_int_a_plot = 0.5 * f_lin_fac[ii] * (rad[ii + 1] ** 2 - radius**2) + f_rec_fac[
            ii
        ] * jnp.log(rad[ii + 1] / radius)
        f_int_b_plot = 0.25 * f_lin_fac[ii] * (
            rad[ii + 1] ** 4 - radius**4
        ) + 0.5 * f_rec_fac[ii] * (rad[ii + 1] ** 2 - radius**2)
        a_plot = a_layer - 0.5 / ey_bar_t[ii] * f_int_a_plot
        b_plot = b_layer + 0.5 / ey_bar_t[ii] * f_int_b_plot

        str_r = a_plot - b_plot / radius**2
        str_t = a_plot + b_plot / radius**2
        str_z = jnp.full(
            (n_radial_array,),
            a_vec_solution[4] if ii < nonslip_layer - 1 else a_vec_solution[2],
        )

        rradius_parts.append(radius)
        deflect_parts.append(a_plot * radius + b_plot / radius)
        str_r_parts.append(str_r)
        str_t_parts.append(str_t)
        str_z_parts.append(str_z)
        sigr_parts.append(
            ey_bar_t[ii] * (str_r + nu_bar_t[ii] * str_t + nu_bar_zt[ii] * str_z)
        )
        sigt_parts.append(
            ey_bar_t[ii] * (str_t + nu_bar_t[ii] * str_r + nu_bar_zt[ii] * str_z)
        )
        sigz_parts.append(ey_bar_z[ii] * (str_z + nu_bar_tz[ii] * (str_r + str_t)))

    return (
        jnp.concatenate(rradius_parts),
        jnp.concatenate(sigr_parts),
        jnp.concatenate(sigt_parts),
        jnp.concatenate(sigz_parts),
        jnp.concatenate(str_r_parts),
        jnp.concatenate(str_t_parts),
        jnp.concatenate(str_z_parts),
        jnp.concatenate(deflect_parts),
    )


def tresca_stress(stress_x, stress_y, stress_z):
    """Tresca (maximum shear) stress (Pa) of three principal stresses: max(|x - y|, |y - z|, |x - z|)."""
    return jnp.maximum(
        jnp.maximum(jnp.abs(stress_x - stress_y), jnp.abs(stress_y - stress_z)),
        jnp.abs(stress_x - stress_z),
    )


def _layer_peak_indices(s_shear_tf, n_tf_layer, n_radial_array):
    """Global index of the peak Tresca stress in each layer.

    Ties go to the innermost point. A layer whose shear never exceeds zero keeps global index 0, as in PROCESS; this is not reached on physical runs.
    """
    per_layer = s_shear_tf.reshape(n_tf_layer, n_radial_array)
    within = jnp.argmax(per_layer, axis=1)
    starts = jnp.arange(n_tf_layer) * n_radial_array
    return jnp.where(jnp.max(per_layer, axis=1) > 0.0, starts + within, 0)




def tf_field_and_force_clamped_joints(
    r_tf_wp_inboard_outer,
    r_tf_wp_inboard_inner,
    r_tf_outboard_in,
    dx_tf_wp_insulation,
    dx_tf_wp_insertion_gap,
    b_tf_inboard_peak_symmetric,
    c_tf_total,
    n_tf_coils,
    dr_tf_plasma_case,
    rmajor,
    b_plasma_toroidal_on_axis,
    f_vforce_inboard,
):
    """In-plane centring force and vertical tension on a superconducting TF coil, clamped-joint arm.

    Returns (cforce (N/m), vforce (N), vforce_outboard (N), vforce_inboard_tot (N)): centring force per coil per metre, inboard vertical tension per coil, outboard vertical tension per coil, and inboard tension over the whole set.

    f_vforce_inboard is an input that is returned unchanged on this arm.
    """
    r_out_cond = r_tf_wp_inboard_outer - dx_tf_wp_insulation - dx_tf_wp_insertion_gap
    r_in_cond = r_tf_wp_inboard_inner + dx_tf_wp_insulation + dx_tf_wp_insertion_gap
    dr_cond = r_out_cond - r_in_cond

    cforce = 0.5 * b_tf_inboard_peak_symmetric * c_tf_total / n_tf_coils

    r_outboard_cond = (
        r_tf_outboard_in
        + dr_tf_plasma_case
        + dx_tf_wp_insulation
        + dx_tf_wp_insertion_gap
    )

    # A zero inner conductor radius is replaced by 1e-9 so the logarithms stay finite; PROCESS does the same and its answer depends on it.
    r_in_cond = jnp.where(r_in_cond == 0.0, 1.0e-9, r_in_cond)

    vforce_tot = (
        0.5
        * (b_plasma_toroidal_on_axis * rmajor * c_tf_total)
        / (n_tf_coils * dr_cond**2)
        * (
            r_out_cond**2 * jnp.log(r_out_cond / r_in_cond)
            + r_outboard_cond**2 * jnp.log((r_outboard_cond + dr_cond) / r_outboard_cond)
            + dr_cond**2 * jnp.log((r_outboard_cond + dr_cond) / r_in_cond)
            - dr_cond * (r_out_cond + r_outboard_cond)
            + 2.0
            * dr_cond
            * (
                r_out_cond * jnp.log(r_in_cond / r_out_cond)
                + r_outboard_cond
                * jnp.log((r_outboard_cond + dr_cond) / r_outboard_cond)
            )
        )
    )

    vforce = f_vforce_inboard * vforce_tot
    vforce_outboard = vforce * ((1.0 / f_vforce_inboard) - 1.0)
    return cforce, vforce, vforce_outboard, vforce * n_tf_coils




def _winding_pack_smeared_properties(
    *,
    r_tf_wp_inboard_inner,
    r_tf_wp_inboard_outer,
    tan_theta_coil,
    rad_tf_coil_inboard_toroidal_half,
    a_tf_coil_inboard_steel,
    a_tf_plasma_case,
    a_tf_coil_nose_case,
    eyoung_steel,
    poisson_steel,
    eyoung_cond_axial,
    poisson_cond_axial,
    eyoung_cond_trans,
    poisson_cond_trans,
    eyoung_ins,
    poisson_ins,
    eyoung_copper,
    poisson_copper,
    dx_tf_turn_insulation,
    dx_tf_wp_insertion_gap,
    dx_tf_wp_insulation,
    n_tf_coil_turns,
    dx_tf_turn_cable_space_eyoung,
    dia_tf_turn_coolant_channel,
    f_a_tf_turn_cable_copper,
    dx_tf_turn_steel,
    dx_tf_side_case_average,
    dx_tf_wp_toroidal_average,
    a_tf_coil_inboard_insulation,
    a_tf_wp_steel,
    a_tf_wp_conductor,
    a_tf_wp_with_insulation,
):
    """Smeared elastic properties of the winding pack, from a cable-in-conduit turn.

    Returns effective inner and outer radii (m), transverse and axial moduli (Pa) and Poisson's ratios, and the stiffest-leg modulus (Pa).
    """
    shape = jnp.sqrt(tan_theta_coil / rad_tf_coil_inboard_toroidal_half)
    r_wp_inner_eff = r_tf_wp_inboard_inner * shape
    r_wp_outer_eff = r_tf_wp_inboard_outer * shape

    a_wp_steel_eff = a_tf_coil_inboard_steel - a_tf_plasma_case - a_tf_coil_nose_case

    t_ins_eff = (
        dx_tf_turn_insulation
        + (dx_tf_wp_insertion_gap + dx_tf_wp_insulation) / n_tf_coil_turns
    )

    cable_conductor, _, cable_poisson = eyoung_series(
        eyoung_cond_trans,
        (dx_tf_turn_cable_space_eyoung - dia_tf_turn_coolant_channel)
        * (1.0 - f_a_tf_turn_cable_copper),
        poisson_cond_trans,
        eyoung_copper,
        (dx_tf_turn_cable_space_eyoung - dia_tf_turn_coolant_channel)
        * f_a_tf_turn_cable_copper,
        poisson_copper,
    )
    (
        eyoung_wp_trans,
        _,
        poisson_wp_trans,
        eyoung_wp_stiffest_leg,
    ) = eyoung_t_nested_squares(
        [0.0, cable_conductor, eyoung_steel, eyoung_ins],
        [
            dia_tf_turn_coolant_channel,
            (dx_tf_turn_cable_space_eyoung - dia_tf_turn_coolant_channel),
            2.0 * dx_tf_turn_steel,
            2.0 * t_ins_eff,
        ],
        [poisson_steel, cable_poisson, poisson_steel, poisson_ins],
    )

    eyoung_wp_trans_eff, _, poisson_wp_trans_eff = eyoung_series(
        eyoung_wp_trans,
        dx_tf_wp_toroidal_average,
        poisson_wp_trans,
        eyoung_steel,
        2.0 * dx_tf_side_case_average,
        poisson_steel,
    )

    eyoung_wp_axial, a_working, poisson_wp_axial = eyoung_parallel_array(
        [eyoung_steel, eyoung_ins, eyoung_copper, eyoung_cond_axial, 0.0],
        [
            a_tf_wp_steel,
            a_tf_coil_inboard_insulation,
            a_tf_wp_conductor * f_a_tf_turn_cable_copper,
            a_tf_wp_conductor * (1.0 - f_a_tf_turn_cable_copper),
            a_tf_wp_with_insulation
            - a_tf_wp_conductor
            - a_tf_coil_inboard_insulation
            - a_tf_wp_steel,
        ],
        [poisson_steel, poisson_ins, poisson_copper, poisson_cond_axial, poisson_steel],
    )

    eyoung_wp_axial_eff, _, poisson_wp_axial_eff = eyoung_parallel(
        eyoung_steel,
        a_wp_steel_eff - a_tf_wp_steel,
        poisson_steel,
        eyoung_wp_axial,
        a_working,
        poisson_wp_axial,
    )
    return (
        r_wp_inner_eff,
        r_wp_outer_eff,
        eyoung_wp_trans_eff,
        poisson_wp_trans_eff,
        eyoung_wp_axial_eff,
        poisson_wp_axial_eff,
        eyoung_wp_stiffest_leg,
    )


def tf_stress_plane_stress_bucked_case(
    r_tf_inboard_in,
    r_tf_wp_inboard_inner,
    r_tf_wp_inboard_outer,
    tan_theta_coil,
    rad_tf_coil_inboard_toroidal_half,
    dr_tf_plasma_case,
    a_tf_coil_inboard_steel,
    a_tf_plasma_case,
    a_tf_coil_nose_case,
    eyoung_steel,
    poisson_steel,
    eyoung_cond_axial,
    poisson_cond_axial,
    eyoung_cond_trans,
    poisson_cond_trans,
    eyoung_ins,
    poisson_ins,
    eyoung_copper,
    poisson_copper,
    dx_tf_turn_insulation,
    dx_tf_wp_insertion_gap,
    dx_tf_wp_insulation,
    n_tf_coil_turns,
    dx_tf_turn_cable_space_eyoung,
    dia_tf_turn_coolant_channel,
    f_a_tf_turn_cable_copper,
    dx_tf_turn_steel,
    dx_tf_side_case_average,
    dx_tf_wp_toroidal_average,
    a_tf_coil_inboard_insulation,
    a_tf_wp_steel,
    a_tf_wp_conductor,
    a_tf_wp_with_insulation,
    c_tf_total,
    vforce,
    a_tf_coil_inboard_case,
    a_tf_turn_steel,
    n_tf_graded_layers,
    n_radial_array,
):
    """Peak Tresca stresses and strains in a bucked superconducting TF coil inboard leg, plane-stress model.

    Layers: nose casing (no current), winding pack in n_tf_graded_layers equal sub-layers, and plasma-side case (no current). The solution is unsmeared onto the steel conduit and reduced to one peak shear stress per layer.

    Returns (sig_tf_wp, sig_tf_case, str_wp, casestr, insstrain): peak Tresca stress in the winding pack and nose case (Pa), vertical strain in the winding pack and case, and radial strain in the turn insulation.

    Parameters
    ----------
    dx_tf_turn_cable_space_eyoung :
        Cable space width (m) for the transverse smearing; taken from the averaged or integer-turn geometry.
    n_radial_array :
        Test points per layer; fixed on the ported path.
    """
    n_tf_layer = N_TF_BUCKING + n_tf_graded_layers + 1

    (
        r_wp_inner_eff,
        r_wp_outer_eff,
        eyoung_wp_trans_eff,
        poisson_wp_trans_eff,
        eyoung_wp_axial_eff,
        poisson_wp_axial_eff,
        eyoung_wp_stiffest_leg,
    ) = _winding_pack_smeared_properties(
        r_tf_wp_inboard_inner=r_tf_wp_inboard_inner,
        r_tf_wp_inboard_outer=r_tf_wp_inboard_outer,
        tan_theta_coil=tan_theta_coil,
        rad_tf_coil_inboard_toroidal_half=rad_tf_coil_inboard_toroidal_half,
        a_tf_coil_inboard_steel=a_tf_coil_inboard_steel,
        a_tf_plasma_case=a_tf_plasma_case,
        a_tf_coil_nose_case=a_tf_coil_nose_case,
        eyoung_steel=eyoung_steel,
        poisson_steel=poisson_steel,
        eyoung_cond_axial=eyoung_cond_axial,
        poisson_cond_axial=poisson_cond_axial,
        eyoung_cond_trans=eyoung_cond_trans,
        poisson_cond_trans=poisson_cond_trans,
        eyoung_ins=eyoung_ins,
        poisson_ins=poisson_ins,
        eyoung_copper=eyoung_copper,
        poisson_copper=poisson_copper,
        dx_tf_turn_insulation=dx_tf_turn_insulation,
        dx_tf_wp_insertion_gap=dx_tf_wp_insertion_gap,
        dx_tf_wp_insulation=dx_tf_wp_insulation,
        n_tf_coil_turns=n_tf_coil_turns,
        dx_tf_turn_cable_space_eyoung=dx_tf_turn_cable_space_eyoung,
        dia_tf_turn_coolant_channel=dia_tf_turn_coolant_channel,
        f_a_tf_turn_cable_copper=f_a_tf_turn_cable_copper,
        dx_tf_turn_steel=dx_tf_turn_steel,
        dx_tf_side_case_average=dx_tf_side_case_average,
        dx_tf_wp_toroidal_average=dx_tf_wp_toroidal_average,
        a_tf_coil_inboard_insulation=a_tf_coil_inboard_insulation,
        a_tf_wp_steel=a_tf_wp_steel,
        a_tf_wp_conductor=a_tf_wp_conductor,
        a_tf_wp_with_insulation=a_tf_wp_with_insulation,
    )

    dr_wp_layer = (r_wp_outer_eff - r_wp_inner_eff) / n_tf_graded_layers
    j_wp = c_tf_total / (jnp.pi * (r_wp_outer_eff**2 - r_wp_inner_eff**2))

    radtf = [r_tf_inboard_in]
    jeff = [0.0]
    eyoung_trans = [eyoung_steel]
    poisson_trans = [poisson_steel]
    eyoung_axial = [eyoung_steel]
    poisson_axial = [poisson_steel]
    for ii in range(n_tf_graded_layers):
        radtf.append(r_wp_inner_eff + ii * dr_wp_layer)
        jeff.append(j_wp)
        eyoung_trans.append(eyoung_wp_trans_eff)
        poisson_trans.append(poisson_wp_trans_eff)
        eyoung_axial.append(eyoung_wp_axial_eff)
        poisson_axial.append(poisson_wp_axial_eff)
    radtf.append(r_wp_outer_eff)
    jeff.append(0.0)
    eyoung_trans.append(eyoung_steel)
    poisson_trans.append(poisson_steel)
    eyoung_axial.append(eyoung_steel)
    poisson_axial.append(poisson_steel)
    radtf.append(r_wp_outer_eff + dr_tf_plasma_case)

    # The front case is treated as a full annulus: its axial stiffness is scaled by the area ratio and the scaling undone on output.
    f_tf_stress_front_case = (
        a_tf_plasma_case
        / rad_tf_coil_inboard_toroidal_half
        / (radtf[n_tf_layer] ** 2 - radtf[n_tf_layer - 1] ** 2)
    )

    sig_tf_r, sig_tf_t, _, _ = plane_stress(
        nu=jnp.stack([jnp.asarray(v, dtype=float) for v in poisson_trans]),
        rad=jnp.stack([jnp.asarray(v, dtype=float) for v in radtf]),
        ey=jnp.stack([jnp.asarray(v, dtype=float) for v in eyoung_trans]),
        j=jnp.stack([jnp.asarray(v, dtype=float) for v in jeff]),
        n_radial_array=n_radial_array,
    )

    sig_tf_z_uniform = vforce / (
        a_tf_coil_inboard_case + a_tf_turn_steel * n_tf_coil_turns
    )
    str_wp = sig_tf_z_uniform / eyoung_wp_axial_eff
    casestr = sig_tf_z_uniform / eyoung_steel
    insstrain = (
        sig_tf_r[n_radial_array - 1]
        * eyoung_wp_stiffest_leg
        / eyoung_wp_trans_eff
        / eyoung_ins
    )

    fac_sig_t = fac_sig_r = eyoung_wp_stiffest_leg / eyoung_wp_trans_eff
    wp_slice = slice(
        N_TF_BUCKING * n_radial_array,
        (N_TF_BUCKING + n_tf_graded_layers) * n_radial_array,
    )
    sig_tf_r = sig_tf_r.at[wp_slice].multiply(fac_sig_r)
    sig_tf_t = sig_tf_t.at[wp_slice].multiply(fac_sig_t)

    sig_tf_z = jnp.full(n_tf_layer * n_radial_array, sig_tf_z_uniform)
    sig_tf_z = sig_tf_z.at[
        (N_TF_BUCKING + n_tf_graded_layers) * n_radial_array :
    ].divide(f_tf_stress_front_case)

    s_shear_tf = tresca_stress(sig_tf_r, sig_tf_t, sig_tf_z)
    peak = s_shear_tf[_layer_peak_indices(s_shear_tf, n_tf_layer, n_radial_array)]
    return peak[N_TF_BUCKING], peak[N_TF_BUCKING - 1], str_wp, casestr, insstrain


def tf_stress_extended_plane_strain_bucked_case(
    r_tf_inboard_in,
    r_tf_wp_inboard_inner,
    r_tf_wp_inboard_outer,
    tan_theta_coil,
    rad_tf_coil_inboard_toroidal_half,
    dr_tf_plasma_case,
    a_tf_coil_inboard_steel,
    a_tf_plasma_case,
    a_tf_coil_nose_case,
    eyoung_steel,
    poisson_steel,
    eyoung_cond_axial,
    poisson_cond_axial,
    eyoung_cond_trans,
    poisson_cond_trans,
    eyoung_ins,
    poisson_ins,
    eyoung_copper,
    poisson_copper,
    dx_tf_turn_insulation,
    dx_tf_wp_insertion_gap,
    dx_tf_wp_insulation,
    n_tf_coil_turns,
    dx_tf_turn_cable_space_eyoung,
    dia_tf_turn_coolant_channel,
    f_a_tf_turn_cable_copper,
    dx_tf_turn_steel,
    dx_tf_side_case_average,
    dx_tf_wp_toroidal_average,
    a_tf_coil_inboard_insulation,
    a_tf_wp_steel,
    a_tf_wp_conductor,
    a_tf_wp_with_insulation,
    c_tf_total,
    vforce_inboard_tot,
    n_tf_graded_layers,
    n_radial_array,
):
    """Peak Tresca stresses (Pa) and winding-pack strain, extended-plane-strain model, bucked case.

    Differs from tf_stress_plane_stress_bucked_case: the axial moduli are used, the vertical stress is solved for radially, the winding-pack strain is taken at its inner face, and the unsmearing includes the axial factor. casestr and insstrain are not produced (None upstream).

    Returns (sig_tf_wp, sig_tf_case, str_wp): peak Tresca stress in the winding pack and nose case (Pa), and vertical strain at the winding pack inner face.

    Parameters
    ----------
    vforce_inboard_tot :
        Inboard vertical tension over the whole TF coil set (N), not tfcoil.vforce.
    """
    n_tf_layer = N_TF_BUCKING + n_tf_graded_layers + 1

    (
        r_wp_inner_eff,
        r_wp_outer_eff,
        eyoung_wp_trans_eff,
        poisson_wp_trans_eff,
        eyoung_wp_axial_eff,
        poisson_wp_axial_eff,
        eyoung_wp_stiffest_leg,
    ) = _winding_pack_smeared_properties(
        r_tf_wp_inboard_inner=r_tf_wp_inboard_inner,
        r_tf_wp_inboard_outer=r_tf_wp_inboard_outer,
        tan_theta_coil=tan_theta_coil,
        rad_tf_coil_inboard_toroidal_half=rad_tf_coil_inboard_toroidal_half,
        a_tf_coil_inboard_steel=a_tf_coil_inboard_steel,
        a_tf_plasma_case=a_tf_plasma_case,
        a_tf_coil_nose_case=a_tf_coil_nose_case,
        eyoung_steel=eyoung_steel,
        poisson_steel=poisson_steel,
        eyoung_cond_axial=eyoung_cond_axial,
        poisson_cond_axial=poisson_cond_axial,
        eyoung_cond_trans=eyoung_cond_trans,
        poisson_cond_trans=poisson_cond_trans,
        eyoung_ins=eyoung_ins,
        poisson_ins=poisson_ins,
        eyoung_copper=eyoung_copper,
        poisson_copper=poisson_copper,
        dx_tf_turn_insulation=dx_tf_turn_insulation,
        dx_tf_wp_insertion_gap=dx_tf_wp_insertion_gap,
        dx_tf_wp_insulation=dx_tf_wp_insulation,
        n_tf_coil_turns=n_tf_coil_turns,
        dx_tf_turn_cable_space_eyoung=dx_tf_turn_cable_space_eyoung,
        dia_tf_turn_coolant_channel=dia_tf_turn_coolant_channel,
        f_a_tf_turn_cable_copper=f_a_tf_turn_cable_copper,
        dx_tf_turn_steel=dx_tf_turn_steel,
        dx_tf_side_case_average=dx_tf_side_case_average,
        dx_tf_wp_toroidal_average=dx_tf_wp_toroidal_average,
        a_tf_coil_inboard_insulation=a_tf_coil_inboard_insulation,
        a_tf_wp_steel=a_tf_wp_steel,
        a_tf_wp_conductor=a_tf_wp_conductor,
        a_tf_wp_with_insulation=a_tf_wp_with_insulation,
    )

    dr_wp_layer = (r_wp_outer_eff - r_wp_inner_eff) / n_tf_graded_layers
    j_wp = c_tf_total / (jnp.pi * (r_wp_outer_eff**2 - r_wp_inner_eff**2))

    radtf = [r_tf_inboard_in]
    jeff = [0.0]
    eyoung_trans = [eyoung_steel]
    poisson_trans = [poisson_steel]
    eyoung_axial = [eyoung_steel]
    poisson_axial = [poisson_steel]
    for ii in range(n_tf_graded_layers):
        radtf.append(r_wp_inner_eff + ii * dr_wp_layer)
        jeff.append(j_wp)
        eyoung_trans.append(eyoung_wp_trans_eff)
        poisson_trans.append(poisson_wp_trans_eff)
        eyoung_axial.append(eyoung_wp_axial_eff)
        poisson_axial.append(poisson_wp_axial_eff)
    radtf.append(r_wp_outer_eff)
    jeff.append(0.0)
    eyoung_trans.append(eyoung_steel)
    poisson_trans.append(poisson_steel)
    eyoung_axial.append(eyoung_steel)
    poisson_axial.append(poisson_steel)
    radtf.append(r_wp_outer_eff + dr_tf_plasma_case)

    f_tf_stress_front_case = (
        a_tf_plasma_case
        / rad_tf_coil_inboard_toroidal_half
        / (radtf[n_tf_layer] ** 2 - radtf[n_tf_layer - 1] ** 2)
    )
    eyoung_axial[n_tf_layer - 1] *= f_tf_stress_front_case

    def _stack(values):
        return jnp.stack([jnp.asarray(v, dtype=float) for v in values])

    _, sig_tf_r, sig_tf_t, sig_tf_z, _, _, str_tf_z, _ = extended_plane_strain(
        nu_t=_stack(poisson_trans),
        nu_zt=_stack(poisson_axial),
        ey_t=_stack(eyoung_trans),
        ey_z=_stack(eyoung_axial),
        rad=_stack(radtf),
        d_curr=_stack(jeff),
        v_force=vforce_inboard_tot,
        i_tf_bucking=N_TF_BUCKING,
        n_radial_array=n_radial_array,
    )

    str_wp = str_tf_z[N_TF_BUCKING * n_radial_array]

    fac_sig_z = eyoung_steel / eyoung_wp_axial_eff
    fac_sig_t = fac_sig_r = eyoung_wp_stiffest_leg / eyoung_wp_trans_eff
    wp_slice = slice(
        N_TF_BUCKING * n_radial_array,
        (N_TF_BUCKING + n_tf_graded_layers) * n_radial_array,
    )
    sig_tf_r = sig_tf_r.at[wp_slice].multiply(fac_sig_r)
    sig_tf_t = sig_tf_t.at[wp_slice].multiply(fac_sig_t)
    sig_tf_z = sig_tf_z.at[wp_slice].multiply(fac_sig_z)

    sig_tf_z = sig_tf_z.at[
        (N_TF_BUCKING + n_tf_graded_layers) * n_radial_array :
    ].divide(f_tf_stress_front_case)

    s_shear_tf = tresca_stress(sig_tf_r, sig_tf_t, sig_tf_z)
    peak = s_shear_tf[_layer_peak_indices(s_shear_tf, n_tf_layer, n_radial_array)]
    return peak[N_TF_BUCKING], peak[N_TF_BUCKING - 1], str_wp
