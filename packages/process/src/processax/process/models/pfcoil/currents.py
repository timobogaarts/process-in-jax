"""Pure functions for the PF/CS current solve: the SVD least-squares core, the plasma-initiation and
equilibrium currents, the CS flux swing, and the coil current waveforms.
"""

from functools import partial

import jax
import jax.numpy as jnp

from processax.process.models.pfcoil import (
    NPTS,
    PFLocation,
)
from processax.process.models.pfcoil.fields import (
    _b_field_over_filament_sets,
    _b_field_over_test_points,
)
from processax.process.models.pfcoil.geometry import place_cs_filaments

_SIGMA_FLOOR = 1.0e-10
"""Singular values at or below 1e-10 do not contribute to the solution."""


_COILS_PER_EQUILIBRIUM_GROUP = 2
"""Two coils per group are always declared in the equilibrium solve, as in PROCESS."""


def _fixb(rpts, zpts, r_fix, z_fix, c_fix):
    """Field (T) at each test point from the fixed-current loops."""
    npts = rpts.shape[0]
    _, br, bz, _ = _b_field_over_test_points(r_fix, z_fix, c_fix, rpts, zpts)
    return jnp.concatenate([br, bz])


def _mtrx(rpts, zpts, brin, bzin, r_group, z_group, n_in_group, alfa, bfix):
    """The damped least-squares matrix and right-hand side.

    n_in_group is a Python tuple giving the coils per group, used as a shape. Returns (nrws, gmat, bvec).
    """
    npts = rpts.shape[0]
    n_groups = len(n_in_group)
    width = max(n_in_group)

    currents = jnp.asarray([
        [1.0 if coil < n else 0.0 for coil in range(width)] for n in n_in_group
    ])
    _, br_by_group, bz_by_group, _ = _b_field_over_filament_sets(
        r_group[:, :width],
        z_group[:, :width],
        currents,
        jnp.broadcast_to(rpts, (n_groups, npts)),
        jnp.broadcast_to(zpts, (n_groups, npts)),
    )
    br_block = br_by_group.T
    bz_block = bz_by_group.T

    # Smoothing rows: one per group, on the diagonal.
    smoothing = jnp.diag(jnp.asarray(n_in_group, dtype=br_block.dtype) * alfa)

    bvec = jnp.concatenate([
        brin - bfix[:npts],
        bzin - bfix[npts : 2 * npts],
        jnp.zeros(n_groups),
    ])
    gmat = jnp.concatenate([br_block, bz_block, smoothing], axis=0)

    return 2 * npts + n_groups, gmat, bvec


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _solv(gmat, bvec, n_groups):
    """Group currents (A) from the damped least-squares system, by singular value decomposition.

    Below _SIGMA_FLOOR a singular value reuses the previous term, as PROCESS does.
    """
    qmat, rmat = jnp.linalg.qr(gmat, mode="reduced")
    u_small, sigma, vmat = jnp.linalg.svd(rmat, full_matrices=False)
    umat = qmat @ u_small

    work2 = umat.T @ bvec

    admissible = sigma > _SIGMA_FLOOR
    ratio = jnp.where(admissible, work2 / jnp.where(admissible, sigma, 1.0), 0.0)

    # Index of the last admissible j at or before each j; -1 where there is none.
    last = jax.lax.cummax(jnp.where(admissible, jnp.arange(n_groups), -1))
    zvec = jnp.where(last >= 0, ratio[jnp.maximum(last, 0)], 0.0)

    ccls = vmat.T @ zvec
    return ccls


@_solv.defjvp
def _solv_jvp(n_groups, primals, tangents):
    """Least-squares sensitivity of `_solv`, taken from the normal equations.

    The value is `_solv`'s own. The tangent is obtained by solving A^T A dx = dA^T (b - A x) + A^T (db - dA x),
    which stays defined when two singular values coincide, where the SVD derivative is not.
    """
    gmat, bvec = primals
    dgmat, dbvec = tangents
    out = _solv(gmat, bvec, n_groups)
    a = gmat
    da = dgmat
    x = out
    residual = bvec - a @ x
    rhs = a.T @ (dbvec - da @ x) + da.T @ residual
    dx = jnp.linalg.solve(a.T @ a, rhs)
    return out, dx


def _rsid(brin, bzin, ccls, bfix, gmat):
    """Sum of squares of the residual, normalised by the target field's own norm."""
    npts = brin.shape[0]
    svec_r = bfix[:npts] + gmat[:npts] @ ccls
    svec_z = bfix[npts : 2 * npts] + gmat[npts : 2 * npts] @ ccls

    brssq = jnp.sum((svec_r - brin) ** 2)
    brnrm = jnp.sum(brin**2)
    bzssq = jnp.sum((svec_z - bzin) ** 2)
    bznrm = jnp.sum(bzin**2)
    return brssq / (1.0 + brnrm) + bzssq / (1.0 + bznrm)


def calculate_j_cs_pulse_start(j_cs_flat_top_end, f_j_cs_start_pulse_end_flat_top):
    """CS current density at the start of the pulse (A/m^2).

    Parameters
    ----------
    j_cs_flat_top_end :
        CS overall current density at end of flat-top (A/m^2).
    f_j_cs_start_pulse_end_flat_top :
        Ratio of CS current density at beginning of pulse to end of flat-top.
    """
    return j_cs_flat_top_end * f_j_cs_start_pulse_end_flat_top


def calculate_efc_currents(
    rpts, zpts, brin, bzin, r_fix, z_fix, c_fix, r_group, z_group, alfa, n_in_group
):
    """Currents (A) in a group of ring coils that best produce a wanted field.

    Returns (ssq, ccls): the normalised sum of squared residuals, and the current in each group.

    Parameters
    ----------
    rpts, zpts :
        Coordinates of the points where the field is prescribed (m).
    brin, bzin :
        Wanted radial and vertical field at those points (T).
    r_fix, z_fix, c_fix :
        Coordinates (m) and currents (A) of the loops whose current is not solved for.
    r_group, z_group :
        Coil centres by (group, coil).
    alfa :
        Smoothing parameter.
    n_in_group :
        Python tuple of coils per group.
    """
    n_groups = len(n_in_group)
    bfix = _fixb(rpts, zpts, r_fix, z_fix, c_fix)
    _nrws, gmat, bvec = _mtrx(
        rpts, zpts, brin, bzin, r_group, z_group, n_in_group, alfa, bfix
    )
    ccls = _solv(gmat, bvec, n_groups)
    ssq = _rsid(brin, bzin, ccls, bfix, gmat)
    return ssq, ccls


def calculate_plasma_initiation_currents(
    rmajor,
    rminor,
    r_pf_coil_middle_group_array,
    z_pf_coil_middle_group_array,
    r_cs_middle,
    dz_cs_full,
    a_cs_poloidal,
    j_cs_flat_top_end,
    f_j_cs_start_pulse_end_flat_top,
    alfapf,
    topology,
):
    """Group currents (A) that null the poloidal field across the plasma midplane.

    Returns (ssq0, ccl0).
    """
    c_cs_flat_top_end = -(a_cs_poloidal * j_cs_flat_top_end)
    r_fix, z_fix, c_fix = place_cs_filaments(
        r_cs_middle=r_cs_middle,
        z_cs_inside_half=dz_cs_full / 2.0,
        c_cs_flat_top_end=c_cs_flat_top_end,
        f_j_cs_start_pulse_end_flat_top=f_j_cs_start_pulse_end_flat_top,
        topology=topology,
    )

    drpt = 2.0 * rminor / (NPTS - 1)
    rpt0 = rmajor - rminor
    rpts = rpt0 + jnp.arange(NPTS) * drpt
    zpts = jnp.zeros(NPTS)
    brin = jnp.zeros(NPTS)
    bzin = jnp.zeros(NPTS)

    return calculate_efc_currents(
        rpts=rpts,
        zpts=zpts,
        brin=brin,
        bzin=bzin,
        r_fix=r_fix,
        z_fix=z_fix,
        c_fix=c_fix,
        r_group=r_pf_coil_middle_group_array,
        z_group=z_pf_coil_middle_group_array,
        alfa=alfapf,
        n_in_group=topology.n_pf_coils_in_group,
    )


def calculate_plasma_initiation_currents_no_central_solenoid(
    rmajor,
    rminor,
    r_pf_coil_middle_group_array,
    z_pf_coil_middle_group_array,
    alfapf,
    topology,
):
    """`calculate_plasma_initiation_currents` on a machine with no central solenoid.

    No fixed-current CS filaments are placed, so the CS geometry is not read.

    Returns (ssq0, ccl0).
    """
    drpt = 2.0 * rminor / (NPTS - 1)
    rpt0 = rmajor - rminor
    rpts = rpt0 + jnp.arange(NPTS) * drpt

    empty = jnp.zeros(0)
    return calculate_efc_currents(
        rpts=rpts,
        zpts=jnp.zeros(NPTS),
        brin=jnp.zeros(NPTS),
        bzin=jnp.zeros(NPTS),
        r_fix=empty,
        z_fix=empty,
        c_fix=empty,
        r_group=r_pf_coil_middle_group_array,
        z_group=z_pf_coil_middle_group_array,
        alfa=alfapf,
        n_in_group=topology.n_pf_coils_in_group,
    )


def calculate_equilibrium_currents(
    rmajor,
    rminor,
    kappa,
    aspect,
    plasma_current,
    beta_poloidal_vol_avg,
    ind_plasma_internal_norm,
    r_pf_coil_middle_group_array,
    z_pf_coil_middle_group_array,
    alfapf,
    topology,
):
    """Group currents (A) at flat-top: divertor coils fixed, equilibrium coils solved for.

    Returns (ccls, b_plasma_vertical_required), where b_plasma_vertical_required is the vertical field (T)
    the plasma needs at the magnetic axis. There is no spherical-tokamak scaling variant.
    """
    fixed_groups = topology.groups_at(PFLocation.ABOVE_TF)
    equilibrium_groups = topology.groups_at(
        PFLocation.OUTSIDE_TF, PFLocation.GENERALLY_PLACED
    )
    if len(fixed_groups) + len(equilibrium_groups) != topology.n_pf_coil_groups:
        raise NotImplementedError(
            "i_pf_location = 1 (a PF coil stacked on the central solenoid) has no "
            "node here: PROCESS forces its current to zero, adds its "
            "coils to the fixed filaments and raises outright when there is no central solenoid. That is "
            "a different arm of the current allocation, not a different topology"
        )

    # Divertor coils: fixed current, evaluated at the group's first coil.
    fixed = [
        plasma_current
        * 2.0
        * (1.0 - (kappa * rminor) / jnp.abs(z_pf_coil_middle_group_array[group, 0]))
        for group in fixed_groups
    ]
    fixed_coils = [
        (slot, group, coil)
        for slot, group in enumerate(fixed_groups)
        for coil in range(topology.n_pf_coils_in_group[group])
    ]
    c_fix = jnp.stack([fixed[slot] for slot, _, _ in fixed_coils])
    r_fix = jnp.stack([
        r_pf_coil_middle_group_array[group, coil] for _, group, coil in fixed_coils
    ])
    z_fix = jnp.stack([
        z_pf_coil_middle_group_array[group, coil] for _, group, coil in fixed_coils
    ])

    # Vertical field required to hold the plasma in equilibrium.
    b_plasma_vertical_required = (
        -1.0e-7
        * plasma_current
        / rmajor
        * (
            jnp.log(8.0 * aspect)
            + beta_poloidal_vol_avg
            + (ind_plasma_internal_norm / 2.0)
            - 1.5
        )
    )

    r_equilibrium = jnp.stack([
        r_pf_coil_middle_group_array[g] for g in equilibrium_groups
    ])
    z_equilibrium = jnp.stack([
        z_pf_coil_middle_group_array[g] for g in equilibrium_groups
    ])

    _ssq, solved = calculate_efc_currents(
        rpts=jnp.atleast_1d(rmajor),
        zpts=jnp.zeros(1),
        brin=jnp.zeros(1),
        bzin=jnp.atleast_1d(b_plasma_vertical_required),
        r_fix=r_fix,
        z_fix=z_fix,
        c_fix=c_fix,
        r_group=r_equilibrium,
        z_group=z_equilibrium,
        alfa=alfapf,
        n_in_group=(_COILS_PER_EQUILIBRIUM_GROUP,) * len(equilibrium_groups),
    )

    ccls = jnp.zeros(topology.n_pf_coil_groups)
    for slot, group in enumerate(fixed_groups):
        ccls = ccls.at[group].set(fixed[slot])
    for slot, group in enumerate(equilibrium_groups):
        ccls = ccls.at[group].set(solved[slot])
    return ccls, b_plasma_vertical_required


def calculate_cs_flux_swing(
    ccls,
    ind_pf_cs_plasma_mutual_column,
    n_pf_coil_turns,
    vs_plasma_ramp_required,
    dr_cs_bore,
    dr_cs,
    dz_cs_full,
    a_cs_poloidal,
    j_cs_flat_top_end,
    f_j_cs_start_pulse_end_flat_top,
    topology,
):
    """CS current-density ratio between beginning and end of flat-top.

    Parameters
    ----------
    ccls :
        Current in each PF coil group (A).
    ind_pf_cs_plasma_mutual_column :
        Mutual inductance (H) between each PF coil and the plasma circuit; a boundary input.
    n_pf_coil_turns :
        Turns in each PF coil, six entries.
    vs_plasma_ramp_required :
        Volt-seconds the plasma needs during the current ramp (Wb).
    dr_cs_bore, dr_cs :
        CS bore radius and radial thickness (m).
    dz_cs_full, a_cs_poloidal :
        Full CS height (m) and poloidal cross-section (m^2).
    j_cs_flat_top_end :
        CS overall current density at end of flat-top (A/m^2).
    f_j_cs_start_pulse_end_flat_top :
        Ratio of CS current density at beginning of pulse to end of flat-top.
    """
    per_group = jnp.stack([
        ccls[group]
        for group, n in enumerate(topology.n_pf_coils_in_group)
        for _ in range(n)
    ])
    pfflux = jnp.sum(per_group * ind_pf_cs_plasma_mutual_column / n_pf_coil_turns)

    csflux = -vs_plasma_ramp_required - pfflux

    ddics = (
        4.0e-7
        * jnp.pi
        * jnp.pi
        * (
            (dr_cs_bore * dr_cs_bore)
            + (dr_cs * dr_cs) / 6.0
            + (dr_cs * dr_cs_bore) / 2.0
        )
        / dz_cs_full
    )
    dics = csflux / ddics

    c_cs_flat_top_end = -(a_cs_poloidal * j_cs_flat_top_end)
    return (
        (-c_cs_flat_top_end * f_j_cs_start_pulse_end_flat_top) + dics
    ) / c_cs_flat_top_end


def calculate_time_point_currents(
    ccl0,
    ccls,
    a_cs_poloidal,
    j_cs_flat_top_end,
    f_j_cs_start_pulse_end_flat_top,
    f_j_cs_start_end_flat_top,
    topology,
):
    """Each coil's current (MA) at the three time points.

    Returns (c_pf_cs_coil_pulse_start_ma, c_pf_cs_coil_flat_top_ma, c_pf_cs_coil_pulse_end_ma),
    topology.n_cs_pf_coils entries each: the PF coils then the CS.
    """
    group_of_coil = [
        group for group, n in enumerate(topology.n_pf_coils_in_group) for _ in range(n)
    ]
    start = [1.0e-6 * ccl0[g] for g in group_of_coil]
    flat = [
        1.0e-6
        * (
            ccls[g]
            - (ccl0[g] * f_j_cs_start_end_flat_top / f_j_cs_start_pulse_end_flat_top)
        )
        for g in group_of_coil
    ]
    end = [
        1.0e-6 * (ccls[g] - (ccl0[g] * (1.0 / f_j_cs_start_pulse_end_flat_top)))
        for g in group_of_coil
    ]

    c_cs_flat_top_end = -(a_cs_poloidal * j_cs_flat_top_end)
    start.append(-1.0e-6 * c_cs_flat_top_end * f_j_cs_start_pulse_end_flat_top)
    flat.append(1.0e-6 * c_cs_flat_top_end * f_j_cs_start_end_flat_top)
    end.append(1.0e-6 * c_cs_flat_top_end)

    return jnp.stack(start), jnp.stack(flat), jnp.stack(end)


F_J_CS_START_END_FLAT_TOP_NO_CS = 1.0
"""Flat-top to pulse-start current ratio on the no-central-solenoid arm: 1.0 (PROCESS writes it over the 0.0 default)."""


def calculate_time_point_currents_no_central_solenoid(
    ccl0,
    ccls,
    f_j_cs_start_pulse_end_flat_top,
    topology,
):
    """`calculate_time_point_currents` on a machine with no central solenoid.

    There is no CS entry: the CS values are zero and the ratio is the constant 1.0.

    Returns (c_pf_cs_coil_pulse_start_ma, c_pf_cs_coil_flat_top_ma, c_pf_cs_coil_pulse_end_ma,
    f_j_cs_start_end_flat_top), the PF coil currents (MA), then the ratio.
    """
    ratio = F_J_CS_START_END_FLAT_TOP_NO_CS
    group_of_coil = [
        group for group, n in enumerate(topology.n_pf_coils_in_group) for _ in range(n)
    ]
    start = jnp.stack([1.0e-6 * ccl0[g] for g in group_of_coil])
    flat = jnp.stack([
        1.0e-6 * (ccls[g] - (ccl0[g] * ratio / f_j_cs_start_pulse_end_flat_top))
        for g in group_of_coil
    ])
    end = jnp.stack([
        1.0e-6 * (ccls[g] - (ccl0[g] * (1.0 / f_j_cs_start_pulse_end_flat_top)))
        for g in group_of_coil
    ])
    return start, flat, end, ratio * jnp.ones_like(f_j_cs_start_pulse_end_flat_top)


def calculate_cs_flux_swing_for_topology(
    ccls,
    ind_pf_cs_plasma_mutual,
    n_pf_coil_turns,
    vs_plasma_ramp_required,
    dr_cs_bore,
    dr_cs,
    dz_cs_full,
    a_cs_poloidal,
    j_cs_flat_top_end,
    f_j_cs_start_pulse_end_flat_top,
    topology,
):
    """`CSFluxSwing`: picks the plasma column out of the mutual-inductance matrix and the PF coils' turns."""
    n_pf_coils = topology.n_pf_coils
    return calculate_cs_flux_swing(
        ccls=ccls,
        ind_pf_cs_plasma_mutual_column=ind_pf_cs_plasma_mutual[
            :n_pf_coils, topology.plasma_index
        ],
        n_pf_coil_turns=n_pf_coil_turns[:n_pf_coils],
        vs_plasma_ramp_required=vs_plasma_ramp_required,
        dr_cs_bore=dr_cs_bore,
        dr_cs=dr_cs,
        dz_cs_full=dz_cs_full,
        a_cs_poloidal=a_cs_poloidal,
        j_cs_flat_top_end=j_cs_flat_top_end,
        f_j_cs_start_pulse_end_flat_top=f_j_cs_start_pulse_end_flat_top,
        topology=topology,
    )


def calculate_time_point_currents_for_topology(
    ccl0,
    ccls,
    a_cs_poloidal,
    j_cs_flat_top_end,
    f_j_cs_start_pulse_end_flat_top,
    f_j_cs_start_end_flat_top,
    topology,
):
    """`PFCoilTimePointCurrents`: the time-point currents, and ccl0/ccls converted to MA."""
    start, flat, end = calculate_time_point_currents(
        ccl0=ccl0,
        ccls=ccls,
        a_cs_poloidal=a_cs_poloidal,
        j_cs_flat_top_end=j_cs_flat_top_end,
        f_j_cs_start_pulse_end_flat_top=f_j_cs_start_pulse_end_flat_top,
        f_j_cs_start_end_flat_top=f_j_cs_start_end_flat_top,
        topology=topology,
    )
    return (
        start,
        flat,
        end,
        1.0e-6 * ccl0,
        1.0e-6 * ccls,
    )


def calculate_time_point_currents_no_central_solenoid_for_topology(
    ccl0,
    ccls,
    f_j_cs_start_pulse_end_flat_top,
    topology,
):
    """`PFCoilTimePointCurrentsNoCentralSolenoid`: the time-point currents, and ccl0/ccls converted to MA."""
    start, flat, end, ratio = calculate_time_point_currents_no_central_solenoid(
        ccl0=ccl0,
        ccls=ccls,
        f_j_cs_start_pulse_end_flat_top=f_j_cs_start_pulse_end_flat_top,
        topology=topology,
    )
    return (
        start,
        flat,
        end,
        1.0e-6 * ccl0,
        1.0e-6 * ccls,
        ratio,
    )
