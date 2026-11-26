"""Pure functions for PF/CS coil geometry: CS cross-section, CS filament placement, and PF coil positions."""

import jax.numpy as jnp

from processax.process.models.pfcoil import PFLocation, require_central_solenoid
from processax.process.models.safe_math import safe_sqrt

N_PF_COILS_IN_GROUP_MAX = 2
"""Second axis of every group array: the largest number of coils in one group."""


_PF_ABOVE_TF_Z_CLEARANCE = 0.86
"""Clearance (m) between the top of the TF coil and the PF coil centre in `place_pf_above_tf`; 0.86 in PROCESS."""


def calculate_cs_geometry(z_tf_inside_half, f_z_cs_tf_internal, dr_cs, dr_cs_bore):
    """Central solenoid cross-section and edge coordinates (m, m^2).

    `dr_cs_full` is 2 * r_cs_coil_outer, not the coil's radial thickness; kept as stored.

    Parameters
    ----------
    z_tf_inside_half :
        Half-height of the TF coil bore (m).
    f_z_cs_tf_internal :
        CS height as a fraction of the TF bore height.
    dr_cs :
        Radial thickness of the CS (m).
    dr_cs_bore :
        Radius of the CS bore (m).

    Returns
    -------
    tuple
        (z_cs_coil_upper, z_cs_coil_lower, r_cs_coil_middle, r_cs_middle, z_cs_coil_middle,
        r_cs_coil_outer, r_cs_coil_inner, a_cs_poloidal, a_cs_toroidal, dz_cs_full, dr_cs_full).
    """
    r_cs_middle = dr_cs_bore + (0.5 * dr_cs)
    z_cs_half = z_tf_inside_half * f_z_cs_tf_internal
    dz_cs_full = 2.0 * z_cs_half

    z_cs_coil_upper = z_cs_half
    z_cs_coil_lower = -z_cs_coil_upper

    r_cs_coil_middle = r_cs_middle
    z_cs_coil_middle = jnp.zeros_like(r_cs_middle)

    r_cs_coil_outer = r_cs_middle + 0.5 * dr_cs
    r_cs_coil_inner = r_cs_coil_outer - dr_cs

    dr_cs_full = 2.0 * r_cs_coil_outer

    a_cs_poloidal = dz_cs_full * dr_cs
    a_cs_toroidal = jnp.pi * (r_cs_coil_outer**2 - r_cs_coil_inner**2)

    return (
        z_cs_coil_upper,
        z_cs_coil_lower,
        r_cs_coil_middle,
        r_cs_middle,
        z_cs_coil_middle,
        r_cs_coil_outer,
        r_cs_coil_inner,
        a_cs_poloidal,
        a_cs_toroidal,
        dz_cs_full,
        dr_cs_full,
    )


DR_CS_TURN_CONDUIT_MIN = 1.0e-3
"""Floor (1 mm) on the radial conduit thickness of the CS turn; the vertical one is not floored."""


def calculate_cs_turn_geometry_eu_demo(
    a_cs_poloidal,
    n_pf_coil_turns_cs,
    f_dr_dz_cs_turn,
    radius_cs_turn_corners,
    f_a_cs_turn_steel,
):
    """Dimensions (m, m^2) of the EU DEMO stadium-shaped CS turn and its steel conduit.

    The conduit thicknesses are read as crack-size limits by the fatigue model.

    Parameters
    ----------
    a_cs_poloidal :
        CS poloidal cross-sectional area (m^2).
    n_pf_coil_turns_cs :
        Turns in the CS.
    f_dr_dz_cs_turn :
        Ratio of a CS turn's radial width to its vertical height.
    radius_cs_turn_corners :
        Radius of a turn's curved outer corner (m).
    f_a_cs_turn_steel :
        Steel area fraction of a CS turn.

    Returns
    -------
    :
        (a_cs_turn, dz_cs_turn, dr_cs_turn, radius_cs_turn_cable_space, dr_cs_turn_conduit,
        dz_cs_turn_conduit).
    """
    a_cs_turn = a_cs_poloidal / n_pf_coil_turns_cs

    dz_cs_turn = safe_sqrt(a_cs_turn / f_dr_dz_cs_turn)
    dr_cs_turn = f_dr_dz_cs_turn * dz_cs_turn

    offset = (dr_cs_turn - dz_cs_turn) / jnp.pi
    radius_cs_turn_cable_space = -offset + jnp.sqrt(
        offset**2
        + (
            (dr_cs_turn * dz_cs_turn)
            - (4 - jnp.pi) * radius_cs_turn_corners**2
            - (a_cs_turn * f_a_cs_turn_steel)
        )
        / jnp.pi
    )

    dz_cs_turn_conduit = (dz_cs_turn / 2) - radius_cs_turn_cable_space
    # PROCESS floors only the radial conduit thickness (DR_CS_TURN_CONDUIT_MIN).
    dr_cs_turn_conduit = jnp.maximum(dz_cs_turn_conduit, DR_CS_TURN_CONDUIT_MIN)

    return (
        a_cs_turn,
        dz_cs_turn,
        dr_cs_turn,
        radius_cs_turn_cable_space,
        dr_cs_turn_conduit,
        dz_cs_turn_conduit,
    )


def place_cs_filaments(
    r_cs_middle,
    z_cs_inside_half,
    c_cs_flat_top_end,
    f_j_cs_start_pulse_end_flat_top,
    topology,
):
    """The CS split into `2 * topology.n_cs_current_filaments` current filaments, symmetric about z = 0.

    Returns (r, z, current) arrays of length `topology.nfxf`: upper half first, then its mirror.

    Parameters
    ----------
    r_cs_middle :
        CS mean radius (m).
    z_cs_inside_half :
        Half-height of the CS (m).
    c_cs_flat_top_end :
        Total CS current at end of flat-top (A), signed.
    f_j_cs_start_pulse_end_flat_top :
        Ratio of CS current density at beginning of pulse to end of flat-top.
    topology :
        The PF coil topology, whose `n_cs_current_filaments` sets the filament count.
    """
    n_filaments = topology.n_cs_current_filaments
    n_total = topology.nfxf
    upper_z = z_cs_inside_half / n_filaments * (jnp.arange(n_filaments) + 0.5)
    z_filaments = jnp.concatenate([upper_z, -upper_z])

    r_filaments = jnp.full(n_total, r_cs_middle)

    current = -c_cs_flat_top_end / n_total * f_j_cs_start_pulse_end_flat_top
    c_filaments = jnp.full(n_total, current)

    return r_filaments, z_filaments, c_filaments


def calculate_pf_coil_group_positions(
    rmajor,
    rminor,
    triang,
    rpf2,
    z_tf_top,
    dz_tf_upper_lower_midplane,
    zref,
    r_pf_outside_tf_midplane,
    rref,
    topology,
    r_pf_outside_tf_is_constant,
):
    """Coil centres (m) by (group, coil), for one topology's i_pf_location pattern.

    Groups with i_pf_location 1 (above the CS) are not implemented and raise.

    Parameters
    ----------
    rmajor, rminor, triang :
        Plasma major radius (m), minor radius (m) and triangularity.
    rpf2 :
        Radial offset of an i_pf_location = 2 group, in units of triang * rminor.
    z_tf_top :
        Height of the top of the TF coil (m).
    dz_tf_upper_lower_midplane :
        Up/down asymmetry of the TF coil about the midplane (m).
    zref :
        Per-group vertical placement ratio, one entry per group.
    r_pf_outside_tf_midplane :
        Radius at which an i_pf_location = 3 coil would sit on the midplane (m).
    rref :
        Per-group radial placement ratio, in units of rminor. Only read by i_pf_location = 4 groups;
        None on a topology that has none.
    topology :
        Static. Which groups exist, how many coils each holds and where each sits.
    r_pf_outside_tf_is_constant :
        Static. True stacks an i_pf_location = 3 group at the midplane radius; False follows the
        D-shaped TF curve.

    Returns
    -------
    tuple
        (r_pf_coil_middle_group_array, z_pf_coil_middle_group_array), each
        (n_pf_coil_groups, N_PF_COILS_IN_GROUP_MAX). A group with one coil leaves its second column zero.
    """
    n_groups = topology.n_pf_coil_groups
    r_group = jnp.zeros((n_groups, N_PF_COILS_IN_GROUP_MAX))
    z_group = jnp.zeros((n_groups, N_PF_COILS_IN_GROUP_MAX))

    # The toggle is carried across groups as well as within one.
    top_bottom = 1

    r_above_tf = rmajor + rpf2 * triang * rminor
    z_above_tf_top = z_tf_top + _PF_ABOVE_TF_Z_CLEARANCE
    z_above_tf_bottom = -1.0 * (
        z_tf_top - dz_tf_upper_lower_midplane + _PF_ABOVE_TF_Z_CLEARANCE
    )

    for group in range(n_groups):
        location = topology.i_pf_location[group]
        for coil in range(topology.n_pf_coils_in_group[group]):
            sign = 1.0 if coil == 0 else -1.0

            if location is PFLocation.ABOVE_TF:
                r = r_above_tf
                z = z_above_tf_top if top_bottom == 1 else z_above_tf_bottom
                top_bottom = -top_bottom

            elif location is PFLocation.OUTSIDE_TF:
                z = rminor * zref[group] * sign
                if r_pf_outside_tf_is_constant:
                    r = jnp.asarray(r_pf_outside_tf_midplane)
                else:
                    r_raw = jnp.sqrt(r_pf_outside_tf_midplane**2 - z**2)
                    r = jnp.where(jnp.isinf(r_raw), 1e10, r_raw)

            elif location is PFLocation.GENERALLY_PLACED:
                z = rminor * zref[group] * sign
                r = rminor * rref[group] + rmajor

            else:
                raise NotImplementedError(
                    f"i_pf_location = {int(location)} on group {group} is a real "
                    "PROCESS branch (place_pf_above_cs) but is not "
                    "ported: it is the only placement that reads r_cs_middle and "
                    "dr_pf_cs_middle_offset, so it is a different read set rather "
                    "than a different arm of this one, and no tracked input file "
                    "uses it"
                )

            r_group = r_group.at[group, coil].set(r)
            z_group = z_group.at[group, coil].set(z)

    return r_group, z_group


def _flatten_pf_coil_groups(r_pf_coil_middle_group_array, z_pf_coil_middle_group_array, topology):
    """The PF coil centres (m) out of the group arrays, group-then-coil order: topology.n_pf_coils entries each."""
    r_flat = [
        r_pf_coil_middle_group_array[group, coil]
        for group in range(topology.n_pf_coil_groups)
        for coil in range(topology.n_pf_coils_in_group[group])
    ]
    z_flat = [
        z_pf_coil_middle_group_array[group, coil]
        for group in range(topology.n_pf_coil_groups)
        for coil in range(topology.n_pf_coils_in_group[group])
    ]
    return r_flat, z_flat


def calculate_pf_coil_positions(
    r_pf_coil_middle_group_array,
    z_pf_coil_middle_group_array,
    r_cs_middle,
    topology,
):
    """`PFCoilPositions`: coil centres (m), the PF coils in group-then-coil order and then the CS, on the midplane.

    Returns (r_pf_coil_middle, z_pf_coil_middle), topology.n_cs_pf_coils entries each.
    """
    require_central_solenoid(topology, True, "PFCoilPositions")
    r_flat, z_flat = _flatten_pf_coil_groups(r_pf_coil_middle_group_array, z_pf_coil_middle_group_array, topology)
    r_flat.append(jnp.asarray(r_cs_middle))
    z_flat.append(jnp.zeros_like(jnp.asarray(r_cs_middle)))
    return jnp.stack(r_flat), jnp.stack(z_flat)


def calculate_cs_geometry_ports(z_tf_inside_half, f_z_cs_tf_internal, dr_cs, dr_cs_bore):
    """`CSCoilGeometry`: drops `r_cs_coil_middle` from `calculate_cs_geometry`'s tuple.

    It equals `r_cs_middle`, so it is not returned separately.
    """
    (
        z_cs_upper,
        z_cs_lower,
        _r_cs_coil_middle,
        r_cs_middle,
        z_cs_middle,
        r_cs_outer,
        r_cs_inner,
        a_cs_poloidal,
        a_cs_toroidal,
        dz_cs_full,
        dr_cs_full,
    ) = calculate_cs_geometry(
        z_tf_inside_half=z_tf_inside_half,
        f_z_cs_tf_internal=f_z_cs_tf_internal,
        dr_cs=dr_cs,
        dr_cs_bore=dr_cs_bore,
    )
    return (
        z_cs_upper,
        z_cs_lower,
        r_cs_middle,
        z_cs_middle,
        r_cs_outer,
        r_cs_inner,
        a_cs_poloidal,
        a_cs_toroidal,
        dz_cs_full,
        dr_cs_full,
    )


def calculate_cs_turn_geometry_eu_demo_from_turns(
    a_cs_poloidal,
    n_pf_coil_turns,
    f_dr_dz_cs_turn,
    radius_cs_turn_corners,
    f_a_cs_turn_steel,
    topology,
):
    """`CSCoilTurnGeometry`: picks the CS's own turn count out of the full-width array."""
    return calculate_cs_turn_geometry_eu_demo(
        a_cs_poloidal,
        n_pf_coil_turns[topology.cs_index],
        f_dr_dz_cs_turn,
        radius_cs_turn_corners,
        f_a_cs_turn_steel,
    )


def calculate_pf_coil_placement_reference(
    r_tf_outboard_out,
    dr_pf_tf_outboard_out_offset,
    rmajor,
    rminor,
    triang,
    rpf2,
    z_tf_top,
    dz_tf_upper_lower_midplane,
    zref,
    topology,
):
    """`PFCoilPlacement`: the outside-TF groups follow the D-shaped TF curve; no group is generally placed, so no rref."""
    r_pf_outside_tf_midplane = r_tf_outboard_out + dr_pf_tf_outboard_out_offset
    r_group, z_group = calculate_pf_coil_group_positions(
        rmajor, rminor, triang, rpf2, z_tf_top, dz_tf_upper_lower_midplane, zref, r_pf_outside_tf_midplane,
        None, topology, False,
    )
    return r_pf_outside_tf_midplane, r_group, z_group


def calculate_pf_coil_placement_spherical_tokamak(
    r_tf_outboard_out,
    dr_pf_tf_outboard_out_offset,
    rmajor,
    rminor,
    triang,
    rpf2,
    z_tf_top,
    dz_tf_upper_lower_midplane,
    zref,
    rref,
    topology,
):
    """`PFCoilPlacementSphericalTokamak`: the outside-TF groups stack at the midplane radius (picture-frame TF), and the
    generally placed groups read rref."""
    r_pf_outside_tf_midplane = r_tf_outboard_out + dr_pf_tf_outboard_out_offset
    r_group, z_group = calculate_pf_coil_group_positions(
        rmajor, rminor, triang, rpf2, z_tf_top, dz_tf_upper_lower_midplane, zref, r_pf_outside_tf_midplane,
        rref, topology, True,
    )
    return r_pf_outside_tf_midplane, r_group, z_group


def calculate_pf_coil_positions_no_central_solenoid(
    r_pf_coil_middle_group_array,
    z_pf_coil_middle_group_array,
    topology,
):
    """`PFCoilPositionsNoCentralSolenoid`: the PF coil centres (m) in group-then-coil order; there is no CS slot.

    Returns (r_pf_coil_middle, z_pf_coil_middle), topology.n_pf_coils entries each.
    """
    require_central_solenoid(topology, False, "PFCoilPositionsNoCentralSolenoid")
    r_flat, z_flat = _flatten_pf_coil_groups(r_pf_coil_middle_group_array, z_pf_coil_middle_group_array, topology)
    return jnp.stack(r_flat), jnp.stack(z_flat)
