"""CroCo (cross-conductor) REBCO-tape TF coil functions, sibling of superconducting.py."""

import jax.numpy as jnp

from processax.process.models.physics.superconductors import gl_rebco, hijc_rebco
from processax.process.models.safe_math import safe_sqrt

N_CROCO_STRANDS_TURN = 6
"""CroCo strands per TF turn."""


def croco_averaged_turn_geometry_from_current_per_turn(
    j_tf_wp,
    c_tf_turn,
    dx_tf_turn_steel,
    dx_tf_turn_insulation,
    layer_ins,
    a_tf_wp_no_insulation,
):
    """Averaged turn geometry (m, m2) for a CroCo coil with a fixed turn size.

    c_tf_turn is an input and is not returned.
    """
    a_tf_turn = c_tf_turn / j_tf_wp

    dx_tf_turn_general = safe_sqrt(a_tf_turn)

    dr_tf_turn = dx_tf_turn_general
    dx_tf_turn = dx_tf_turn_general

    dx_tf_turn_conduit_full_average = (
        -layer_ins + safe_sqrt(layer_ins**2 + 4.0 * a_tf_turn)
    ) / 2 - 2.0 * dx_tf_turn_insulation

    n_tf_coil_turns = a_tf_wp_no_insulation / a_tf_turn

    a_tf_turn_insulation = a_tf_turn - dx_tf_turn_conduit_full_average**2

    dx_tf_turn_cable_space_average = (
        dx_tf_turn_conduit_full_average - 2.0 * dx_tf_turn_steel
    )

    return (
        a_tf_turn_insulation,
        n_tf_coil_turns,
        dx_tf_turn_general,
        dr_tf_turn,
        dx_tf_turn,
        dx_tf_turn_conduit_full_average,
        dx_tf_turn_cable_space_average,
    )


def croco_cable_space_properties(dx_tf_turn_conduit_full_average, dx_tf_turn_steel):
    """Cable space of one CroCo turn (m, m2): seven strands, six CroCo and one central copper bar, in a 3x3-diameter square.

    The fifth PROCESS output, f_a_tf_turn_cable_space_cooling, is not computed; run overwrites it before any reader.
    """
    dia_tf_turn_croco_cable = (
        dx_tf_turn_conduit_full_average / 3.0 - dx_tf_turn_steel * (2.0 / 3.0)
    )

    a_tf_turn_cable_space_no_void = 9.0 / 4.0 * jnp.pi * dia_tf_turn_croco_cable**2

    a_tf_turn_cable_space_effective = (
        N_CROCO_STRANDS_TURN * jnp.pi * (dia_tf_turn_croco_cable / 2.0) ** 2
    )

    a_tf_turn_steel = dx_tf_turn_conduit_full_average**2 - a_tf_turn_cable_space_no_void

    return (
        dia_tf_turn_croco_cable,
        a_tf_turn_cable_space_no_void,
        a_tf_turn_cable_space_effective,
        a_tf_turn_steel,
    )


def croco_cable_geometry(
    dia_croco_strand,
    dx_croco_strand_copper,
    dx_hts_tape_rebco,
    dx_hts_tape_copper,
    dx_hts_tape_hastelloy,
):
    """Geometry (m, m2) of one CroCo strand: a copper tube around a stack of REBCO tapes.

    n_croco_strand_hts_tapes is a floor carried as a float, so its derivative is zero almost everywhere.
    """
    dia_croco_strand_tape_region = dia_croco_strand - 2.0 * dx_croco_strand_copper

    dx_hts_tape_total = dx_hts_tape_rebco + dx_hts_tape_copper + dx_hts_tape_hastelloy

    # Tape width scaled from the 3.75 mm reference tape.
    scaling = dia_croco_strand_tape_region / 5.4e-3
    dr_hts_tape = scaling * 3.75e-3

    dx_croco_strand_tape_stack = safe_sqrt(
        dia_croco_strand_tape_region**2 - dr_hts_tape**2
    )

    n_croco_strand_hts_tapes = jnp.floor(dx_croco_strand_tape_stack / dx_hts_tape_total)

    a_croco_strand_copper_total = (
        jnp.pi * dx_croco_strand_copper * dia_croco_strand
        - jnp.pi * dx_croco_strand_copper**2
        + dx_hts_tape_copper * dr_hts_tape * n_croco_strand_hts_tapes
    )

    a_croco_strand_hastelloy = (
        dx_hts_tape_hastelloy * dr_hts_tape * n_croco_strand_hts_tapes
    )

    a_croco_strand_solder = (
        jnp.pi / 4.0 * dia_croco_strand_tape_region**2
        - dx_croco_strand_tape_stack * dr_hts_tape
    )

    a_croco_strand_rebco = dx_hts_tape_rebco * dr_hts_tape * n_croco_strand_hts_tapes

    a_croco_strand = jnp.pi / 4.0 * dia_croco_strand**2

    return (
        dia_croco_strand_tape_region,
        n_croco_strand_hts_tapes,
        a_croco_strand_copper_total,
        a_croco_strand_hastelloy,
        a_croco_strand_solder,
        a_croco_strand_rebco,
        a_croco_strand,
        dr_hts_tape,
        dx_hts_tape_total,
        dx_croco_strand_tape_stack,
    )


def croco_inboard_areas_and_fractions(
    a_tf_turn_cable_space_no_void,
    n_tf_coil_turns,
    f_a_tf_turn_cable_space_extra_void,
    a_tf_turn_insulation,
    a_tf_turn_steel,
    a_tf_coil_inboard_case,
    n_tf_coils,
    a_tf_inboard_total,
    a_tf_wp_ground_insulation,
    a_tf_croco_strand,
):
    """Inboard winding-pack areas (m2) and steel/insulation fractions for CroCo.

    There is no central helium channel, so a_tf_wp_coolant_channels is zero.
    """
    a_tf_wp_coolant_channels = 0.0

    a_tf_wp_conductor = n_tf_coil_turns * a_tf_croco_strand * N_CROCO_STRANDS_TURN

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


def croco_turn_cable_space_cooling_fraction(
    a_tf_turn_cable_space_no_void, a_tf_croco_strand
):
    """Fraction of the cable space left for coolant (-).

    Subtracts five strands (the sixth is the copper bar), as PROCESS does.
    """
    return (
        a_tf_turn_cable_space_no_void
        - (
            (N_CROCO_STRANDS_TURN * a_tf_croco_strand)
            - a_tf_croco_strand
        )
    ) / a_tf_turn_cable_space_no_void


def _croco_superconductor_properties(
    *, j_superconductor_critical, a_tf_croco_strand, a_tf_turn, cur_tf_turn
):
    """Shared tail of the CroCo superconductor properties, after the tape fit gives j_superconductor_critical."""
    # The tape fit already includes buffer and support layers, so no copper fraction is divided out.
    j_crit_str_tf = j_superconductor_critical

    cur_tf_turn_croco_strand_critical = j_superconductor_critical * a_tf_croco_strand

    cur_tf_turn_critical = cur_tf_turn_croco_strand_critical * N_CROCO_STRANDS_TURN

    j_tf_wp_critical = cur_tf_turn_critical / a_tf_turn

    f_c_tf_turn_operating_critical = cur_tf_turn / cur_tf_turn_critical

    j_tf_coil_turn = cur_tf_turn / a_tf_turn

    j_superconductor = f_c_tf_turn_operating_critical * j_superconductor_critical

    return (
        j_tf_wp_critical,
        j_crit_str_tf,
        f_c_tf_turn_operating_critical,
        j_tf_coil_turn,
        j_superconductor,
        cur_tf_turn_croco_strand_critical,
        cur_tf_turn_croco_strand_critical,
    )


def croco_superconductor_properties_hijc_rebco(
    a_tf_turn,
    b_tf_inboard_peak,
    cur_tf_turn,
    temp_tf_peak,
    dr_tf_hts_tape,
    dx_tf_hts_tape_rebco,
    dx_tf_hts_tape_total,
    a_tf_croco_strand,
):
    """Superconductor properties for Hazelton/Zhai high-current-density REBCO.

    Bc20m = 138 T and Tc0m = 92 K are fixed for this fit. The strain is clamped to 0.7e-2 but the fit does not take it, so i_str_wp has no effect here.
    """
    bc20m = 138.0
    tc0m = 92.0

    j_superconductor_critical, _, _ = hijc_rebco(
        temp_tf_peak,
        b_tf_inboard_peak,
        bc20m,
        tc0m,
        dr_tf_hts_tape,
        dx_tf_hts_tape_rebco,
        dx_tf_hts_tape_total,
    )

    return (
        *_croco_superconductor_properties(
            j_superconductor_critical=j_superconductor_critical,
            a_tf_croco_strand=a_tf_croco_strand,
            a_tf_turn=a_tf_turn,
            cur_tf_turn=cur_tf_turn,
        ),
        j_superconductor_critical,
        bc20m,
        tc0m,
    )


def tf_current_sharing_start_rebco(tftmp):
    """Where a REBCO current-sharing temperature's root find starts (K): the operating temperature. The tape's critical surface has no
    real value above its critical temperature, far from the operating point, so a chord towards it leaves the fit's domain."""
    return tftmp


def tf_current_sharing_residual_hijc_rebco(
    temp_tf_current_sharing,
    j_tf_superconductor,
    b_tf_inboard_peak_with_ripple,
    b_tf_superconductor_critical_zero_temp_strain,
    temp_tf_superconductor_critical_zero_field_strain,
    dr_tf_hts_tape,
    dx_tf_hts_tape_rebco,
    dx_tf_hts_tape_total,
):
    """`j_critical(T) / j_operating - 1`, zero at the current-sharing temperature, Hazelton/Zhai REBCO. It takes no strain and three tape dimensions."""
    j_critical, _, _ = hijc_rebco(
        temp_tf_current_sharing,
        b_tf_inboard_peak_with_ripple,
        b_tf_superconductor_critical_zero_temp_strain,
        temp_tf_superconductor_critical_zero_field_strain,
        dr_tf_hts_tape,
        dx_tf_hts_tape_rebco,
        dx_tf_hts_tape_total,
    )
    return j_critical / j_tf_superconductor - 1.0


def tf_current_sharing_residual_gl_rebco(
    temp_tf_current_sharing,
    j_tf_superconductor,
    b_tf_inboard_peak_with_ripple,
    str_wp,
    b_tf_superconductor_critical_zero_temp_strain,
    temp_tf_superconductor_critical_zero_field_strain,
):
    """`j_critical(T) / j_operating - 1`, zero at the current-sharing temperature, Durham Ginzburg-Landau REBCO. The strain is not clamped here."""
    j_critical, _, _ = gl_rebco(
        temp_tf_current_sharing,
        b_tf_inboard_peak_with_ripple,
        str_wp,
        b_tf_superconductor_critical_zero_temp_strain,
        temp_tf_superconductor_critical_zero_field_strain,
    )
    return j_critical / j_tf_superconductor - 1.0


_REBCO_STRAIN_LIMIT = 0.7e-2
"""`|strain|` beyond which the REBCO tape clamps to `sign(strain) * 0.7e-2`."""


def croco_superconductor_properties_gl_rebco(
    a_tf_turn,
    b_tf_inboard_peak,
    cur_tf_turn,
    temp_tf_peak,
    strain,
    a_tf_croco_strand,
):
    """Superconductor properties for Durham Ginzburg-Landau REBCO.

    Bc20m = 430 T and Tc0m = 185 K are fixed for this fit. This is the only tape fit that uses strain, clamped to 0.7e-2.
    """
    bc20m = 430.0
    tc0m = 185.0
    strain = jnp.where(
        jnp.abs(strain) > _REBCO_STRAIN_LIMIT,
        jnp.sign(strain) * _REBCO_STRAIN_LIMIT,
        strain,
    )
    j_superconductor_critical, _, _ = gl_rebco(
        temp_tf_peak, b_tf_inboard_peak, strain, bc20m, tc0m
    )
    return (
        *_croco_superconductor_properties(
            j_superconductor_critical=j_superconductor_critical,
            a_tf_croco_strand=a_tf_croco_strand,
            a_tf_turn=a_tf_turn,
            cur_tf_turn=cur_tf_turn,
        ),
        j_superconductor_critical,
        bc20m,
        tc0m,
    )
