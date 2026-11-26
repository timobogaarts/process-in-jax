"""Pure functions for the PF/CS Green's-function field kernel and per-group peak fields."""

import jax
import jax.numpy as jnp

from processax.process.models.pfcoil import (
    PFLocation,
)
from processax.process.models import constants
from processax.process.models.pfcoil.superconductor import calculate_pf_strand_critical_current_density

RMU0 = constants.RMU0
"""Vacuum permeability (H/m), imported from the constants module."""


_A = (1.38629436112, 0.09666344259, 0.03590092383, 0.03742563713, 0.01451196212)


_B = (0.5, 0.12498593597, 0.06880248576, 0.03328355346, 0.00441787012)


_C = (0.44325141463, 0.06260601220, 0.04757383546, 0.01736506451)


_D = (0.24998368310, 0.09200180037, 0.04069697526, 0.00526449639)


_S_MAX = 0.999999
"""Clamps s below 1 so that log(1/(1-s)) stays finite when the test point is on a loop."""


_DR_FLOOR = 1e-6
"""Avoids a zero denominator when the test point is at a loop's radius and height."""


def calculate_b_field_at_point(
    r_current_loop,
    z_current_loop,
    c_current_loop,
    r_test_point,
    z_test_point,
):
    """Field and mutual inductance at one point from a set of circular current loops.

    Parameters
    ----------
    r_current_loop, z_current_loop :
        R and Z coordinates of each current loop (m).
    c_current_loop :
        Current in each loop (A).
    r_test_point, z_test_point :
        R and Z coordinates of the point the field is wanted at (m).

    Returns
    -------
    tuple
        (ind_mutual_array (H), radial field (T), vertical field (T), poloidal flux (Wb)), each per loop
        or at the test point.
    """
    d = (r_test_point + r_current_loop) ** 2 + (z_test_point - z_current_loop) ** 2
    s = jnp.minimum(4.0 * r_test_point * r_current_loop / d, _S_MAX)

    t = 1.0 - s
    a = jnp.log(1.0 / t)

    dz = z_test_point - z_current_loop
    zs = dz**2
    dr = r_test_point - r_current_loop
    sd = jnp.sqrt(d)

    dr = jnp.where(dr == 0.0, _DR_FLOOR, dr)  # noqa: RUF069

    xk = (
        _A[0]
        + t * (_A[1] + t * (_A[2] + t * (_A[3] + _A[4] * t)))
        + a * (_B[0] + t * (_B[1] + t * (_B[2] + t * (_B[3] + _B[4] * t))))
    )
    xe = (
        1.0
        + t * (_C[0] + t * (_C[1] + t * (_C[2] + _C[3] * t)))
        + a * t * (_D[0] + t * (_D[1] + t * (_D[2] + _D[3] * t)))
    )

    ind_mutual_array = 0.5 * RMU0 * sd * ((2.0 - s) * xk - 2.0 * xe)

    brx = (
        RMU0
        * c_current_loop
        * dz
        / (2.0 * jnp.pi * r_test_point * sd)
        * (-xk + (r_current_loop**2 + r_test_point**2 + zs) / (dr**2 + zs) * xe)
    )
    bzx = (
        RMU0
        * c_current_loop
        / (2.0 * jnp.pi * sd)
        * (xk + (r_current_loop**2 - r_test_point**2 - zs) / (dr**2 + zs) * xe)
    )

    return (
        ind_mutual_array,
        jnp.sum(brx),
        jnp.sum(bzx),
        jnp.sum(ind_mutual_array * c_current_loop),
    )


_b_field_over_test_points = jax.vmap(
    calculate_b_field_at_point, in_axes=(None, None, None, 0, 0)
)
"""`calculate_b_field_at_point` batched over the test point, with the loops held fixed.

The batch reduces the kernel's size in the traced program; each element computes what a separate call would.
"""


_b_field_over_filament_sets = jax.vmap(
    _b_field_over_test_points, in_axes=(0, 0, 0, 0, 0)
)
"""`_b_field_over_test_points` batched over independent filament sets, each with its own test points.

Filament sets are padded to a common width with zero-current filaments.
"""


def calculate_coil_current_waveform(
    c_pf_cs_coil_pulse_start_ma,
    c_pf_cs_coil_flat_top_ma,
    c_pf_cs_coil_pulse_end_ma,
):
    """Peak current per coil and the current waveform normalised to it.

    The peak is the end-of-flat-top current if its magnitude is at least that of the beginning of flat-top;
    otherwise the larger of the beginning-of-flat-top and beginning-of-pulse currents.

    Parameters
    ----------
    c_pf_cs_coil_pulse_start_ma :
        Coil currents at the beginning of the pulse (MA), one per coil.
    c_pf_cs_coil_flat_top_ma :
        Coil currents at the beginning of flat-top (MA).
    c_pf_cs_coil_pulse_end_ma :
        Coil currents at the end of flat-top (MA).

    Returns
    -------
    tuple
        (peak current per coil (MA, signed), six-point normalised waveform per coil).
    """
    start = c_pf_cs_coil_pulse_start_ma
    flat = c_pf_cs_coil_flat_top_ma
    end = c_pf_cs_coil_pulse_end_ma

    flat_or_start = jnp.where(jnp.abs(flat) >= jnp.abs(start), flat, start)
    peak = jnp.where(jnp.abs(end) >= jnp.abs(flat), end, flat_or_start)

    zero = jnp.zeros_like(peak)
    waveform = jnp.stack(
        [zero, start / peak, flat / peak, flat / peak, end / peak, zero], axis=1
    )
    return peak, waveform


def _peak_time_column(
    c_pf_cs_coil_pulse_start_ma,
    c_pf_cs_coil_flat_top_ma,
    c_pf_cs_coil_pulse_end_ma,
    c_pf_cs_coils_peak_ma,
):
    """Waveform column (0-based, 1, 3 or 4) of each coil's peak current."""
    return jnp.where(
        jnp.abs(c_pf_cs_coil_pulse_start_ma - c_pf_cs_coils_peak_ma) < 1.0e-12,
        1,
        jnp.where(
            jnp.abs(c_pf_cs_coil_flat_top_ma - c_pf_cs_coils_peak_ma) < 1.0e-12, 3, 4
        ),
    )


def _cs_filament_positions(
    r_cs_middle,
    dz_cs_full,
    r_pf_coil_middle_group_array,
    z_pf_coil_middle_group_array,
    topology,
):
    """The nfxf CS filament positions, as `peak_b_field_at_pf_coil` reads them.

    Filament k of the upper half sits at z = (dz_cs_full / 2) / n * (k + 0.5), mirrored into the lower half.
    The first entries are overwritten by the fixed-current PF coil positions; that is kept on purpose.
    """
    z_cs_inside_half = dz_cs_full / 2.0
    n_filaments = topology.n_cs_current_filaments
    upper = z_cs_inside_half / n_filaments * (jnp.arange(n_filaments) + 0.5)
    z_filaments = jnp.concatenate([upper, -upper])
    r_filaments = jnp.full(topology.nfxf, r_cs_middle)

    clobbered = [
        (group, coil)
        for group in topology.groups_at(PFLocation.ABOVE_TF)
        for coil in range(topology.n_pf_coils_in_group[group])
    ]
    for slot, (group, coil) in enumerate(clobbered):
        r_filaments = r_filaments.at[slot].set(r_pf_coil_middle_group_array[group, coil])
        z_filaments = z_filaments.at[slot].set(z_pf_coil_middle_group_array[group, coil])
    return r_filaments, z_filaments


def _peak_fields_from_loops(
    c_peak,
    waveform,
    time_column,
    r_pf_coil_middle,
    z_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    rmajor,
    plasma_current,
    cs_filaments,
    topology,
):
    """One `peak_b_field_at_pf_coil` call per group, at that group's first coil.

    cs_filaments is (r, z, current_scale), or None when the machine has no central solenoid.
    """
    r_per_group = []
    z_per_group = []
    c_per_group = []
    r_test_per_group = []
    z_test_per_group = []
    for group in range(topology.n_pf_coil_groups):
        target = topology.first_coil_of_group(group)

        column = time_column[target]
        f_at_time = jnp.take(waveform, column, axis=1)

        r_parts = []
        z_parts = []
        c_parts = []
        if cs_filaments is not None:
            r_cs, z_cs, current_scale = cs_filaments
            r_parts.append(r_cs)
            z_parts.append(z_cs)
            c_parts.append(
                jnp.full(r_cs.shape, f_at_time[topology.cs_index] * current_scale)
            )

        for coil in range(topology.n_pf_coils):
            current = c_peak[coil] * f_at_time[coil]
            if topology.group_of_coil(coil) == group:
    # Self field of the target coil: Lyle's four filaments at +-1/8 and +-3/8 of its height.
                dzpf = z_pf_coil_upper[coil] - z_pf_coil_lower[coil]
                offsets = (0.125, 0.375, -0.125, -0.375)
                r_parts.append(jnp.full(4, r_pf_coil_middle[coil]))
                z_parts.append(
                    jnp.stack([z_pf_coil_middle[coil] + dzpf * o for o in offsets])
                )
                c_parts.append(jnp.full(4, current * 0.25e6))
            else:
    # Field from another coil: one filament at its centre.
                r_parts.append(r_pf_coil_middle[coil][None])
                z_parts.append(z_pf_coil_middle[coil][None])
                c_parts.append((current * 1.0e6)[None])

    # Plasma filament; its current is masked to zero when PROCESS would omit it.
        r_parts.append(jnp.asarray(rmajor)[None])
        z_parts.append(jnp.zeros(1))
        c_parts.append(jnp.where(column >= 2, plasma_current, 0.0)[None])

        r_per_group.append(jnp.concatenate(r_parts))
        z_per_group.append(jnp.concatenate(z_parts))
        c_per_group.append(jnp.concatenate(c_parts))
        r_test_per_group.append(
            jnp.stack([r_pf_coil_inner[target], r_pf_coil_outer[target]])
        )
        z_test_per_group.append(jnp.full(2, z_pf_coil_middle[target]))

    # Zero-current padding loops at r = 1 m keep the kernel finite and contribute nothing.
    width = max(r.shape[0] for r in r_per_group)

    def _padded(parts, fill):
        return jnp.stack([
            jnp.concatenate([part, jnp.full(width - part.shape[0], fill)])
            for part in parts
        ])

    _, br, bz, _ = _b_field_over_filament_sets(
        _padded(r_per_group, 1.0),
        _padded(z_per_group, 0.0),
        _padded(c_per_group, 0.0),
        jnp.stack(r_test_per_group),
        jnp.stack(z_test_per_group),
    )
    b_edge = jnp.sqrt(br**2 + bz**2)

    coil_of_row = [
        group
        for group in range(topology.n_pf_coil_groups)
        for _ in range(topology.n_pf_coils_in_group[group])
    ]
    return (
        jnp.stack([b_edge[group, 0] for group in coil_of_row]),
        jnp.stack([b_edge[group, 1] for group in coil_of_row]),
    )


def calculate_pf_coil_peak_fields(
    c_pf_cs_coil_pulse_start_ma,
    c_pf_cs_coil_flat_top_ma,
    c_pf_cs_coil_pulse_end_ma,
    r_pf_coil_middle,
    z_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    r_pf_coil_middle_group_array,
    z_pf_coil_middle_group_array,
    r_cs_middle,
    dz_cs_full,
    a_cs_poloidal,
    j_cs_pulse_start,
    j_cs_flat_top_end,
    rmajor,
    plasma_current,
    topology,
):
    """Peak field at the inner and outer edge of each of the six PF coils (T).

    Specialised to the reference run: a central solenoid and n_pf_coils_in_group = (1, 1, 2, 2).
    The plasma filament is always included, with its current masked to zero when PROCESS omits it.

    Parameters
    ----------
    c_pf_cs_coil_pulse_start_ma, c_pf_cs_coil_flat_top_ma, c_pf_cs_coil_pulse_end_ma :
        Coil currents (MA) at the three time points, seven entries: six PF coils then the CS.
    r_pf_coil_middle, z_pf_coil_middle :
        Coil centre coordinates (m), seven entries.
    r_pf_coil_inner, r_pf_coil_outer :
        Coil inner and outer radii (m), seven entries; the field is evaluated at these.
    z_pf_coil_upper, z_pf_coil_lower :
        Coil upper and lower edge heights (m), seven entries.
    r_pf_coil_middle_group_array, z_pf_coil_middle_group_array :
        Coil centres by (group, coil), shape (4, 2).
    r_cs_middle :
        CS mean radius (m).
    dz_cs_full :
        Full CS height (m).
    a_cs_poloidal :
        CS poloidal cross-section (m^2).
    j_cs_pulse_start, j_cs_flat_top_end :
        CS current density at beginning of pulse and end of flat-top (A/m^2); only their order is used.
    rmajor :
        Plasma major radius (m).
    plasma_current :
        Plasma current (A).

    Returns
    -------
    tuple
        (b_pf_coil_peak, bpf2), six entries each: the field magnitude at the inner and outer edge (T).
    """
    c_peak, waveform = calculate_coil_current_waveform(
        c_pf_cs_coil_pulse_start_ma,
        c_pf_cs_coil_flat_top_ma,
        c_pf_cs_coil_pulse_end_ma,
    )
    time_column = _peak_time_column(
        c_pf_cs_coil_pulse_start_ma,
        c_pf_cs_coil_flat_top_ma,
        c_pf_cs_coil_pulse_end_ma,
        c_peak,
    )

    r_cs_filaments, z_cs_filaments = _cs_filament_positions(
        r_cs_middle,
        dz_cs_full,
        r_pf_coil_middle_group_array,
        z_pf_coil_middle_group_array,
        topology,
    )

    # CS filament current is positive when the CS runs harder at beginning of pulse than at end of flat-top.
    sgn = jnp.where(j_cs_pulse_start > j_cs_flat_top_end, 1.0, -1.0)

    return _peak_fields_from_loops(
        c_peak=c_peak,
        waveform=waveform,
        time_column=time_column,
        r_pf_coil_middle=r_pf_coil_middle,
        z_pf_coil_middle=z_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        rmajor=rmajor,
        plasma_current=plasma_current,
        cs_filaments=(
            r_cs_filaments,
            z_cs_filaments,
            j_cs_flat_top_end * sgn * a_cs_poloidal / topology.nfxf,
        ),
        topology=topology,
    )


def calculate_pf_coil_peak_fields_no_central_solenoid(
    c_pf_cs_coil_pulse_start_ma,
    c_pf_cs_coil_flat_top_ma,
    c_pf_cs_coil_pulse_end_ma,
    r_pf_coil_middle,
    z_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    rmajor,
    plasma_current,
    topology,
):
    """`calculate_pf_coil_peak_fields` on a machine with no central solenoid.

    The CS filaments are omitted, so the CS-related inputs are not read.

    Returns (b_pf_coil_peak, bpf2), topology.n_pf_coils entries each (T).
    """
    c_peak, waveform = calculate_coil_current_waveform(
        c_pf_cs_coil_pulse_start_ma,
        c_pf_cs_coil_flat_top_ma,
        c_pf_cs_coil_pulse_end_ma,
    )
    time_column = _peak_time_column(
        c_pf_cs_coil_pulse_start_ma,
        c_pf_cs_coil_flat_top_ma,
        c_pf_cs_coil_pulse_end_ma,
        c_peak,
    )
    return _peak_fields_from_loops(
        c_peak=c_peak,
        waveform=waveform,
        time_column=time_column,
        r_pf_coil_middle=r_pf_coil_middle,
        z_pf_coil_middle=z_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        rmajor=rmajor,
        plasma_current=plasma_current,
        cs_filaments=None,
        topology=topology,
    )


def calculate_pf_coil_peak_fields_reference_arm(
    c_pf_cs_coil_pulse_start_ma,
    c_pf_cs_coil_flat_top_ma,
    c_pf_cs_coil_pulse_end_ma,
    r_pf_coil_middle,
    z_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    r_pf_coil_middle_group_array,
    z_pf_coil_middle_group_array,
    r_cs_middle,
    dz_cs_full,
    a_cs_poloidal,
    j_cs_pulse_start,
    j_cs_flat_top_end,
    rmajor,
    plasma_current,
    topology,
):
    """`PFCoilPeakField`: the peak fields with the field outputs flattened."""
    b_inner, b_outer = calculate_pf_coil_peak_fields(
        topology=topology,
        c_pf_cs_coil_pulse_start_ma=c_pf_cs_coil_pulse_start_ma,
        c_pf_cs_coil_flat_top_ma=c_pf_cs_coil_flat_top_ma,
        c_pf_cs_coil_pulse_end_ma=c_pf_cs_coil_pulse_end_ma,
        r_pf_coil_middle=r_pf_coil_middle,
        z_pf_coil_middle=z_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        r_pf_coil_middle_group_array=r_pf_coil_middle_group_array,
        z_pf_coil_middle_group_array=z_pf_coil_middle_group_array,
        r_cs_middle=r_cs_middle,
        dz_cs_full=dz_cs_full,
        a_cs_poloidal=a_cs_poloidal,
        j_cs_pulse_start=j_cs_pulse_start,
        j_cs_flat_top_end=j_cs_flat_top_end,
        rmajor=rmajor,
        plasma_current=plasma_current,
    )
    return b_inner, b_outer


def pf_strand_critical_current_density_last_coil(b_pf_coil_peak, bpf2, temp_pf_peak_field, fcupfsu, topology):
    """`PFStrandCriticalCurrentDensity`: `calculate_pf_strand_critical_current_density` at the last PF coil of the whole-array fields."""
    last = topology.n_pf_coils - 1
    return calculate_pf_strand_critical_current_density(b_pf_coil_peak[last], bpf2[last], temp_pf_peak_field, fcupfsu)


_T_B_FIELD_PEAK_FLAT_TOP_END = 5
"""The end-of-flat-top time point (1-based column 5 of the six-point waveform)."""


_T_B_FIELD_PEAK_PULSE_START = 2
"""The beginning-of-pulse time point (1-based column 2 of the six-point waveform)."""


def calculate_cs_bore_magnetic_field(j_cs, r_cs_inner, r_cs_outer, dz_cs_half):
    """Field at the centre of a rectangular-section solenoid's bore (T).

    Parameters
    ----------
    j_cs :
        Overall current density (A/m^2).
    r_cs_inner, r_cs_outer :
        Solenoid inner and outer radii (m).
    dz_cs_half :
        Solenoid half-height (m).
    """
    beta = dz_cs_half / r_cs_inner
    alpha = r_cs_outer / r_cs_inner
    return (
        j_cs
        * RMU0
        * dz_cs_half
        * jnp.log(
            (alpha + jnp.sqrt(alpha**2 + beta**2)) / (1.0 + jnp.sqrt(1.0 + beta**2))
        )
    )


def calculate_cs_self_peak_magnetic_field(j_cs, r_cs_inner, r_cs_outer, dz_cs_half):
    """Peak self-field of a rectangular-section solenoid (T).

    Wilson's five-branch fit, selected by beta = dz_cs_half / r_cs_inner. Every branch is finite for beta > 0.

    Parameters
    ----------
    j_cs :
        Overall current density (A/m^2).
    r_cs_inner, r_cs_outer :
        Solenoid inner and outer radii (m).
    dz_cs_half :
        Solenoid half-height (m).
    """
    beta = dz_cs_half / r_cs_inner
    alpha = r_cs_outer / r_cs_inner

    b_cs_bore_centre = calculate_cs_bore_magnetic_field(
        j_cs, r_cs_inner, r_cs_outer, dz_cs_half
    )

    # beta > 3 blends the fit toward the infinite-solenoid field.
    b1 = RMU0 * j_cs * (r_cs_outer - r_cs_inner)
    f = (3.0 / beta) ** 2
    tall = f * b_cs_bore_centre * (1.007 + (alpha - 1.0) * 0.0055) + (1.0 - f) * b1

    rat_2_3 = (1.025 - (beta - 2.0) * 0.018) + (alpha - 1.0) * (
        0.01 - (beta - 2.0) * 0.0045
    )
    rat_1_2 = (1.117 - (beta - 1.0) * 0.092) + (alpha - 1.0) * (beta - 1.0) * 0.01
    rat_075_1 = (1.30 - 0.732 * (beta - 0.75)) + (alpha - 1.0) * (
        0.2 * (beta - 0.75) - 0.05
    )
    rat_short = (1.65 - 1.4 * (beta - 0.5)) + (alpha - 1.0) * (0.6 * (beta - 0.5) - 0.20)

    return jnp.where(
        beta > 3.0,
        tall,
        b_cs_bore_centre
        * jnp.where(
            beta > 2.0,
            rat_2_3,
            jnp.where(
                beta > 1.0,
                rat_1_2,
                jnp.where(beta > 0.75, rat_075_1, rat_short),
            ),
        ),
    )


def _cs_external_field(
    c_peak,
    waveform,
    column,
    r_pf_coil_middle,
    z_pf_coil_middle,
    r_cs_inner,
    r_cs_outer,
    z_cs_middle,
    rmajor,
    plasma_current,
    topology,
):
    """Vertical field (T) at the CS inner and outer edge from all coils except the CS.

    Returns (b_pf_inner_vertical, b_pf_outer_vertical).
    """
    n = topology.n_pf_coils
    f_at_time = jnp.take(waveform, column, axis=1)
    currents = c_peak[:n] * f_at_time[:n] * 1.0e6

    r_loops = jnp.concatenate([
        r_pf_coil_middle[:n],
        jnp.asarray(rmajor)[None],
    ])
    z_loops = jnp.concatenate([z_pf_coil_middle[:n], jnp.zeros(1)])
    c_loops = jnp.concatenate([
        currents,
        jnp.where(column >= 2, plasma_current, 0.0)[None],
    ])

    # Both test points share one loop set: one batched call.
    _, _, bz_edges, _ = _b_field_over_test_points(
        r_loops,
        z_loops,
        c_loops,
        jnp.stack([r_cs_inner, r_cs_outer]),
        jnp.stack([z_cs_middle, z_cs_middle]),
    )
    return bz_edges[0], bz_edges[1]


def calculate_cs_peak_fields(
    c_pf_cs_coil_pulse_start_ma,
    c_pf_cs_coil_flat_top_ma,
    c_pf_cs_coil_pulse_end_ma,
    r_pf_coil_middle,
    z_pf_coil_middle,
    r_cs_inner,
    r_cs_outer,
    z_cs_middle,
    z_cs_upper,
    j_cs_flat_top_end,
    j_cs_pulse_start,
    rmajor,
    plasma_current,
    topology,
):
    """The CS peak field at end of flat-top and at beginning of pulse (T).

    Parameters
    ----------
    c_pf_cs_coil_pulse_start_ma, c_pf_cs_coil_flat_top_ma, c_pf_cs_coil_pulse_end_ma :
        Coil currents (MA) at the three time points, seven entries: six PF coils then the CS.
    r_pf_coil_middle, z_pf_coil_middle :
        Coil centre coordinates (m); only the six PF coils are read.
    r_cs_inner, r_cs_outer :
        CS inner and outer radii (m).
    z_cs_middle :
        CS mid-height (m).
    z_cs_upper :
        CS upper edge height (m), used as the solenoid half-height.
    j_cs_flat_top_end, j_cs_pulse_start :
        CS overall current density at the two time points (A/m^2).
    rmajor :
        Plasma major radius (m).
    plasma_current :
        Plasma current (A).
    topology :
        The PF coil topology; its `n_pf_coils` is how many leading entries are PF coils.

    Returns
    -------
    tuple
        (b_cs_peak_flat_top_end, b_cs_peak_pulse_start, b_cs_self_outer_midplane, b_pf_coil_peak_cs,
        bpf2_cs). The outboard self-field is identically 0.0 (long-solenoid approximation).
    """
    c_peak, waveform = calculate_coil_current_waveform(
        c_pf_cs_coil_pulse_start_ma,
        c_pf_cs_coil_flat_top_ma,
        c_pf_cs_coil_pulse_end_ma,
    )

    b_self_flat_top_end = calculate_cs_self_peak_magnetic_field(
        j_cs=j_cs_flat_top_end,
        r_cs_inner=r_cs_inner,
        r_cs_outer=r_cs_outer,
        dz_cs_half=z_cs_upper,
    )
    bz_in_eof, bz_out_eof = _cs_external_field(
        c_peak,
        waveform,
        _T_B_FIELD_PEAK_FLAT_TOP_END - 1,
        r_pf_coil_middle,
        z_pf_coil_middle,
        r_cs_inner,
        r_cs_outer,
        z_cs_middle,
        rmajor,
        plasma_current,
        topology,
    )
    b_cs_peak_flat_top_end = jnp.abs(bz_in_eof - b_self_flat_top_end)
    bohco = jnp.abs(bz_out_eof)

    b_self_pulse_start = calculate_cs_self_peak_magnetic_field(
        j_cs=j_cs_pulse_start,
        r_cs_inner=r_cs_inner,
        r_cs_outer=r_cs_outer,
        dz_cs_half=z_cs_upper,
    )
    bz_in_bop, bz_out_bop = _cs_external_field(
        c_peak,
        waveform,
        _T_B_FIELD_PEAK_PULSE_START - 1,
        r_pf_coil_middle,
        z_pf_coil_middle,
        r_cs_inner,
        r_cs_outer,
        z_cs_middle,
        rmajor,
        plasma_current,
        topology,
    )
    b_cs_peak_pulse_start = jnp.abs(b_self_pulse_start + bz_in_bop)

    return (
        b_cs_peak_flat_top_end,
        b_cs_peak_pulse_start,
        0.0 * b_cs_peak_flat_top_end,
        jnp.maximum(b_cs_peak_flat_top_end, jnp.abs(b_cs_peak_pulse_start)),
        jnp.maximum(bohco, jnp.abs(bz_out_bop)),
    )


def calculate_cs_peak_fields_reference_widths(
    c_pf_cs_coil_pulse_start_ma,
    c_pf_cs_coil_flat_top_ma,
    c_pf_cs_coil_pulse_end_ma,
    r_pf_coil_middle,
    z_pf_coil_middle,
    r_cs_inner,
    r_cs_outer,
    z_cs_middle,
    z_cs_upper,
    j_cs_flat_top_end,
    j_cs_pulse_start,
    rmajor,
    plasma_current,
    topology,
):
    """`CSCoilPeakField`: the coordinates are cut to the PF coils (the CS is not its own source)."""
    return calculate_cs_peak_fields(
        c_pf_cs_coil_pulse_start_ma=c_pf_cs_coil_pulse_start_ma,
        c_pf_cs_coil_flat_top_ma=c_pf_cs_coil_flat_top_ma,
        c_pf_cs_coil_pulse_end_ma=c_pf_cs_coil_pulse_end_ma,
        r_pf_coil_middle=r_pf_coil_middle[: topology.n_pf_coils],
        z_pf_coil_middle=z_pf_coil_middle[: topology.n_pf_coils],
        r_cs_inner=r_cs_inner,
        r_cs_outer=r_cs_outer,
        z_cs_middle=z_cs_middle,
        z_cs_upper=z_cs_upper,
        j_cs_flat_top_end=j_cs_flat_top_end,
        j_cs_pulse_start=j_cs_pulse_start,
        rmajor=rmajor,
        plasma_current=plasma_current,
        topology=topology,
    )
