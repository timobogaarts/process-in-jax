"""Pure functions for PF coil sizing (turns, cross-section, edges) and conductor and steel masses."""

import jax.numpy as jnp

from processax.process.models.pfcoil import require_central_solenoid
from processax.process.models.safe_math import safe_sqrt

_A_CS_CABLE_SPACE_FLOOR = 1.0e-4
"""Smooth floor on the CS cable space `da` (1 cm^2), keeping it positive below the floor."""


def _pf_coil_sizes(c_pf_cs_coils_peak_ma, j_pf_coil_wp_peak, c_pf_coil_turn_peak_input, r_pf_coil_middle,
                   z_pf_coil_middle, pf_current_safety_factor, topology):
    """Turns and edges (m) of the PF coils alone, the first topology.n_pf_coils entries of each array."""
    n = topology.n_pf_coils
    peak = c_pf_cs_coils_peak_ma[:n]
    area = jnp.abs(peak * 1.0e6 / j_pf_coil_wp_peak[:n]) * pf_current_safety_factor
    turns_pf = jnp.abs(peak * 1.0e6 / c_pf_coil_turn_peak_input[:n])

    # safe_sqrt: the derivative of sqrt is infinite at zero area.
    dx = 0.5 * safe_sqrt(area)
    r_mid = r_pf_coil_middle[:n]
    z_mid = z_pf_coil_middle[:n]

    r_inner_pf = r_mid - dx
    r_outer_pf = r_mid + dx
    below = z_mid < 0.0
    z_lower_pf = jnp.where(below, z_mid + dx, z_mid - dx)
    z_upper_pf = jnp.where(below, z_mid - dx, z_mid + dx)

    r_pf_coil_outer_max = jnp.max(r_outer_pf)

    return turns_pf, r_inner_pf, r_outer_pf, z_upper_pf, z_lower_pf, r_pf_coil_outer_max


def calculate_pf_coil_sizes(
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    c_pf_coil_turn_peak_input,
    r_pf_coil_middle,
    z_pf_coil_middle,
    pf_current_safety_factor,
    r_cs_inner,
    r_cs_outer,
    z_cs_upper,
    z_cs_lower,
    topology,
):
    """Winding-pack cross-section, turn count and edge coordinates for every PF coil and the CS (m, m^2).

    Returns (n_pf_coil_turns, r_pf_coil_inner, r_pf_coil_outer, z_pf_coil_upper, z_pf_coil_lower,
    r_pf_coil_outer_max), each array topology.n_cs_pf_coils entries long: the PF coils, then the CS.

    Parameters
    ----------
    c_pf_cs_coils_peak_ma :
        Peak current in each coil (MA), seven entries: six PF coils then the CS.
    j_pf_coil_wp_peak :
        Winding-pack current density at peak current (A/m^2).
    c_pf_coil_turn_peak_input :
        Peak current per turn (A).
    r_pf_coil_middle, z_pf_coil_middle :
        Coil centres (m), seven entries.
    pf_current_safety_factor :
        Multiplier on the winding-pack area.
    r_cs_inner, r_cs_outer, z_cs_upper, z_cs_lower :
        The CS's own edges (m).
    """
    require_central_solenoid(topology, True, "PFCoilSizes")
    turns_pf, r_inner_pf, r_outer_pf, z_upper_pf, z_lower_pf, r_pf_coil_outer_max = _pf_coil_sizes(
        c_pf_cs_coils_peak_ma, j_pf_coil_wp_peak, c_pf_coil_turn_peak_input, r_pf_coil_middle, z_pf_coil_middle,
        pf_current_safety_factor, topology,
    )
    cs = topology.cs_index
    turns_pf = jnp.concatenate([
        turns_pf,
        jnp.atleast_1d(
            1.0e6 * jnp.abs(c_pf_cs_coils_peak_ma[cs]) / c_pf_coil_turn_peak_input[cs]
        ),
    ])
    r_inner_pf = jnp.concatenate([r_inner_pf, jnp.atleast_1d(jnp.asarray(r_cs_inner))])
    r_outer_pf = jnp.concatenate([r_outer_pf, jnp.atleast_1d(jnp.asarray(r_cs_outer))])
    z_upper_pf = jnp.concatenate([z_upper_pf, jnp.atleast_1d(jnp.asarray(z_cs_upper))])
    z_lower_pf = jnp.concatenate([z_lower_pf, jnp.atleast_1d(jnp.asarray(z_cs_lower))])

    return (
        turns_pf,
        r_inner_pf,
        r_outer_pf,
        z_upper_pf,
        z_lower_pf,
        r_pf_coil_outer_max,
    )


def _pf_coil_masses_per_coil(
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    n_pf_coil_turns,
    r_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    b_pf_coil_peak,
    bpf2,
    f_a_pf_coil_void,
    pf_current_safety_factor,
    sigpfcf,
    sigpfcalw,
    den_steel,
    den_pf_conductor,
    n_pf_coils,
):
    """Conductor and structure mass of one superconducting PF coil (kg, m, tonnes).

    Returns (m_pf_coil_conductor, m_pf_coil_structure, pfcaseth, m_pf_coil_max), with the
    masses in kg, the case thickness in m and the heaviest coil in tonnes.
    """
    peak = c_pf_cs_coils_peak_ma[:n_pf_coils]
    turns = n_pf_coil_turns[:n_pf_coils]
    r_mid = r_pf_coil_middle[:n_pf_coils]

    area = (
        jnp.abs(peak * 1.0e6 / j_pf_coil_wp_peak[:n_pf_coils]) * pf_current_safety_factor
    )
    aturn = area / turns
    rll = 2.0 * jnp.pi * r_mid * turns
    volpf = aturn * rll

    m_conductor_pf = volpf * den_pf_conductor * (1.0 - f_a_pf_coil_void)

    forcepf = 0.5e6 * (b_pf_coil_peak + bpf2) * jnp.abs(peak) * r_mid
    areaspf = sigpfcf * forcepf / (sigpfcalw * 1.0e6)

    drpdz = (
        r_pf_coil_outer[:n_pf_coils]
        - r_pf_coil_inner[:n_pf_coils]
        + jnp.abs(z_pf_coil_upper[:n_pf_coils] - z_pf_coil_lower[:n_pf_coils])
    )
    pfcaseth_pf = 0.25 * (-drpdz + jnp.sqrt(drpdz * drpdz + 4.0 * areaspf))
    m_structure_pf = areaspf * 2.0 * jnp.pi * r_mid * den_steel

    m_pf_coil_max = jnp.max(1.0e-3 * (m_conductor_pf + m_structure_pf))
    return m_conductor_pf, m_structure_pf, pfcaseth_pf, m_pf_coil_max


def calculate_pf_coil_masses_no_central_solenoid(
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    n_pf_coil_turns,
    r_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    b_pf_coil_peak,
    bpf2,
    f_a_pf_coil_void,
    pf_current_safety_factor,
    sigpfcf,
    sigpfcalw,
    den_steel,
    den_pf_conductor,
    topology,
):
    """`calculate_pf_coil_masses` on a machine with no central solenoid.

    The CS steel and conductor masses are not computed, so the CS entries are absent.

    Returns (m_pf_coil_conductor, m_pf_coil_structure, pfcaseth, m_pf_coil_conductor_total,
    m_pf_coil_structure_total, m_pf_coil_max, ricpf): three per-coil arrays (kg, kg, m), then the
    totals (kg, kg, tonnes, MA).
    """
    (
        m_pf_coil_conductor,
        m_pf_coil_structure,
        pfcaseth,
        m_pf_coil_max,
    ) = _pf_coil_masses_per_coil(
        c_pf_cs_coils_peak_ma=c_pf_cs_coils_peak_ma,
        j_pf_coil_wp_peak=j_pf_coil_wp_peak,
        n_pf_coil_turns=n_pf_coil_turns,
        r_pf_coil_middle=r_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        b_pf_coil_peak=b_pf_coil_peak,
        bpf2=bpf2,
        f_a_pf_coil_void=f_a_pf_coil_void,
        pf_current_safety_factor=pf_current_safety_factor,
        sigpfcf=sigpfcf,
        sigpfcalw=sigpfcalw,
        den_steel=den_steel,
        den_pf_conductor=den_pf_conductor,
        n_pf_coils=topology.n_pf_coils,
    )
    return (
        m_pf_coil_conductor,
        m_pf_coil_structure,
        pfcaseth,
        jnp.sum(m_pf_coil_conductor),
        jnp.sum(m_pf_coil_structure),
        m_pf_coil_max,
        jnp.sum(jnp.abs(c_pf_cs_coils_peak_ma[: topology.n_cs_pf_coils])),
    )


def calculate_pf_coil_masses(
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    n_pf_coil_turns,
    r_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    b_pf_coil_peak,
    bpf2,
    f_a_pf_coil_void,
    pf_current_safety_factor,
    sigpfcf,
    sigpfcalw,
    den_steel,
    den_pf_conductor,
    den_cs_conductor,
    a_cs_poloidal,
    f_a_cs_turn_steel,
    f_a_cs_void,
    topology,
):
    """Conductor and steel mass of every coil, and the totals (kg, tonnes).

    Parameters
    ----------
    c_pf_cs_coils_peak_ma :
        Peak current in each coil (MA), seven entries.
    j_pf_coil_wp_peak, pf_current_safety_factor :
        As for `calculate_pf_coil_sizes`.
    n_pf_coil_turns :
        Turns in each coil, seven entries.
    r_pf_coil_middle, r_pf_coil_inner, r_pf_coil_outer, z_pf_coil_upper, z_pf_coil_lower :
        Coil centre and edges (m), seven entries.
    b_pf_coil_peak, bpf2 :
        Field at the inner and outer edge of each PF coil (T), six entries.
    f_a_pf_coil_void :
        Void fraction of each PF coil's winding pack, six entries.
    sigpfcf :
        Fraction of the JxB hoop force carried by the steel case.
    sigpfcalw :
        Allowable stress in that case (MPa).
    den_steel :
        Steel density (kg/m^3).
    den_pf_conductor, den_cs_conductor :
        Superconductor density (kg/m^3).
    a_cs_poloidal, f_a_cs_turn_steel, f_a_cs_void :
        CS poloidal cross-section (m^2), its steel fraction and its void fraction.
    topology :
        The PF coil topology (with a central solenoid): its `n_pf_coils` and `cs_index` pick the rows.

    Returns
    -------
    tuple
        (m_pf_coil_conductor, m_pf_coil_structure, pfcaseth, m_pf_coil_conductor_total,
        m_pf_coil_structure_total, m_pf_coil_max, ricpf, a_cs_steel_poloidal, a_cs_cable_space).

    Note: `itr_sum` is not produced. PROCESS reads the previous pass's CS turn count for it, which
    this graph does not model.
    """
    (
        m_conductor_pf,
        m_structure_pf,
        pfcaseth_pf,
        m_pf_coil_max,
    ) = _pf_coil_masses_per_coil(
        c_pf_cs_coils_peak_ma=c_pf_cs_coils_peak_ma,
        j_pf_coil_wp_peak=j_pf_coil_wp_peak,
        n_pf_coil_turns=n_pf_coil_turns,
        r_pf_coil_middle=r_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        b_pf_coil_peak=b_pf_coil_peak,
        bpf2=bpf2,
        f_a_pf_coil_void=f_a_pf_coil_void,
        pf_current_safety_factor=pf_current_safety_factor,
        sigpfcf=sigpfcf,
        sigpfcalw=sigpfcalw,
        den_steel=den_steel,
        den_pf_conductor=den_pf_conductor,
        n_pf_coils=topology.n_pf_coils,
    )

    cs = topology.cs_index
    r_cs_middle = r_pf_coil_middle[cs]
    a_cs_steel_poloidal = f_a_cs_turn_steel * a_cs_poloidal
    pfcaseth_cs = 0.25 * a_cs_steel_poloidal / z_pf_coil_upper[cs]
    m_structure_cs = a_cs_steel_poloidal * 2.0 * jnp.pi * r_cs_middle * den_steel

    a_cs_cable_space_raw = a_cs_poloidal - a_cs_steel_poloidal
    da = _A_CS_CABLE_SPACE_FLOOR
    a_cs_cable_space = jnp.where(
        a_cs_cable_space_raw < da,
        da * da / (2.0 * da - a_cs_cable_space_raw),
        a_cs_cable_space_raw,
    )
    m_conductor_cs = (
        a_cs_cable_space
        * (1.0 - f_a_cs_void)
        * 2.0
        * jnp.pi
        * r_cs_middle
        * den_cs_conductor
    )

    m_pf_coil_conductor = jnp.concatenate([
        m_conductor_pf,
        jnp.atleast_1d(m_conductor_cs),
    ])
    m_pf_coil_structure = jnp.concatenate([
        m_structure_pf,
        jnp.atleast_1d(m_structure_cs),
    ])
    pfcaseth = jnp.concatenate([pfcaseth_pf, jnp.atleast_1d(pfcaseth_cs)])

    return (
        m_pf_coil_conductor,
        m_pf_coil_structure,
        pfcaseth,
        jnp.sum(m_pf_coil_conductor),
        jnp.sum(m_pf_coil_structure),
        m_pf_coil_max,
        jnp.sum(jnp.abs(c_pf_cs_coils_peak_ma)),
        a_cs_steel_poloidal,
        a_cs_cable_space,
    )


def calculate_pf_coil_sizes_no_central_solenoid(
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    c_pf_coil_turn_peak_input,
    r_pf_coil_middle,
    z_pf_coil_middle,
    pf_current_safety_factor,
    topology,
):
    """`calculate_pf_coil_sizes` on a machine with no CS: the PF coils alone, topology.n_pf_coils entries each."""
    require_central_solenoid(topology, False, "PFCoilSizesNoCentralSolenoid")
    return _pf_coil_sizes(
        c_pf_cs_coils_peak_ma, j_pf_coil_wp_peak, c_pf_coil_turn_peak_input, r_pf_coil_middle, z_pf_coil_middle,
        pf_current_safety_factor, topology,
    )


def calculate_pf_coil_masses_for_topology(
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    n_pf_coil_turns,
    r_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    b_pf_coil_peak,
    bpf2,
    f_a_pf_coil_void,
    pf_current_safety_factor,
    sigpfcf,
    sigpfcalw,
    den_steel,
    den_pf_conductor,
    den_cs_conductor,
    a_cs_poloidal,
    f_a_cs_turn_steel,
    f_a_cs_void,
    topology,
):
    """`PFCoilMasses`: the whole mass calculation, given the two conductor densities."""
    (
        m_conductor,
        m_structure,
        pfcaseth,
        m_conductor_total,
        m_structure_total,
        m_pf_coil_max,
        ricpf,
        a_cs_steel_poloidal,
        a_cs_cable_space,
    ) = calculate_pf_coil_masses(
        c_pf_cs_coils_peak_ma=c_pf_cs_coils_peak_ma,
        j_pf_coil_wp_peak=j_pf_coil_wp_peak,
        n_pf_coil_turns=n_pf_coil_turns,
        r_pf_coil_middle=r_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        b_pf_coil_peak=b_pf_coil_peak,
        bpf2=bpf2,
        f_a_pf_coil_void=f_a_pf_coil_void[: topology.n_pf_coils],
        pf_current_safety_factor=pf_current_safety_factor,
        sigpfcf=sigpfcf,
        sigpfcalw=sigpfcalw,
        den_steel=den_steel,
        den_pf_conductor=den_pf_conductor,
        den_cs_conductor=den_cs_conductor,
        a_cs_poloidal=a_cs_poloidal,
        f_a_cs_turn_steel=f_a_cs_turn_steel,
        f_a_cs_void=f_a_cs_void,
        topology=topology,
    )
    return (
        m_conductor,
        m_structure,
        pfcaseth,
        m_conductor_total,
        m_structure_total,
        m_pf_coil_max,
        ricpf,
        a_cs_steel_poloidal,
        a_cs_cable_space,
    )


def calculate_pf_coil_masses_no_central_solenoid_for_topology(
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    n_pf_coil_turns,
    r_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    b_pf_coil_peak,
    bpf2,
    f_a_pf_coil_void,
    pf_current_safety_factor,
    sigpfcf,
    sigpfcalw,
    den_steel,
    den_pf_conductor,
    topology,
):
    """`PFCoilMassesNoCentralSolenoid`: `calculate_pf_coil_masses_no_central_solenoid` for a topology."""
    (
        m_conductor,
        m_structure,
        pfcaseth,
        m_conductor_total,
        m_structure_total,
        m_pf_coil_max,
        ricpf,
    ) = calculate_pf_coil_masses_no_central_solenoid(
        c_pf_cs_coils_peak_ma=c_pf_cs_coils_peak_ma,
        j_pf_coil_wp_peak=j_pf_coil_wp_peak,
        n_pf_coil_turns=n_pf_coil_turns,
        r_pf_coil_middle=r_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        b_pf_coil_peak=b_pf_coil_peak,
        bpf2=bpf2,
        f_a_pf_coil_void=f_a_pf_coil_void,
        pf_current_safety_factor=pf_current_safety_factor,
        sigpfcf=sigpfcf,
        sigpfcalw=sigpfcalw,
        den_steel=den_steel,
        den_pf_conductor=den_pf_conductor,
        topology=topology,
    )
    return (
        m_conductor,
        m_structure,
        pfcaseth,
        m_conductor_total,
        m_structure_total,
        m_pf_coil_max,
        ricpf,
    )


