"""PF coil power supplies: MVA, power and energy requirements of the PF coil system.

Tokamak only: a stellarator has no PF coil system, so its power namespace slot is None.
"""

import jax.numpy as jnp


def coils_in_group_with_cs(topology):
    """Number of coils in each PF group, with the central solenoid's own group appended if present."""
    if topology.has_central_solenoid:
        return (*topology.n_pf_coils_in_group, 1)
    return topology.n_pf_coils_in_group


def group_circuit_index(coils_in_group):
    """Index of the last coil of each group, the circuit at which per-group quantities are evaluated."""
    return tuple(
        sum(coils_in_group[: group + 1]) - 1 for group in range(len(coils_in_group))
    )


N_PF_ACTIVE_POINTS = 6
"""Number of PF active points: the six cumulative times `t0..t5`, i.e.
`total_pulse_cumulative[:-1]`, dropping the end of dwell."""

N_PF_ACTIVE_INTERVALS = N_PF_ACTIVE_POINTS - 1
"""Five intervals, and the length of `.pf_power.poloidalpower`."""

PF_BUS_CURRENT_DENSITY_A_PER_CM2 = 100.0
"""Current density the aluminium PF bussing is sized at (A/cm^2)."""

VPFSKV_KV = 20.0
"""`.pf_power.vpfskv`, "PF coil voltage (kV)". A fixed value, not an input."""

PFCKTS_SPARE_CIRCUITS = 6.0
"""`pfckts = (n_pf_cs_plasma_circuits - 2) + 6`. The `- 2` drops the plasma circuit
and one more; the `+ 6` is spares."""

POLOIDAL_POWER_SENTINEL_W = 9.9e9
"""Flag stored in `poloidalpower[k]` when interval `k` is shorter than one second. A
flag value in a real field, so it is reproduced rather than smoothed."""

MIN_INTERVAL_S = 1.0
"""The one-second threshold that both `poloidalpower`'s sentinel and the flat-top
denominator test against."""


def _pf_bus_and_coil_resistances(
    *,
    pfbusl,
    c_pf_coil_turn_peak_input,
    rhopfbus,
    rho_pf_coil,
    r_pf_coil_middle,
    j_pf_coil_wp_peak,
    f_a_pf_coil_void,
    c_pf_cs_coils_peak_ma,
    c_pf_cs_coil_pulse_end_ma,
    n_pf_coil_turns,
    topology,
):
    """Per-group bus and coil resistances (ohm), and the summed peak resistive circuit power (kW)."""
    coils_in_group = coils_in_group_with_cs(topology)
    circuit_index = group_circuit_index(coils_in_group)
    res_pf_bus = []
    res_pf_circuit_total = []
    p_pf_circuit_resistive_peak = []
    for group in range(len(coils_in_group)):
        ic = circuit_index[group]
        albusa = (
            jnp.abs(c_pf_coil_turn_peak_input[ic]) / PF_BUS_CURRENT_DENSITY_A_PER_CM2
        )
        bus = rhopfbus * pfbusl / (albusa / 10000.0)

        coil = (
            rho_pf_coil
            * 2.0
            * jnp.pi
            * r_pf_coil_middle[ic]
            * jnp.abs(
                j_pf_coil_wp_peak[ic]
                / ((1.0 - f_a_pf_coil_void[ic]) * 1.0e6 * c_pf_cs_coils_peak_ma[ic])
            )
            * n_pf_coil_turns[ic] ** 2
            * coils_in_group[group]
        )
        total = coil + bus

        cptburn = (
            c_pf_coil_turn_peak_input[ic]
            * c_pf_cs_coil_pulse_end_ma[ic]
            / c_pf_cs_coils_peak_ma[ic]
        )
        v_peak = jnp.abs(cptburn) * total
        res_pf_bus.append(bus)
        res_pf_circuit_total.append(total)
        p_pf_circuit_resistive_peak.append(1.0e-6 * v_peak * jnp.abs(cptburn))

    return (
        jnp.stack(res_pf_bus),
        jnp.stack(res_pf_circuit_total),
        1.0e3 * sum(p_pf_circuit_resistive_peak),
    )


def _pf_loss_power_supply_j(
    *, interval, c_pf_coil_turn, ind_pf_cs_plasma_mutual, f_p_pf_psu_loss, topology
):
    """Power supply conversion loss over one interval (J)."""
    n_circuits = topology.plasma_index + 1
    current = c_pf_coil_turn
    delta = current[:, interval + 1] - current[:, interval]
    c_sum = current[:, interval + 1] + current[:, interval]
    coupling = ind_pf_cs_plasma_mutual[: n_circuits - 1]

    delta_flux = coupling @ delta
    return jnp.sum(0.5 * f_p_pf_psu_loss * jnp.abs(c_sum[: n_circuits - 1] * delta_flux))


def _pf_loss_busbar_j(
    *, interval, dt_pulse_phase_s, c_pf_coil_turn, res_pf_bus, topology
):
    """Busbar resistive loss over one interval (J)."""
    circuit_index = jnp.asarray(group_circuit_index(coils_in_group_with_cs(topology)))
    representative = c_pf_coil_turn[circuit_index]
    c_mean = 0.5 * (representative[:, interval + 1] + representative[:, interval])
    return jnp.sum(dt_pulse_phase_s * c_mean**2 * res_pf_bus[: circuit_index.shape[0]])


def _pf_loss_interval_total_j(
    *,
    interval,
    dt_pulse_phase_s,
    poloidalenergy,
    f_p_pf_energy_store_loss,
    f_p_pf_psu_loss,
    c_pf_coil_turn,
    ind_pf_cs_plasma_mutual,
    res_pf_bus,
    topology,
):
    """Stored energy, power supply and busbar loss over one interval (J); zero for a non-positive interval."""
    e_delta = poloidalenergy[interval + 1] - poloidalenergy[interval]
    total = (
        f_p_pf_energy_store_loss * jnp.abs(e_delta)
        + _pf_loss_power_supply_j(
            interval=interval,
            c_pf_coil_turn=c_pf_coil_turn,
            ind_pf_cs_plasma_mutual=ind_pf_cs_plasma_mutual,
            f_p_pf_psu_loss=f_p_pf_psu_loss,
            topology=topology,
        )
        + _pf_loss_busbar_j(
            interval=interval,
            dt_pulse_phase_s=dt_pulse_phase_s,
            c_pf_coil_turn=c_pf_coil_turn,
            res_pf_bus=res_pf_bus,
            topology=topology,
        )
    )
    return jnp.where(dt_pulse_phase_s <= 0.0, 0.0, total)


def calculate_pf_coil_power_supplies(
    rmajor,
    c_pf_coil_turn_peak_input,
    rhopfbus,
    rho_pf_coil,
    r_pf_coil_middle,
    j_pf_coil_wp_peak,
    f_a_pf_coil_void,
    c_pf_cs_coils_peak_ma,
    c_pf_cs_coil_pulse_end_ma,
    n_pf_coil_turns,
    c_pf_coil_turn,
    ind_pf_cs_plasma_mutual,
    f_p_pf_energy_store_loss,
    f_p_pf_psu_loss,
    etapsu,
    p_plasma_ohmic_mw,
    t_plant_pulse_coil_precharge,
    t_plant_pulse_plasma_current_ramp_up,
    t_plant_pulse_fusion_ramp,
    t_plant_pulse_burn,
    t_plant_pulse_plasma_current_ramp_down,
    topology,
):
    """PF coil system MVA, power and energy requirements.

    Parameters
    ----------
    rmajor : Plasma major radius (m).
    c_pf_coil_turn_peak_input : Peak current per turn of each coil (A).
    c_pf_coil_turn : Current per turn of each circuit at the six pulse times (A).
    c_pf_cs_coils_peak_ma, c_pf_cs_coil_pulse_end_ma : Peak and end-of-pulse coil current (MA).
    ind_pf_cs_plasma_mutual : Mutual inductance matrix of the circuits (H).
    etapsu : Efficiency of the ohmic-heating power supply.
    p_plasma_ohmic_mw : Ohmic heating power delivered to the plasma (MW).
    t_plant_pulse_* : Durations of the five pulse phases (s).

    Returns
    -------
    tuple
        (srcktpm, poloidalpower, ensxpfm, peakpoloidalpower, peakmva, vpfskv, pfckts,
        spfbusl, acptmax, spsmva, p_pf_electric_supplies_mw).
    """
    pfbusl = 8.0 * rmajor + 140.0

    res_pf_bus, res_pf_circuit_total, srcktpm = _pf_bus_and_coil_resistances(
        pfbusl=pfbusl,
        c_pf_coil_turn_peak_input=c_pf_coil_turn_peak_input,
        rhopfbus=rhopfbus,
        rho_pf_coil=rho_pf_coil,
        r_pf_coil_middle=r_pf_coil_middle,
        j_pf_coil_wp_peak=j_pf_coil_wp_peak,
        f_a_pf_coil_void=f_a_pf_coil_void,
        c_pf_cs_coils_peak_ma=c_pf_cs_coils_peak_ma,
        c_pf_cs_coil_pulse_end_ma=c_pf_cs_coil_pulse_end_ma,
        n_pf_coil_turns=n_pf_coil_turns,
        topology=topology,
    )
    coils_in_group = coils_in_group_with_cs(topology)
    n_circuits = topology.plasma_index + 1

    delktim = t_plant_pulse_plasma_current_ramp_up

    n_coils = sum(coils_in_group)
    group_of_coil = [group for group, n in enumerate(coils_in_group) for _ in range(n)]
    res_per_coil = jnp.stack([res_pf_circuit_total[group] for group in group_of_coil])

    coupling = ind_pf_cs_plasma_mutual[:n_coils]
    c_circuit = c_pf_coil_turn[:, :N_PF_ACTIVE_POINTS]
    c_coil = c_pf_coil_turn[:n_coils, :N_PF_ACTIVE_POINTS]
    d_current = c_pf_coil_turn[:, 2] - c_pf_coil_turn[:, 1]

    vpfij = coupling * d_current / delktim
    vpfi = jnp.zeros(n_circuits).at[:n_coils].set(jnp.sum(vpfij, axis=1))
    powpfi = jnp.sum(vpfij * c_coil[:, 2, None] / 1.0e6)

    inductxcurrent = coupling @ c_circuit
    poloidalenergy = jnp.sum(0.5 * inductxcurrent * c_coil, axis=0)

    turns = n_pf_coil_turns
    powpfr = jnp.sum(turns * c_coil[:, 2] * res_per_coil / 1.0e6)
    powpfr2 = jnp.sum(turns * c_coil[:, 4] * res_per_coil / 1.0e6)

    t0 = 0.0
    t1 = t0 + t_plant_pulse_coil_precharge
    t2 = t1 + t_plant_pulse_plasma_current_ramp_up
    t3 = t2 + t_plant_pulse_fusion_ramp
    t4 = t3 + t_plant_pulse_burn
    t5 = t4 + t_plant_pulse_plasma_current_ramp_down
    pf_active_cumulative = [t0, t1, t2, t3, t4, t5]

    poloidalpower = []
    pfdissipation = []
    for interval in range(N_PF_ACTIVE_INTERVALS):
        dt = pf_active_cumulative[interval + 1] - pf_active_cumulative[interval]
        poloidalpower.append(
            jnp.where(
                jnp.abs(dt) > MIN_INTERVAL_S,
                (poloidalenergy[interval + 1] - poloidalenergy[interval])
                / jnp.where(dt == 0.0, 1.0, dt),
                POLOIDAL_POWER_SENTINEL_W,
            )
        )
        pfdissipation.append(
            _pf_loss_interval_total_j(
                interval=interval,
                dt_pulse_phase_s=dt,
                poloidalenergy=poloidalenergy,
                f_p_pf_energy_store_loss=f_p_pf_energy_store_loss,
                f_p_pf_psu_loss=f_p_pf_psu_loss,
                c_pf_coil_turn=c_pf_coil_turn,
                ind_pf_cs_plasma_mutual=ind_pf_cs_plasma_mutual,
                res_pf_bus=res_pf_bus,
                topology=topology,
            )
        )
    poloidalpower = jnp.stack(poloidalpower)

    # Mean dissipation is taken over the flat top, when electricity is generated.
    flat_top = pf_active_cumulative[4] - pf_active_cumulative[3]
    pfpowermw = (
        jnp.where(
            flat_top > MIN_INTERVAL_S,
            sum(pfdissipation) / jnp.where(flat_top == 0.0, 1.0, flat_top),
            0.0,
        )
        / 1.0e6
    )

    ensxpfm = 1.0e-6 * jnp.max(poloidalenergy)
    peakpoloidalpower = jnp.max(jnp.abs(poloidalpower)) / 1.0e6
    peakmva = jnp.maximum(powpfr + powpfi, powpfr2)

    pfckts = (n_circuits - 2) + PFCKTS_SPARE_CIRCUITS
    spfbusl = pfbusl * pfckts
    peak_turn_current = c_pf_coil_turn_peak_input
    spsmva = jnp.sum(1.0e-6 * jnp.abs(vpfi[: n_circuits - 1] * peak_turn_current))
    acptmax = jnp.sum(1.0e-3 * jnp.abs(peak_turn_current) / pfckts)

    # Wall-plug power in the ohmic-heating supply, on top of the energy-storage losses.
    wall_plug_ohmicmw = p_plasma_ohmic_mw * (1.0 / etapsu - 1.0)

    return (
        srcktpm,
        poloidalpower,
        ensxpfm,
        peakpoloidalpower,
        peakmva,
        VPFSKV_KV,
        pfckts,
        spfbusl,
        acptmax,
        spsmva,
        wall_plug_ohmicmw + pfpowermw,
    )


