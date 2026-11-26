"""Pure functions for PF/CS volt-second accounting: per-turn coil currents and volt-seconds."""

import jax.numpy as jnp


def calculate_pf_coil_turn_currents(
    f_c_pf_cs_peak_time_array,
    c_pf_coil_turn_peak_input,
    c_pf_cs_coils_peak_ma,
    plasma_current,
    topology,
):
    """Per-turn current of every circuit at the six waveform time points (A).

    The rows are the PF coils, then the CS if the topology has one, then the plasma (at `topology.plasma_index`).

    Parameters
    ----------
    f_c_pf_cs_peak_time_array :
        Waveform fraction per coil per time point (n_cs_pf_coils x 6).
    c_pf_coil_turn_peak_input :
        Input peak current per turn for each PF coil and the CS (A).
    c_pf_cs_coils_peak_ma :
        Peak current of each circuit (MA); only its sign is used.
    plasma_current :
        Plasma current (A).

    Returns
    -------
    :
        Per-turn current of each circuit, plasma row last (plasma_index + 1 x 6, A).
    """
    per_turn = (
        f_c_pf_cs_peak_time_array
        * jnp.copysign(c_pf_coil_turn_peak_input, c_pf_cs_coils_peak_ma)[:, None]
    )
    plasma_row = plasma_current * jnp.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    return jnp.concatenate([per_turn, plasma_row[None, :]], axis=0)


def calculate_pf_volt_seconds_no_central_solenoid(
    ind_pf_cs_plasma_mutual,
    c_pf_coil_turn,
    topology,
):
    """Volt-second capability of the PF/CS system with no central solenoid (Wb).

    Returns (burn, pulse) totals over the PF circuits only.
    """
    n = topology.n_pf_coils
    ind_plasma = ind_pf_cs_plasma_mutual[topology.plasma_index, :]

    vs_ramp = jnp.sum(ind_plasma[:n] * (c_pf_coil_turn[:n, 2] - c_pf_coil_turn[:n, 1]))
    vs_burn = jnp.sum(ind_plasma[:n] * (c_pf_coil_turn[:n, 4] - c_pf_coil_turn[:n, 2]))
    return vs_burn, vs_ramp + vs_burn


def calculate_pf_cs_volt_seconds(
    ind_pf_cs_plasma_mutual, c_pf_coil_turn, topology
):
    """Volt-second capability of the PF/CS system linked to the plasma (Wb).

    Returns (burn, pulse). Per circuit i, ramp_i = M[plasma, i] * (c_turn[i, 2] - c_turn[i, 1]) and
    burn_i = M[plasma, i] * (c_turn[i, 4] - c_turn[i, 2]), summed over the six PF circuits and the CS.
    The burn total is negative on this machine.

    Parameters
    ----------
    ind_pf_cs_plasma_mutual :
        Mutual-inductance matrix (H, plasma_index + 1 square); only the plasma row is read.
    c_pf_coil_turn :
        Per-turn circuit currents at the six time points (A).
    topology :
        The PF coil topology (with a central solenoid).
    """
    n_pf_coils, cs = topology.n_pf_coils, topology.cs_index
    ind_plasma = ind_pf_cs_plasma_mutual[topology.plasma_index, :]

    vs_pf_coils_total_ramp = jnp.sum(
        ind_plasma[:n_pf_coils]
        * (c_pf_coil_turn[:n_pf_coils, 2] - c_pf_coil_turn[:n_pf_coils, 1])
    )
    vs_cs_ramp = ind_plasma[cs] * (
        c_pf_coil_turn[cs, 2] - c_pf_coil_turn[cs, 1]
    )
    vs_cs_pf_total_ramp = vs_cs_ramp + vs_pf_coils_total_ramp

    vs_cs_burn = ind_plasma[cs] * (
        c_pf_coil_turn[cs, 4] - c_pf_coil_turn[cs, 2]
    )
    vs_pf_coils_total_burn = jnp.sum(
        ind_plasma[:n_pf_coils]
        * (c_pf_coil_turn[:n_pf_coils, 4] - c_pf_coil_turn[:n_pf_coils, 2])
    )
    vs_cs_pf_total_burn = vs_cs_burn + vs_pf_coils_total_burn

    vs_cs_pf_total_pulse = vs_cs_pf_total_ramp + vs_cs_pf_total_burn
    return vs_cs_pf_total_burn, vs_cs_pf_total_pulse


