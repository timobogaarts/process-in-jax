"""Pure functions for the mutual and self inductances of the PF coils, the CS and the plasma."""

import jax
import jax.numpy as jnp

from processax.process.models.pfcoil.fields import calculate_b_field_at_point
from processax.process.models import constants

RMU0 = constants.RMU0
"""Vacuum permeability (H/m)."""


NOH_PAD = 64
"""Length of the CS segment arrays. Fixed at NOH_PAD (64); an `active` mask selects the noh segments in use."""


_DELTAR_FLOOR = 1.0e-6
"""Stands in for the CS thickness when it is thinner than one segment, so the square root stays real."""


_PF_SELF_INDUCTANCE_OFFSET = 1.75
"""The -1.75 constant in the PF coil self-inductance (thin-ring result for an equivalent circular cross-section)."""


def _mutual_inductances(r_loop, z_loop, r_test, z_test):
    """Mutual inductance between each loop and a filament at the test point (H).

    Loop and test roles are swapped relative to `induct` so that many one-loop calls become one batched call.
    """
    ind, _br, _bz, _psi = calculate_b_field_at_point(
        r_current_loop=r_loop,
        z_current_loop=z_loop,
        c_current_loop=jnp.zeros_like(jnp.asarray(r_loop)),
        r_test_point=r_test,
        z_test_point=z_test,
    )
    return ind


_mutual_inductances_over_test_points = jax.vmap(
    _mutual_inductances, in_axes=(None, None, 0, 0)
)
"""`_mutual_inductances` batched over the test point, with one loop set held fixed."""


_mutual_inductances_over_loop_sets = jax.vmap(
    _mutual_inductances, in_axes=(0, None, None, None)
)
"""`_mutual_inductances` batched over the loop set, with one test point held fixed."""


def calculate_solenoid_self_inductance(a, b, c, n):
    """Self inductance of a multi-layer solenoid by Bunet's formula (H).

    Parameters
    ----------
    a :
        Mean radius of the coil (m).
    b :
        Length of the coil (m).
    c :
        Radial winding thickness (m).
    n :
        Number of turns.

    Notes
    -----
    Guarded at a == 0: the value is the limit 0 and the derivative is 0.
    """
    at_zero = a == 0.0  # noqa: RUF069
    safe_a = jnp.where(at_zero, 1.0, a)
    inductance = (
        (1.0e-6 / 0.0254)
        * safe_a**2
        * n**2
        / (9.0 * safe_a + 10.0 * b + 8.4 * c + 3.2 * c * b / safe_a)
    )
    return jnp.where(at_zero, 0.0, inductance)


def _cs_segments(z_cs_half, dr_cs_edges, r_cs_middle):
    """The CS pancake segments: (noh, delzoh, zoh, roh, active).

    noh = ceil(2 * z / dr) is clipped into [1, NOH_PAD]. It is a float and piecewise constant, so its
    derivative is zero except at steps. `active` masks the padding out of the sums.
    """
    ratio = 2.0 * z_cs_half / dr_cs_edges
    noh = jnp.clip(jnp.ceil(ratio), 1.0, float(NOH_PAD))
    delzoh = 2.0 * z_cs_half / noh
    index = jnp.arange(NOH_PAD)
    return (
        noh,
        delzoh,
        z_cs_half - delzoh * (0.5 + index),
        jnp.full(NOH_PAD, r_cs_middle),
        index < noh,
    )


def calculate_pf_cs_plasma_inductances(
    rmajor,
    ind_plasma,
    dr_cs,
    r_cs_middle,
    r_pf_coil_middle,
    z_pf_coil_middle,
    r_pf_coil_inner,
    r_pf_coil_outer,
    z_pf_coil_upper,
    z_pf_coil_lower,
    n_pf_coil_turns,
    topology,
):
    """Mutual and self inductance matrix (H) of the PF coils, the CS and the plasma.

    Returns `ind_pf_cs_plasma_mutual`, (plasma_index + 1, plasma_index + 1): the PF coils, the CS and the plasma.

    Parameters
    ----------
    rmajor :
        Plasma major radius (m).
    ind_plasma :
        Plasma self inductance (H).
    dr_cs :
        CS radial thickness (m).
    r_cs_middle :
        CS mean radius (m).
    r_pf_coil_middle, z_pf_coil_middle :
        Coil centres (m), `topology.n_cs_pf_coils` entries: the PF coils then the CS.
    r_pf_coil_inner, r_pf_coil_outer, z_pf_coil_upper, z_pf_coil_lower :
        Coil edges (m), one per coil.
    n_pf_coil_turns :
        Turns in each coil.
    topology :
        The PF coil topology (with a central solenoid).
    """
    n_pf_coils = topology.n_pf_coils
    n_groups = topology.n_pf_coil_groups
    plasma, cs = topology.plasma_index, topology.cs_index
    ind = jnp.zeros((plasma + 1, plasma + 1))

    z_cs_half = z_pf_coil_upper[cs]
    noh, delzoh, zoh, roh, active = _cs_segments(
        z_cs_half=z_cs_half,
        dr_cs_edges=r_pf_coil_outer[cs] - r_pf_coil_inner[cs],
        r_cs_middle=r_cs_middle,
    )

    # deltar needs dr_cs >= delzoh; below that a small positive value is substituted.
    # The double jnp.where keeps the untaken branch's sqrt argument positive, so no nan reaches the tangent.
    wide_enough = dr_cs >= delzoh
    radicand = (dr_cs**2 - delzoh**2) / 12.0
    deltar = jnp.where(
        wide_enough,
        jnp.sqrt(jnp.where(wide_enough, radicand, 1.0)),
        _DELTAR_FLOOR,
    )

    reqv = roh * (1.0 + delzoh**2 / (24.0 * roh**2))

    # Loop and test roles swapped (see _mutual_inductances).
    xc_in, xc_out = _mutual_inductances_over_loop_sets(
        jnp.stack([reqv - deltar, reqv + deltar]), zoh, rmajor, 0.0
    )
    xohpl = jnp.sum(jnp.where(active, 0.5 * (xc_in + xc_out), 0.0))

    ind_cs_plasma = xohpl / noh * n_pf_coil_turns[cs]
    ind = ind.at[plasma, cs].set(ind_cs_plasma)
    ind = ind.at[cs, plasma].set(ind_cs_plasma)

    ind = ind.at[plasma, plasma].set(ind_plasma)

    last_of_group = [topology.last_coil_of_group(g) for g in range(n_groups)]
    xpfpl = _mutual_inductances(
        jnp.stack([r_pf_coil_middle[c] for c in last_of_group]),
        jnp.stack([z_pf_coil_middle[c] for c in last_of_group]),
        rmajor,
        0.0,
    )
    plasma_column = (
        jnp.stack([
            xpfpl[group] for group in range(n_groups) for _ in topology.coils_of_group(group)
        ])
        * n_pf_coil_turns[:n_pf_coils]
    )
    ind = ind.at[:n_pf_coils, plasma].set(plasma_column)
    ind = ind.at[plasma, :n_pf_coils].set(plasma_column)

    ind = ind.at[cs, cs].set(
        calculate_solenoid_self_inductance(
            a=r_cs_middle,
            b=2.0 * z_cs_half,
            c=r_pf_coil_outer[cs] - r_pf_coil_inner[cs],
            n=n_pf_coil_turns[cs],
        )
    )

    # CS filaments seen from each group's representative coil, one batched call.
    targets = jnp.asarray(last_of_group)
    xohpf = jnp.sum(
        jnp.where(
            active[None, :],
            _mutual_inductances_over_test_points(
                roh, zoh, r_pf_coil_middle[targets], z_pf_coil_middle[targets]
            ),
            0.0,
        ),
        axis=1,
    )
    xohpf_of_coil = jnp.stack([
        xohpf[group] for group in range(n_groups) for _ in topology.coils_of_group(group)
    ])
    cs_column = (
        xohpf_of_coil * n_pf_coil_turns[:n_pf_coils] * n_pf_coil_turns[cs] / noh
    )
    ind = ind.at[:n_pf_coils, cs].set(cs_column)
    ind = ind.at[cs, :n_pf_coils].set(cs_column)

    # Self pairs are computed and then overwritten by the thin-ring diagonal below.
    r_coils = r_pf_coil_middle[:n_pf_coils]
    z_coils = z_pf_coil_middle[:n_pf_coils]
    turns = n_pf_coil_turns[:n_pf_coils]
    xc = _mutual_inductances_over_test_points(r_coils, z_coils, r_coils, z_coils)

    rl = jnp.abs(z_pf_coil_upper[:n_pf_coils] - z_pf_coil_lower[:n_pf_coils]) / jnp.sqrt(
        jnp.pi
    )
    block = (
        (xc * turns[None, :] * turns[:, None])
        .at[jnp.diag_indices(n_pf_coils)]
        .set(
            RMU0
            * turns**2
            * r_coils
            * (jnp.log(8.0 * r_coils / rl) - _PF_SELF_INDUCTANCE_OFFSET)
        )
    )
    return ind.at[:n_pf_coils, :n_pf_coils].set(block)


def calculate_pf_plasma_inductances_no_central_solenoid(
    rmajor,
    ind_plasma,
    r_pf_coil_middle,
    z_pf_coil_middle,
    z_pf_coil_upper,
    z_pf_coil_lower,
    n_pf_coil_turns,
    topology,
):
    """Mutual and self inductance matrix (H) on a machine with no central solenoid.

    Returns `ind_pf_cs_plasma_mutual`, (plasma_index + 1, plasma_index + 1): the PF coils then the plasma. The CS terms and the CS radial thickness are absent.

    Parameters
    ----------
    rmajor :
        Plasma major radius (m).
    ind_plasma :
        Plasma self inductance (H).
    r_pf_coil_middle, z_pf_coil_middle :
        Coil centres (m), topology.n_cs_pf_coils entries (all PF coils).
    z_pf_coil_upper, z_pf_coil_lower :
        Coil upper and lower edges (m).
    n_pf_coil_turns :
        Turns in each coil.
    """
    plasma = topology.plasma_index
    ind = jnp.zeros((plasma + 1, plasma + 1))
    n_pf_coils = topology.n_pf_coils

    ind = ind.at[plasma, plasma].set(ind_plasma)

    last_of_group = [
        topology.last_coil_of_group(group) for group in range(topology.n_pf_coil_groups)
    ]
    xpfpl = _mutual_inductances(
        jnp.stack([r_pf_coil_middle[c] for c in last_of_group]),
        jnp.stack([z_pf_coil_middle[c] for c in last_of_group]),
        rmajor,
        0.0,
    )
    plasma_column = (
        jnp.stack([
            xpfpl[group]
            for group in range(topology.n_pf_coil_groups)
            for _ in topology.coils_of_group(group)
        ])
        * n_pf_coil_turns
    )
    ind = ind.at[:n_pf_coils, plasma].set(plasma_column)
    ind = ind.at[plasma, :n_pf_coils].set(plasma_column)

    r_coils = r_pf_coil_middle
    z_coils = z_pf_coil_middle
    turns = n_pf_coil_turns
    xc = _mutual_inductances_over_test_points(r_coils, z_coils, r_coils, z_coils)

    rl = jnp.abs(z_pf_coil_upper - z_pf_coil_lower) / jnp.sqrt(jnp.pi)
    return ind.at[:n_pf_coils, :n_pf_coils].set(
        (xc * turns[None, :] * turns[:, None])
        .at[jnp.diag_indices(n_pf_coils)]
        .set(
            RMU0
            * turns**2
            * r_coils
            * (jnp.log(8.0 * r_coils / rl) - _PF_SELF_INDUCTANCE_OFFSET)
        )
    )


