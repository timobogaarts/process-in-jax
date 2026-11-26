"""Stellarator auxiliary heating: ECRH and lower-hybrid power splits, injected power, beam current and fusion gain."""

import jax.numpy as jnp

_ZERO_DIVISION_GUARD_MW = 1e-8
"""Beam power below this is treated as exactly zero."""


_Q_DEGENERATE_GUARD_MW = 1e-6
"""Fusion-gain denominator below this gives `big_q_plasma = 1e18` instead of a division."""


_Q_DEGENERATE_VALUE = 1e18


def calculate_ecrh_heating(p_hcd_primary_extra_heat_mw, eta_ecrh_injector_wall_plug):
    """Auxiliary power split (MW) for ECRH: injected total, ion and electron power, wall-plug efficiency and electric power."""
    p_hcd_ecrh_injected_total_mw = p_hcd_primary_extra_heat_mw
    p_hcd_injected_ions_mw = 0.0
    p_hcd_injected_electrons_mw = p_hcd_ecrh_injected_total_mw
    eta_hcd_primary_injector_wall_plug = eta_ecrh_injector_wall_plug
    p_hcd_electric_total_mw = (
        p_hcd_injected_ions_mw + p_hcd_injected_electrons_mw
    ) / eta_hcd_primary_injector_wall_plug

    return (
        p_hcd_ecrh_injected_total_mw,
        p_hcd_injected_ions_mw,
        p_hcd_injected_electrons_mw,
        eta_hcd_primary_injector_wall_plug,
        p_hcd_electric_total_mw,
    )


def calculate_lowhyb_heating(p_hcd_primary_extra_heat_mw, eta_lowhyb_injector_wall_plug):
    """Auxiliary power split (MW) for lower-hybrid heating; the same shape as the ECRH split."""
    p_hcd_lowhyb_injected_total_mw = p_hcd_primary_extra_heat_mw
    p_hcd_injected_ions_mw = 0.0
    p_hcd_injected_electrons_mw = p_hcd_lowhyb_injected_total_mw
    eta_hcd_primary_injector_wall_plug = eta_lowhyb_injector_wall_plug
    p_hcd_electric_total_mw = (
        p_hcd_injected_ions_mw + p_hcd_injected_electrons_mw
    ) / eta_hcd_primary_injector_wall_plug

    return (
        p_hcd_lowhyb_injected_total_mw,
        p_hcd_injected_ions_mw,
        p_hcd_injected_electrons_mw,
        eta_hcd_primary_injector_wall_plug,
        p_hcd_electric_total_mw,
    )


def calculate_injected_power_total(p_hcd_injected_electrons_mw, p_hcd_injected_ions_mw):
    """Total injected heating and current-drive power (MW)."""
    return p_hcd_injected_electrons_mw + p_hcd_injected_ions_mw


def calculate_beam_current(p_hcd_beam_injected_total_mw, e_beam_kev):
    """Neutral beam current (A). ECRH and lower-hybrid callers pass zero beam power."""
    return jnp.where(
        jnp.abs(p_hcd_beam_injected_total_mw) > _ZERO_DIVISION_GUARD_MW,
        1e-3 * (p_hcd_beam_injected_total_mw * 1e6) / e_beam_kev,
        0.0,
    )


def calculate_fusion_gain(
    p_fusion_total_mw,
    p_hcd_injected_total_mw,
    p_beam_orbit_loss_mw,
    p_plasma_ohmic_mw,
):
    """Fusion gain factor Q (dimensionless). ECRH and lower-hybrid callers pass zero beam orbit loss."""
    denominator = p_hcd_injected_total_mw + p_beam_orbit_loss_mw + p_plasma_ohmic_mw
    degenerate = jnp.abs(denominator) < _Q_DEGENERATE_GUARD_MW
    # The inner jnp.where keeps the untaken arm finite under reverse-mode AD.
    safe_denominator = jnp.where(degenerate, 1.0, denominator)
    return jnp.where(
        degenerate,
        _Q_DEGENERATE_VALUE,
        p_fusion_total_mw / safe_denominator,
    )
