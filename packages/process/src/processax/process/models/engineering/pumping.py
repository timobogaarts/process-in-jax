"""Coolant-hydraulics formulas: Reynolds number, Haaland friction factor and Gnielinski heat-transfer coefficient.

No tracked input reaches these. `CoolantType`, the CoolProp fluid-name lookup, is not implemented.
"""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow, safe_sqrt

__all__ = [
    "calculate_reynolds_number",
    "darcy_friction_haaland",
    "gnielinski_heat_transfer_coefficient",
]


def calculate_reynolds_number(*, den_coolant, vel_coolant, radius_channel, visc_coolant):
    """Reynolds number (dimensionless) for flow in a pipe. For a non-circular duct, `radius_channel` is half the hydraulic diameter."""
    diameter = 2.0 * radius_channel
    return den_coolant * vel_coolant * diameter / visc_coolant


def darcy_friction_haaland(*, reynolds, roughness_channel, radius_channel):
    """Darcy friction factor (dimensionless) from the Haaland equation, an explicit approximation to Colebrook-White.

    Valid for turbulent flow. There is no domain guard, as in PROCESS.
    """
    # Bracketed term in the Haaland equation.
    bracket = (roughness_channel / radius_channel / 3.7) ** 1.11 + 6.9 / reynolds

    return (1.8 * jnp.log10(bracket)) ** (-2)


def gnielinski_heat_transfer_coefficient(
    *,
    mflux_coolant,
    den_coolant,
    radius_channel,
    heatcap_coolant,
    visc_coolant,
    thermcond_coolant,
    roughness_channel,
):
    """Heat transfer coefficient (W/m^2/K) from the Gnielinski correlation.

    Valid for `3000 < Re < 5e6` and `0.5 < Pr < 2000`. Outside that range no error is raised.
    """
    # Pipe diameter (m).
    diameter = 2.0 * radius_channel

    # Flow velocity (m/s).
    vel_coolant = mflux_coolant / den_coolant

    reynolds = calculate_reynolds_number(
        den_coolant=den_coolant,
        vel_coolant=vel_coolant,
        radius_channel=diameter / 2,
        visc_coolant=visc_coolant,
    )

    # Prandtl number.
    pr = heatcap_coolant * visc_coolant / thermcond_coolant

    f = darcy_friction_haaland(
        reynolds=reynolds,
        roughness_channel=roughness_channel,
        radius_channel=radius_channel,
    )

    # Nusselt number.
    nusselt = (
        (f / 8.0)
        * (reynolds - 1000.0)
        * pr
        / (1.0 + 12.7 * safe_sqrt(f / 8.0) * (safe_pow(pr, 2.0 / 3.0) - 1.0))
    )

    return nusselt * thermcond_coolant / (2.0 * radius_channel)
