"""Stellarator TF coil nuclear heating, from the 1990 ITER exponential-attenuation estimate."""

import jax.numpy as jnp

_FACT = (8.0, 8.0, 6.0, 4.0, 4.0)


_COEF = (10.3, 11.6, 7.08e5, 2.19e18, 3.33e-7)


_DECAY = (10.05, 17.61, 13.82, 13.24, 14.31, 13.26, 13.25)


_SECONDS_PER_FULL_POWER_YEAR = 3.154e7


def calculate_sc_tf_coil_nuclear_heating(
    dr_shld_inboard,
    dr_fw_inboard,
    dr_blkt_inboard,
    dr_shld_outboard,
    dr_fw_outboard,
    dr_blkt_outboard,
    dr_tf_wp_with_insulation,
    dx_tf_wp_insulation,
    pflux_fw_neutron_mw,
    tfsai,
    tfsao,
    dr_tf_plasma_case,
    f_t_plant_available,
    life_plant,
):
    """Nuclear heating in a superconducting TF coil: `(coilhtmx, dpacop, htheci, flu_tf_neutron_fast_peak, pheci, pheco,
    ptfiwp, ptfowp, raddose, p_tf_nuclear_heat_mw)`, with heating in MW/m^3 or MW as named."""
    dshieq = dr_shld_inboard + dr_fw_inboard + dr_blkt_inboard
    dshoeq = dr_shld_outboard + dr_fw_outboard + dr_blkt_outboard

    wpthk = dr_tf_wp_with_insulation + 2.0 * dx_tf_wp_insulation

    coilhtmx = (
        _FACT[0]
        * pflux_fw_neutron_mw
        * _COEF[0]
        * jnp.exp(-_DECAY[5] * (dshieq + dr_tf_plasma_case))
    )

    ptfiwp = coilhtmx * tfsai * (1.0 - jnp.exp(-_DECAY[0] * wpthk)) / _DECAY[0]
    ptfowp = (
        _FACT[0]
        * pflux_fw_neutron_mw
        * _COEF[0]
        * jnp.exp(-_DECAY[5] * (dshoeq + dr_tf_plasma_case))
        * tfsao
        * (1.0 - jnp.exp(-_DECAY[0] * wpthk))
        / _DECAY[0]
    )

    htheci = _FACT[1] * pflux_fw_neutron_mw * _COEF[1] * jnp.exp(-_DECAY[6] * dshieq)
    pheci = htheci * tfsai * (1.0 - jnp.exp(-_DECAY[1] * dr_tf_plasma_case)) / _DECAY[1]
    pheco = (
        _FACT[1]
        * pflux_fw_neutron_mw
        * _COEF[1]
        * jnp.exp(-_DECAY[6] * dshoeq)
        * tfsao
        * (1.0 - jnp.exp(-_DECAY[1] * dr_tf_plasma_case))
        / _DECAY[1]
    )

    p_tf_nuclear_heat_mw = (ptfiwp + pheci) + (ptfowp + pheco)

    fpydt = f_t_plant_available * life_plant
    fpsdt = fpydt * _SECONDS_PER_FULL_POWER_YEAR

    raddose = (
        _COEF[2]
        * fpsdt
        * _FACT[2]
        * pflux_fw_neutron_mw
        * jnp.exp(-_DECAY[2] * (dshieq + dr_tf_plasma_case))
    )

    flu_tf_neutron_fast_peak = (
        fpsdt
        * _FACT[3]
        * pflux_fw_neutron_mw
        * _COEF[3]
        * jnp.exp(-_DECAY[3] * (dshieq + dr_tf_plasma_case))
    )

    dpacop = (
        fpsdt
        * _FACT[4]
        * pflux_fw_neutron_mw
        * _COEF[4]
        * jnp.exp(-_DECAY[4] * (dshieq + dr_tf_plasma_case))
    )

    return (
        coilhtmx,
        dpacop,
        htheci,
        flu_tf_neutron_fast_peak,
        pheci,
        pheco,
        ptfiwp,
        ptfowp,
        raddose,
        p_tf_nuclear_heat_mw,
    )
