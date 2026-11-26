"""Stellarator divertor heat load and wetted-area geometry."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_sqrt

_ELECTRON_CHARGE = 1.602176634e-19
"""Elementary charge (C)."""


_ATOMIC_MASS_UNIT = 1.660538921e-27
"""Atomic mass unit (kg)."""


def calculate_divertor(
    flpitch,
    rmajor,
    p_plasma_separatrix_mw,
    anginc,
    xpertin,
    tdiv,
    m_fuel_amu,
    bmn,
    shear,
    n_res,
    f_w,
    m_res,
    fdivwet,
    f_asym,
    a_fw_total,
):
    """Peak divertor heat load (MW/m^2), total plate area (m^2) and divertor area fraction of the first wall.

    Warmer (2013) stellarator divertor model.
    """
    e = tdiv * _ELECTRON_CHARGE
    c_s = safe_sqrt(e / (m_fuel_amu * _ATOMIC_MASS_UNIT))

    w_r = 4.0 * safe_sqrt(bmn * rmajor / (shear * n_res))
    delta = f_w * w_r
    l_p = 2.0 * jnp.pi * rmajor * m_res / n_res
    l_x_t = delta / flpitch
    l_q = safe_sqrt(xpertin * (l_x_t / c_s))
    l_b = safe_sqrt(xpertin * l_p / c_s)
    f_x = 1.0 + (l_b / (l_p * flpitch))
    l_d = f_x * l_p * (flpitch / anginc)
    l_t = 2.0 * n_res * l_d
    a_eff = l_t * l_q

    darea = a_eff / fdivwet

    pflux_div_heat_load_mw = f_asym * (p_plasma_separatrix_mw / a_eff)
    a_div_surface_total = darea
    f_ster_div_single = darea / a_fw_total

    return pflux_div_heat_load_mw, a_div_surface_total, f_ster_div_single
