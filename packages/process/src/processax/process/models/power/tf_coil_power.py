"""TF coil power conversion: resistive and superconducting coil supply power."""

import jax.numpy as jnp
import numpy as np

from processax.process.models.safe_math import safe_pow, safe_sqrt
from processax.process.models import constants


def calculate_tf_power_resistive(
    c_tf_turn,
    j_tf_bus,
    rho_tf_bus,
    len_tf_bus,
    n_tf_coils,
    res_tf_leg,
    p_cp_resistive,
    c_tf_total,
    p_tf_joints_resistive,
    p_tf_leg_resistive,
    etatf,
):
    """Resistive TF coil power: bus, leg, joint and centrepost losses in MW, and the supply power.

    Returns (m_tf_bus, vtfkv, p_cp_resistive_mw, p_tf_leg_resistive_mw,
    p_tf_joints_resistive_mw, tfcmw, p_tf_electric_supplies_mw).
    """
    a_tf_bus = c_tf_turn / j_tf_bus
    tfbusres = rho_tf_bus * len_tf_bus / a_tf_bus
    m_tf_bus = len_tf_bus * a_tf_bus * constants.DEN_COPPER

    res_tf_system_total = (
        n_tf_coils * res_tf_leg + (p_cp_resistive / c_tf_total**2) + tfbusres
    )
    vtfkv = 1.0e-3 * res_tf_system_total * c_tf_turn / n_tf_coils

    p_cp_resistive_mw = 1.0e-6 * p_cp_resistive
    p_tf_leg_resistive_mw = 1.0e-6 * p_tf_leg_resistive
    p_tf_joints_resistive_mw = 1.0e-6 * p_tf_joints_resistive
    tfbusmw = 1.0e-6 * c_tf_turn**2 * tfbusres

    tfcmw = (
        p_cp_resistive_mw + p_tf_leg_resistive_mw + tfbusmw + p_tf_joints_resistive_mw
    )
    p_tf_electric_supplies_mw = tfcmw / etatf

    return (
        m_tf_bus,
        vtfkv,
        p_cp_resistive_mw,
        p_tf_leg_resistive_mw,
        p_tf_joints_resistive_mw,
        tfcmw,
        p_tf_electric_supplies_mw,
    )


def calculate_tf_power_superconducting(
    c_tf_turn,
    e_tf_magnetic_stored_total_gj,
    n_tf_coils,
    rmajor,
    v_tf_coil_dump_quench_kv,
    res_tf_leg,
    rho_tf_bus,
    etatf,
):
    """Superconducting TF coil power: bus length, dump voltage, supply power and related sizing.

    The charge time depends on `res_tf_leg`: exactly 0 selects the superconducting
    4-hour charge, any nonzero value the resistive 10-minute charge.

    Returns (tfckw, len_tf_bus, drarea, tfcbv, p_tf_electric_supplies_mw).
    """
    ettfmj = e_tf_magnetic_stored_total_gj / n_tf_coils * 1.0e3
    itfka = 1.0e-3 * c_tf_turn

    ncpbkr = 1.0e0
    djmka = 0.125e0
    rtfps = 1.05e0
    fspc1 = 0.15e0
    fspc2 = 0.8e0
    fspc3 = 0.4e0

    is_resistive_leg = res_tf_leg != 0.0e0
    tchghr = jnp.where(is_resistive_leg, 0.16667e0, 4.0e0)
    nsptfc = jnp.where(is_resistive_leg, 0.0e0, 1.0e0)

    ettfc = n_tf_coils * ettfmj
    ltfth = 2.0e0 * ettfc / itfka**2
    ntfbkr = n_tf_coils / ncpbkr
    albusa = itfka / djmka
    len_tf_bus = (
        8.0e0 * np.pi * rmajor
        + (1.0e0 + ntfbkr) * (12.0e0 * rmajor + 80.0e0)
        + 0.2e0 * itfka * safe_sqrt(n_tf_coils * res_tf_leg * 1000.0e0)
    )
    rtfbus = rho_tf_bus * len_tf_bus / (albusa / 10000)
    rcoils = n_tf_coils * res_tf_leg
    ztotal = rtfbus + rcoils + ltfth / (3600.0e0 * tchghr)
    tfcv = 1000.0e0 * itfka * ztotal

    ntfpm = (itfka * (1.0e0 + nsptfc)) / 5.0e0
    tfpmv = rtfps * tfcv / (1.0e0 + nsptfc)
    tfpmka = rtfps * itfka / (ntfpm / (1.0e0 + nsptfc))
    tfpmkw = tfpmv * tfpmka
    tfckw = tfpmkw * ntfpm
    tfackw = tfckw / 0.9e0

    r1emj = nsptfc * ettfc / (ntfbkr * 4.0e0 + 0.0001e0)
    rpower = (n_tf_coils * res_tf_leg + rtfbus) * itfka**2

    part1 = fspc1 * ntfpm * safe_pow(tfpmkw, 0.667e0)
    part2 = fspc2 * ntfbkr * safe_pow(v_tf_coil_dump_quench_kv * itfka, 0.667e0)
    part3 = fspc3 * safe_pow(
        tfackw / (2.4e0 * nsptfc + 13.8e0 * (1.0e0 - nsptfc)), 0.667e0
    )
    tfcfsp = part1 + part2 + part3
    drarea = 0.5e0 * (ntfbkr * 4.0e0) * safe_pow(1.0e0 + r1emj, 0.667e0)
    tfcbv = 6.0e0 * tfcfsp

    p_tf_electric_supplies_mw = rpower / etatf

    return (tfckw, len_tf_bus, drarea, tfcbv, p_tf_electric_supplies_mw)
