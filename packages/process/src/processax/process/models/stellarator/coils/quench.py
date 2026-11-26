"""Stellarator coil quench protection: vacuum-vessel stress, quench current density, copper current density and dump voltage."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_sqrt

_FORCE_DENSITY_REF_MN_PER_M3 = 2.54


_B_REF_T = 3.0


_I_TOTAL_REF_A = 1.3e6 * 50


_RMINOR_REF_M = 0.92


_TAU_REF_S = 3.0


_RMAJOR_REF_M = 5.2


_DR_VV_REF_M = 14e-3


_TEMP_K = (4, 14, 24, 34, 44, 54, 64, 74, 84, 94, 104, 114, 124)


_Q_CU_ARRAY_SA2M4 = (
    1.08514e17,
    1.12043e17,
    1.12406e17,
    1.05940e17,
    9.49741e16,
    8.43757e16,
    7.56346e16,
    6.85924e16,
    6.28575e16,
    5.81004e16,
    5.40838e16,
    5.06414e16,
    4.76531e16,
)


_Q_HE_ARRAY_SA2M4 = (
    3.44562e16,
    9.92398e15,
    4.90462e15,
    2.41524e15,
    1.26368e15,
    7.51617e14,
    5.01632e14,
    3.63641e14,
    2.79164e14,
    2.23193e14,
    1.83832e14,
    1.54863e14,
    1.32773e14,
)


def calculate_vv_max_force_density_from_w7x_scaling(
    rad_vv,
    b_plasma_toroidal_on_axis,
    c_tf_total,
    rminor,
    t_tf_superconductor_quench,
    dr_vv_inboard,
    dr_vv_outboard,
):
    """Vacuum-vessel force density (MN/m^3) from W7-X scaling."""
    return (
        _FORCE_DENSITY_REF_MN_PER_M3
        * (
            _B_REF_T
            / b_plasma_toroidal_on_axis
            * _I_TOTAL_REF_A
            / c_tf_total
            * _RMINOR_REF_M**2
            / rminor**2
        )
        ** (-1)
        * (
            _TAU_REF_S
            / t_tf_superconductor_quench
            * _RMAJOR_REF_M
            / rad_vv
            * _DR_VV_REF_M
            / ((dr_vv_inboard + dr_vv_outboard) / 2)
        )
    )


def max_dump_voltage(tf_energy_stored, t_dump, current):
    """Maximum voltage (V) during a fast TF coil discharge."""
    return 2 * (tf_energy_stored / t_dump) / current


def calculate_quench_protection_current_density(
    tau_quench, t_detect, f_cu, f_cond, temp, a_cable, a_turn
):
    """Current density (A/m^2) limited by the quench-protection hotspot criterion.

    Interpolates fixed 13-point tables with `jnp.interp`.
    """
    q_he = jnp.interp(temp, jnp.asarray(_TEMP_K), jnp.asarray(_Q_HE_ARRAY_SA2M4))
    q_cu = jnp.interp(temp, jnp.asarray(_TEMP_K), jnp.asarray(_Q_CU_ARRAY_SA2M4))

    return (a_cable / a_turn) * safe_sqrt(
        1
        / (0.5 * tau_quench + t_detect)
        * (f_cu**2 * f_cond**2 * q_cu + f_cu * f_cond * (1 - f_cond) * q_he)
    )


def calculate_quench_protection(
    rmajor,
    rminor,
    dr_fw_plasma_gap_inboard,
    dr_fw_inboard,
    dr_blkt_inboard,
    dr_shld_blkt_gap,
    dr_shld_inboard,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    dr_blkt_outboard,
    dr_shld_outboard,
    b_plasma_toroidal_on_axis,
    c_tf_total,
    t_tf_superconductor_quench,
    dr_vv_inboard,
    dr_vv_outboard,
    t_tf_quench_detection,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_extra_void,
    tftmp,
    a_tf_turn_cable_space_no_void,
    dx_tf_turn_general,
    a_tf_wp_conductor,
    e_tf_magnetic_stored_total_gj,
    n_tf_coils,
    c_tf_turn,
):
    """Quench protection limits for the stellarator coils: `(f_vv_actual, vv_stress_quench, j_tf_wp_quench_heat_max, coppera_m2,
    v_tf_coil_dump_quench_kv)`.

    The coil current is derived from `c_tf_total` and `n_tf_coils`. The vacuum-vessel major radius is approximated by `rmajor`, as in PROCESS.
    """
    rad_vv_in = (
        rmajor
        - rminor
        - dr_fw_plasma_gap_inboard
        - dr_fw_inboard
        - dr_blkt_inboard
        - dr_shld_blkt_gap
        - dr_shld_inboard
    )
    rad_vv_out = (
        rmajor
        + rminor
        + dr_fw_plasma_gap_outboard
        + dr_fw_outboard
        + dr_blkt_outboard
        + dr_shld_blkt_gap
        + dr_shld_outboard
    )
    rad_vv = rmajor  # source approximation, see docstring
    coilcurrent = c_tf_total / (n_tf_coils * 1.0e6)  # see docstring

    f_vv_actual = calculate_vv_max_force_density_from_w7x_scaling(
        rad_vv,
        b_plasma_toroidal_on_axis,
        c_tf_total,
        rminor,
        t_tf_superconductor_quench,
        dr_vv_inboard,
        dr_vv_outboard,
    )

    a_vv = (rad_vv_out + rad_vv_in) / (rad_vv_out - rad_vv_in)
    zeta = 1 + ((a_vv - 1) * jnp.log((a_vv + 1) / (a_vv - 1)) / (2 * a_vv))
    vv_stress_quench = zeta * f_vv_actual * 1.0e6 * rad_vv_in

    j_tf_wp_quench_heat_max = calculate_quench_protection_current_density(
        tau_quench=t_tf_superconductor_quench,
        t_detect=t_tf_quench_detection,
        f_cu=f_a_tf_turn_cable_copper,
        f_cond=1 - f_a_tf_turn_cable_space_extra_void,
        temp=tftmp,
        a_cable=a_tf_turn_cable_space_no_void,
        a_turn=dx_tf_turn_general**2,
    )

    coppera_m2 = coilcurrent * 1.0e6 / (a_tf_wp_conductor * f_a_tf_turn_cable_copper)

    v_tf_coil_dump_quench_kv = (
        max_dump_voltage(
            tf_energy_stored=(e_tf_magnetic_stored_total_gj / n_tf_coils * 1.0e9),
            t_dump=t_tf_superconductor_quench,
            current=c_tf_turn,
        )
        / 1.0e3
    )

    return (
        f_vv_actual,
        vv_stress_quench,
        j_tf_wp_quench_heat_max,
        coppera_m2,
        v_tf_coil_dump_quench_kv,
    )
