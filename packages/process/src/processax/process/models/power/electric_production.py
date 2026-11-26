"""AC power and plant electric production, and the power profiles over one pulse."""

import jax.numpy as jnp


def calculate_acpow_line(
    p_tf_electric_supplies_mw,
    srcktpm,
    peakmva,
    p_hcd_electric_total_mw,
    p_cryo_plant_electric_mw,
    vachtmw,
    p_coolant_pump_elec_total_mw,
    p_tritium_plant_electric_mw,
    p_plant_electric_base_total_mw,
):
    """Pulsed-power AC draw when the energy storage is fed from the line: the peak MVA, with no flywheel term."""
    return _acpow(
        1.0e-3 * srcktpm + peakmva,
        0.0,
        p_tf_electric_supplies_mw,
        p_hcd_electric_total_mw,
        p_cryo_plant_electric_mw,
        vachtmw,
        p_coolant_pump_elec_total_mw,
        p_tritium_plant_electric_mw,
        p_plant_electric_base_total_mw,
    )


def calculate_acpow_motor_generator_flywheel(
    p_tf_electric_supplies_mw,
    srcktpm,
    p_hcd_electric_total_mw,
    p_cryo_plant_electric_mw,
    vachtmw,
    p_coolant_pump_elec_total_mw,
    p_tritium_plant_electric_mw,
    p_plant_electric_base_total_mw,
    fmgdmw,
):
    """Pulsed-power AC draw when the energy storage is motor-generator flywheels: the flywheel power, with no peak MVA term."""
    return _acpow(
        1.0e-3 * srcktpm,
        fmgdmw,
        p_tf_electric_supplies_mw,
        p_hcd_electric_total_mw,
        p_cryo_plant_electric_mw,
        vachtmw,
        p_coolant_pump_elec_total_mw,
        p_tritium_plant_electric_mw,
        p_plant_electric_base_total_mw,
    )


def _acpow(
    ppfmw,
    p_flywheel_mw,
    p_tf_electric_supplies_mw,
    p_hcd_electric_total_mw,
    p_cryo_plant_electric_mw,
    vachtmw,
    p_coolant_pump_elec_total_mw,
    p_tritium_plant_electric_mw,
    p_plant_electric_base_total_mw,
):
    """Sum of the pulsed-power AC draw and the flywheel contribution, shared by both storage arms."""
    ptfmw = p_tf_electric_supplies_mw
    pheatingmw = p_hcd_electric_total_mw
    crymw = p_cryo_plant_electric_mw

    pacpmw = (
        ppfmw
        + ptfmw
        + crymw
        + vachtmw
        + p_coolant_pump_elec_total_mw
        + p_tritium_plant_electric_mw
        + pheatingmw
    )
    pacpmw = pacpmw + p_flywheel_mw

    tlvpmw = (
        p_plant_electric_base_total_mw
        + p_tritium_plant_electric_mw
        + p_coolant_pump_elec_total_mw
        + vachtmw
        + 0.5e0 * (crymw + ppfmw)
    )

    return pacpmw, tlvpmw


def power_profiles_over_time(
    p_plant_electric_base_total_mw,
    p_cryo_plant_electric_mw,
    p_tritium_plant_electric_mw,
    vachtmw,
    p_tf_electric_supplies_mw,
    p_pf_electric_supplies_mw,
    p_coolant_pump_elec_total_mw,
    p_hcd_electric_total_mw,
    p_fusion_total_mw,
    p_plant_electric_gross_mw,
    p_plant_electric_net_mw,
    t_plant_pulse_coil_precharge,
    t_plant_pulse_plasma_current_ramp_up,
    t_plant_pulse_fusion_ramp,
    t_plant_pulse_burn,
    t_plant_pulse_plasma_current_ramp_down,
    t_plant_pulse_dwell,
):
    """Steady-state plant powers spread over a seven-point pulse profile, plus the energy delivered per pulse.

    Returns (energy_made_kwh, energy_made_mj, profile_1, ..., profile_n), each profile a length-7 array in the order of the
    plant electric production outputs.
    """
    t0 = 0.0e0
    t1 = t0 + t_plant_pulse_coil_precharge
    t2 = t1 + t_plant_pulse_plasma_current_ramp_up
    t3 = t2 + t_plant_pulse_fusion_ramp
    t4 = t3 + t_plant_pulse_burn
    t5 = t4 + t_plant_pulse_plasma_current_ramp_down
    t6 = t5 + t_plant_pulse_dwell
    total_pulse_cumulative = jnp.stack([t0, t1, t2, t3, t4, t5, t6])

    def _plateau(value, active):
        """Length-7 profile: `value` where `active` is `True`, `0.0` elsewhere."""
        return jnp.where(jnp.asarray(active), value, 0.0e0)

    fusion_active = (False, False, True, True, True, False, False)
    p_fusion_total_profile_mw = _plateau(p_fusion_total_mw, fusion_active)

    always_active = (True,) * 7
    p_plant_electric_base_total_profile_mw = _plateau(
        -p_plant_electric_base_total_mw, always_active
    )
    p_cryo_plant_electric_profile_mw = _plateau(-p_cryo_plant_electric_mw, always_active)
    p_tritium_plant_electric_profile_mw = _plateau(
        -p_tritium_plant_electric_mw, always_active
    )
    vachtmw_profile_mw = _plateau(-vachtmw, always_active)
    p_tf_electric_supplies_profile_mw = _plateau(
        -p_tf_electric_supplies_mw, always_active
    )

    ramp_and_burn = (False, True, True, True, True, False, False)
    ramp_and_burn_only = (False, False, True, True, True, False, False)

    p_pf_electric_supplies_profile_mw = _plateau(
        -p_pf_electric_supplies_mw, ramp_and_burn
    )
    p_coolant_pump_elec_total_profile_mw = _plateau(
        -p_coolant_pump_elec_total_mw, ramp_and_burn_only
    )
    p_hcd_electric_total_profile_mw = _plateau(
        -p_hcd_electric_total_mw, ramp_and_burn_only
    )
    p_plant_electric_gross_profile_mw = _plateau(
        p_plant_electric_gross_mw, ramp_and_burn_only
    )

    p_plant_electric_net_profile_mw = (
        p_plant_electric_gross_profile_mw
        + p_plant_electric_base_total_profile_mw
        + p_cryo_plant_electric_profile_mw
        + p_tritium_plant_electric_profile_mw
        + vachtmw_profile_mw
        + p_tf_electric_supplies_profile_mw
        + p_pf_electric_supplies_profile_mw
        + p_coolant_pump_elec_total_profile_mw
        + p_hcd_electric_total_profile_mw
    )

    energy_made_mj = jnp.trapezoid(
        p_plant_electric_net_profile_mw, total_pulse_cumulative
    )
    energy_made_kwh = energy_made_mj / 3.6e0

    return (
        energy_made_kwh,
        energy_made_mj,
        p_plant_electric_base_total_profile_mw,
        p_plant_electric_gross_profile_mw,
        p_plant_electric_net_profile_mw,
        p_hcd_electric_total_profile_mw,
        p_coolant_pump_elec_total_profile_mw,
        p_tf_electric_supplies_profile_mw,
        p_pf_electric_supplies_profile_mw,
        vachtmw_profile_mw,
        p_tritium_plant_electric_profile_mw,
        p_cryo_plant_electric_profile_mw,
        p_fusion_total_profile_mw,
    )


def calculate_plant_electric_production(
    p_cp_coolant_pump_elec_mw,
    p_plant_electric_gross_mw,
    p_plant_electric_base,
    a_plant_floor_effective,
    pflux_plant_floor_electric,
    p_cryo_plant_electric_mw,
    p_tf_electric_supplies_mw,
    p_tritium_plant_electric_mw,
    vachtmw,
    p_pf_electric_supplies_mw,
    p_hcd_electric_loss_mw,
    p_coolant_pump_loss_total_mw,
    p_div_secondary_heat_mw,
    p_shld_secondary_heat_mw,
    p_hcd_secondary_heat_mw,
    p_tf_nuclear_heat_mw,
    p_plant_primary_heat_mw,
    eta_turbine,
    p_hcd_electric_total_mw,
    p_coolant_pump_elec_total_mw,
    p_fusion_total_mw,
    t_plant_pulse_coil_precharge,
    t_plant_pulse_plasma_current_ramp_up,
    t_plant_pulse_fusion_ramp,
    t_plant_pulse_burn,
    t_plant_pulse_plasma_current_ramp_down,
    t_plant_pulse_dwell,
):
    """Plant electric production for a reactor (`ireactor == 1`): the centrepost coolant pump power and gross electric power are
    read, as the chosen laws produce them, so the reactor branch needs no switch on the machine type.
    """
    (
        p_plant_electric_base_total_mw,
        fachtmw,
        p_plant_core_systems_elec_mw,
        p_plant_secondary_heat_mw,
    ) = _plant_core_and_secondary(
        p_cp_coolant_pump_elec_mw,
        p_plant_electric_base,
        a_plant_floor_effective,
        pflux_plant_floor_electric,
        p_cryo_plant_electric_mw,
        p_tf_electric_supplies_mw,
        p_tritium_plant_electric_mw,
        vachtmw,
        p_pf_electric_supplies_mw,
        p_hcd_electric_loss_mw,
        p_coolant_pump_loss_total_mw,
        p_div_secondary_heat_mw,
        p_shld_secondary_heat_mw,
        p_hcd_secondary_heat_mw,
        p_tf_nuclear_heat_mw,
        p_plant_primary_heat_mw,
        eta_turbine,
        p_hcd_electric_total_mw,
        p_coolant_pump_elec_total_mw,
        p_fusion_total_mw,
        t_plant_pulse_coil_precharge,
        t_plant_pulse_plasma_current_ramp_up,
        t_plant_pulse_fusion_ramp,
        t_plant_pulse_burn,
        t_plant_pulse_plasma_current_ramp_down,
        t_plant_pulse_dwell,
    )

    p_turbine_loss_mw = p_plant_primary_heat_mw * (1 - eta_turbine)
    p_plant_electric_recirc_mw = (
        p_plant_core_systems_elec_mw
        + p_hcd_electric_total_mw
        + p_coolant_pump_elec_total_mw
    )
    p_plant_electric_net_mw = p_plant_electric_gross_mw - p_plant_electric_recirc_mw
    f_p_plant_electric_recirc = (
        p_plant_electric_gross_mw - p_plant_electric_net_mw
    ) / p_plant_electric_gross_mw

    return (
        p_plant_electric_base_total_mw,
        fachtmw,
        p_plant_core_systems_elec_mw,
        p_plant_secondary_heat_mw,
        p_turbine_loss_mw,
        p_plant_electric_recirc_mw,
        p_plant_electric_net_mw,
        f_p_plant_electric_recirc,
        *_plant_electric_profiles(
            p_plant_electric_base_total_mw,
            p_plant_electric_gross_mw,
            p_plant_electric_net_mw,
            p_plant_electric_base,
            a_plant_floor_effective,
            pflux_plant_floor_electric,
            p_cryo_plant_electric_mw,
            p_tf_electric_supplies_mw,
            p_tritium_plant_electric_mw,
            vachtmw,
            p_pf_electric_supplies_mw,
            p_hcd_electric_loss_mw,
            p_coolant_pump_loss_total_mw,
            p_div_secondary_heat_mw,
            p_shld_secondary_heat_mw,
            p_hcd_secondary_heat_mw,
            p_tf_nuclear_heat_mw,
            p_plant_primary_heat_mw,
            eta_turbine,
            p_hcd_electric_total_mw,
            p_coolant_pump_elec_total_mw,
            p_fusion_total_mw,
            t_plant_pulse_coil_precharge,
            t_plant_pulse_plasma_current_ramp_up,
            t_plant_pulse_fusion_ramp,
            t_plant_pulse_burn,
            t_plant_pulse_plasma_current_ramp_down,
            t_plant_pulse_dwell,
        ),
    )


def _plant_core_and_secondary(
    p_cp_coolant_pump_elec_mw,
    p_plant_electric_base,
    a_plant_floor_effective,
    pflux_plant_floor_electric,
    p_cryo_plant_electric_mw,
    p_tf_electric_supplies_mw,
    p_tritium_plant_electric_mw,
    vachtmw,
    p_pf_electric_supplies_mw,
    p_hcd_electric_loss_mw,
    p_coolant_pump_loss_total_mw,
    p_div_secondary_heat_mw,
    p_shld_secondary_heat_mw,
    p_hcd_secondary_heat_mw,
    p_tf_nuclear_heat_mw,
    p_plant_primary_heat_mw,
    eta_turbine,
    p_hcd_electric_total_mw,
    p_coolant_pump_elec_total_mw,
    p_fusion_total_mw,
    t_plant_pulse_coil_precharge,
    t_plant_pulse_plasma_current_ramp_up,
    t_plant_pulse_fusion_ramp,
    t_plant_pulse_burn,
    t_plant_pulse_plasma_current_ramp_down,
    t_plant_pulse_dwell,
):
    """Base, core-systems and secondary-heat sums shared by every plant electric production arm, in MW."""
    p_plant_electric_base_total_mw = (
        p_plant_electric_base * 1.0e-6
        + a_plant_floor_effective * (pflux_plant_floor_electric * 1.0e-3) / 1000.0e0
    )
    fachtmw = p_plant_electric_base_total_mw

    p_plant_core_systems_elec_mw = (
        p_cryo_plant_electric_mw
        + fachtmw
        + p_cp_coolant_pump_elec_mw
        + p_tf_electric_supplies_mw
        + p_tritium_plant_electric_mw
        + vachtmw
        + p_pf_electric_supplies_mw
    )

    p_plant_secondary_heat_mw = (
        p_plant_core_systems_elec_mw
        + p_hcd_electric_loss_mw
        + p_coolant_pump_loss_total_mw
        + p_div_secondary_heat_mw
        + p_shld_secondary_heat_mw
        + p_hcd_secondary_heat_mw
        + p_tf_nuclear_heat_mw
    )
    return (
        p_plant_electric_base_total_mw,
        fachtmw,
        p_plant_core_systems_elec_mw,
        p_plant_secondary_heat_mw,
    )


def _plant_electric_profiles(
    p_plant_electric_base_total_mw,
    p_plant_electric_gross_mw,
    p_plant_electric_net_mw,
    p_plant_electric_base,
    a_plant_floor_effective,
    pflux_plant_floor_electric,
    p_cryo_plant_electric_mw,
    p_tf_electric_supplies_mw,
    p_tritium_plant_electric_mw,
    vachtmw,
    p_pf_electric_supplies_mw,
    p_hcd_electric_loss_mw,
    p_coolant_pump_loss_total_mw,
    p_div_secondary_heat_mw,
    p_shld_secondary_heat_mw,
    p_hcd_secondary_heat_mw,
    p_tf_nuclear_heat_mw,
    p_plant_primary_heat_mw,
    eta_turbine,
    p_hcd_electric_total_mw,
    p_coolant_pump_elec_total_mw,
    p_fusion_total_mw,
    t_plant_pulse_coil_precharge,
    t_plant_pulse_plasma_current_ramp_up,
    t_plant_pulse_fusion_ramp,
    t_plant_pulse_burn,
    t_plant_pulse_plasma_current_ramp_down,
    t_plant_pulse_dwell,
):
    """Pulse profiles of the plant powers: the thirteen outputs of `power_profiles_over_time`, in the same order."""
    return power_profiles_over_time(
        p_plant_electric_base_total_mw,
        p_cryo_plant_electric_mw,
        p_tritium_plant_electric_mw,
        vachtmw,
        p_tf_electric_supplies_mw,
        p_pf_electric_supplies_mw,
        p_coolant_pump_elec_total_mw,
        p_hcd_electric_total_mw,
        p_fusion_total_mw,
        p_plant_electric_gross_mw,
        p_plant_electric_net_mw,
        t_plant_pulse_coil_precharge,
        t_plant_pulse_plasma_current_ramp_up,
        t_plant_pulse_fusion_ramp,
        t_plant_pulse_burn,
        t_plant_pulse_plasma_current_ramp_down,
        t_plant_pulse_dwell,
    )


def centrepost_coolant_pump_power_resistive(p_cp_coolant_pump_elec):
    """Centrepost coolant pump power (MW) for a resistive centrepost: read from the TF coil."""
    return 1.0e-6 * p_cp_coolant_pump_elec


def centrepost_coolant_pump_power_absent():
    """Centrepost coolant pump power (MW) when there is no resistive centrepost: zero, so the TF coil value is not read."""
    return 0.0e0


def gross_electric_power_liquid_breeder(
    p_plant_primary_heat_mw,
    eta_turbine,
    p_blkt_liquid_breeder_heat_deposited_mw,
    etath_liq,
):
    """Gross electric power (MW) for a dual-coolant liquid breeder with mechanical pumping, from the breeder's own heat and turbine efficiency."""
    return (
        p_plant_primary_heat_mw - p_blkt_liquid_breeder_heat_deposited_mw
    ) * eta_turbine + p_blkt_liquid_breeder_heat_deposited_mw * etath_liq


def gross_electric_power_single_coolant(p_plant_primary_heat_mw, eta_turbine):
    """Gross electric power (MW) for a single coolant, with the single turbine efficiency."""
    return p_plant_primary_heat_mw * eta_turbine


