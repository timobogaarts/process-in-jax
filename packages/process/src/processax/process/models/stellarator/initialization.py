"""Stellarator pulse-duration arithmetic from the initialisation step."""


def calculate_pulse_durations(
    t_plant_pulse_coil_precharge,
    t_plant_pulse_plasma_current_ramp_up,
    t_plant_pulse_burn,
    t_plant_pulse_plasma_current_ramp_down,
    t_plant_pulse_fusion_ramp,
    t_plant_pulse_dwell,
):
    """Total, no-burn and plasma-present durations (s) of one pulse cycle."""
    t_plant_pulse_plasma_present = (
        t_plant_pulse_plasma_current_ramp_up
        + t_plant_pulse_fusion_ramp
        + t_plant_pulse_burn
        + t_plant_pulse_plasma_current_ramp_down
    )
    t_plant_pulse_no_burn = (
        t_plant_pulse_coil_precharge
        + t_plant_pulse_plasma_current_ramp_up
        + t_plant_pulse_plasma_current_ramp_down
        + t_plant_pulse_dwell
        + t_plant_pulse_fusion_ramp
    )
    t_plant_pulse_total = (
        t_plant_pulse_coil_precharge
        + t_plant_pulse_plasma_current_ramp_up
        + t_plant_pulse_fusion_ramp
        + t_plant_pulse_burn
        + t_plant_pulse_plasma_current_ramp_down
        + t_plant_pulse_dwell
    )
    return t_plant_pulse_plasma_present, t_plant_pulse_no_burn, t_plant_pulse_total
