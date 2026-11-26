"""Burn time of a pulsed reactor: the closure for `.times.t_plant_pulse_burn`.

The ramp-up calculation (`tohswg`) and its PF-coil reads are not implemented.
"""


def calculate_burn_time(
    vs_cs_pf_total_burn, v_plasma_loop_burn, t_plant_pulse_fusion_ramp
):
    """Burn time (s) of a pulsed reactor. May be negative; not guarded."""
    return (abs(vs_cs_pf_total_burn) / v_plasma_loop_burn) - t_plant_pulse_fusion_ramp
