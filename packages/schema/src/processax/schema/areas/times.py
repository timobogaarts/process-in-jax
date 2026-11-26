from processax.schema._declare import Scalar, area, operated


@area
class Times:
    """Variables for the times models."""

    t_plant_pulse_burn:                     Scalar = operated( unit="s", doc="Flat-top duration (calculated if `i_pulsed_plant=1`)")
    t_plant_pulse_total:                    Scalar = operated( unit="s", doc="Total plant pulse cycle time")
    t_plant_pulse_no_burn:                  Scalar = operated( unit="s", doc="Plant pulse time spent not a flat-top burn phase")
    t_plant_pulse_dwell:                    Scalar = operated( unit="s", doc="Plant pulse dwell time before start of next pulse")
    t_plant_pulse_fusion_ramp:              Scalar = operated( unit="s", doc="Time for plasma temperature and density rise to full values")
    t_plant_pulse_plasma_current_ramp_up:   Scalar = operated( unit="s", doc="Plant pulse time for plasma current to ramp up to approx. full value (calculated if `i_pulsed_plant=0`)")
    t_plant_pulse_plasma_present:           Scalar = operated( unit="s", doc="Plant pulse time in which a plasma is present")
    t_plant_pulse_plasma_current_ramp_down: Scalar = operated( unit="s", doc="Plant pulse time for plasma current, density, and temperature to ramp down to zero, simultaneously; if pulsed, = t_plant_pulse_plasma_current_ramp_up the CS and PF coil currents also ramp to zero at the same time")
    t_plant_pulse_coil_precharge:           Scalar = operated( unit="s", doc="The time for the central solenoid and PF coils to ramp from zero to max current; if pulsed, = t_plant_pulse_plasma_current_ramp_up")
