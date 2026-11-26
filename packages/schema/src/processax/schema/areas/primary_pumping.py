from processax.schema._declare import Scalar, area, assumed, built, operated


@area
class PrimaryPumping:
    """Variables for the primary pumping models."""

    gamma_he:                  Scalar = built(    unit="1",  doc="Ratio of specific heats for helium (`i_p_coolant_pumping=3`)")
    t_in_bb:                   Scalar = operated( unit="K",  doc="Temperature in FW and blanket coolant at blanket entrance (`i_p_coolant_pumping=3`)")
    t_out_bb:                  Scalar = operated( unit="K",  doc="Temperature in FW and blanket coolant at blanket exit (`i_p_coolant_pumping=3`)")
    p_he:                      Scalar = operated( unit="Pa", doc="Pressure in FW and blanket coolant at pump exit (`i_p_coolant_pumping=3`)")
    dp_he:                     Scalar = operated( unit="Pa", doc="Pressure drop in FW and blanket coolant including heat exchanger and pipes (`i_p_coolant_pumping=3`)")
    p_fw_blkt_coolant_pump_mw: Scalar = operated( unit="MW", doc="Mechanical pumping power for FW and blanket including heat exchanger and pipes (`i_p_coolant_pumping=3`)")
    f_p_fw_blkt_pump:          Scalar = assumed(  unit="1",  doc="Pumping power for FW and Blanket multiplier factor")
