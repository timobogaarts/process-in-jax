from processax.schema._declare import Scalar, area, assumed, operated


@area
class Power:
    """Variables for the power models."""

    qmisc:                                   Scalar = operated( unit="W",   doc="Miscellaneous cryogenic heat load, 0.45 times the sum of the other cryogenic loads")
    qac:                                     Scalar = operated( unit="W",   doc="AC loss cryogenic heat load, from the PF coil stored energy and pulse length")
    qcl:                                     Scalar = operated( unit="W",   doc="Current lead cryogenic heat load, 13.6e-3 W per ampere of TF turn current times the number of TF coils")
    qss:                                     Scalar = operated( unit="W",   doc="Steady-state cryogenic heat load, proportional to the coil cold mass")
    p_shld_coolant_pump_elec_mw:             Scalar = operated( unit="MW",  doc="Electrical power of the shield coolant pumps")
    p_div_coolant_pump_elec_mw:              Scalar = operated( unit="MW",  doc="Electrical power of the divertor coolant pumps")
    p_coolant_pump_total_mw:                 Scalar = operated( unit="MW",  doc="Total electrical power of the coolant pumps")
    p_fw_blkt_heat_deposited_mw:             Scalar = operated( unit="MW",  doc="Heat deposited in the first wall and blanket")
    p_fw_blkt_coolant_pump_elec_mw:          Scalar = operated( unit="MW",  doc="Electrical power of the first wall and blanket coolant pumps")
    p_blkt_breeder_pump_elec_mw:             Scalar = operated( unit="MW",  doc="Electrical power of the blanket breeder pumps")
    p_div_heat_deposited_mw:                 Scalar = operated( unit="MW",  doc="Heat deposited in the divertor")
    p_fw_heat_deposited_mw:                  Scalar = operated( unit="MW",  doc="Heat deposited in the first wall")
    p_blkt_heat_deposited_mw:                Scalar = operated( unit="MW",  doc="Heat deposited in the blanket, nuclear heating plus coolant pumping")
    p_blkt_liquid_breeder_heat_deposited_mw: Scalar = operated( unit="MW",  doc="Heat deposited in the liquid breeder of the blanket")
    p_shld_heat_deposited_mw:                Scalar = operated( unit="MW",  doc="Heat deposited in the shield")
    p_cp_coolant_pump_elec_mw:               Scalar = operated( unit="MW",  doc="Electrical power of the centrepost coolant pumps")
    p_plant_core_systems_elec_mw:            Scalar = operated( unit="MW",  doc="Electrical power of the plant core systems")
    e_plant_net_electric_pulse_mj:           Scalar = operated( unit="MJ",  doc="Net electric energy output per pulse")
    e_plant_net_electric_pulse_kwh:          Scalar = operated( unit="kWh", doc="Net electric energy output per pulse")
    f_p_div_primary_heat:                    Scalar = assumed(  unit="1",   doc="Divertor heat deposited as a fraction of the primary heat")
    delta_eta:                               Scalar = assumed(  unit="1",   doc="Efficiency self-loop difference between the turbine and liquid-breeder efficiencies")
    p_turbine_loss_mw:                       Scalar = operated( unit="MW",  doc="Power lost in the turbine, primary heat times (1 - eta_turbine)")
