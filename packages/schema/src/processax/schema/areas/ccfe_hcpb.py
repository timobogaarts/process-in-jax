from processax.schema._declare import Scalar, area, assumed, built, operated


@area
class CcfeHcpb:
    """Variables for the CCFE HCPB models."""

    armour_density:          Scalar = built(    unit="kg/m^3",    doc="FW armour density")
    fw_density:              Scalar = built(    unit="kg/m^3",    doc="FW density")
    blanket_density:         Scalar = built(    unit="kg/m^3",    doc="Blanket density")
    shield_density:          Scalar = built(    unit="kg/m^3",    doc="Shield density")
    vv_density:              Scalar = built(    unit="kg/m^3",    doc="Vacuum vessel density")
    x_blanket:               Scalar = assumed(  unit="tonne/m^2", doc="Blanket exponent")
    x_shield:                Scalar = assumed(  unit="tonne/m^2", doc="Shield exponent")
    tfc_nuc_heating:         Scalar = assumed(  unit="W/W",       doc="Unit nuclear heating in TF coil")
    fw_armour_u_nuc_heating: Scalar = assumed(  unit="W/kg/W",    doc="Unit heating of FW and armour in FW armour")
    shld_u_nuc_heating:      Scalar = assumed(  unit="W/W",       doc="Unit nuclear heating in shield")
    pnuc_tot_blk_sector:     Scalar = operated( unit="MW",        doc="Total nuclear power deposited in blanket covered sector (FW, BLKT, SHLD, TF)")
    exp_blanket:             Scalar = assumed(  unit="1",         doc="Exponential factors in nuclear heating calcs")
    exp_shield1:             Scalar = assumed(  unit="1",         doc="Exponential factors in nuclear heating calcs")
    exp_shield2:             Scalar = assumed(  unit="1",         doc="Exponential factors in nuclear heating calcs")
