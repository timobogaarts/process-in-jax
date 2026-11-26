from processax.schema._declare import Scalar, area, assumed, built, count, limit, operated


@area
class Stellarator:
    """Variables for the stellarator models."""

    f_st_n_coils:           Scalar = built(    unit="1",     doc="Actual number of coils to reference value from stella_config file")
    f_st_rmajor:            Scalar = built(    unit="1",     doc="Actual major radius to reference value from stella_config file")
    f_st_coil_aspect:       Scalar = built(    unit="1",     doc="Scaling factor for (stellarator major radius / coil radius ratio)")
    f_st_b:                 Scalar = operated( unit="1",     doc="Actual b_plasma_toroidal_on_axis to reference value from stella_config file")
    f_st_i_total:           Scalar = operated( unit="1",     doc="Actual total coil current to reference value from stella_config file")
    f_st_rminor:            Scalar = built(    unit="1",     doc="Actual minor radius to reference value from stella_config file")
    f_coil_shape:           Scalar = assumed(  unit="1",     doc="Parameter required for coil scaling (min_plasma_coil_distance + stellarator_config.rminor_ref) / stellarator_config.coil_rminor")
    r_coil_minor:           Scalar = built(    unit="m",     doc="Coil minor radius")
    r_coil_major:           Scalar = built(    unit="m",     doc="Coil major radius")
    bmn:                    Scalar = built(    unit="1",     doc="Relative radial field perturbation")
    f_asym:                 Scalar = assumed(  unit="1",     doc="Divertor heat load peaking factor")
    f_rad:                  Scalar = operated( unit="1",     doc="Radiated power fraction in SOL")
    f_w:                    Scalar = built(    unit="1",     doc="Island size fraction factor")
    fdivwet:                Scalar = built(    unit="1",     doc="Wetted fraction of the divertor area")
    flpitch:                Scalar = built(    unit="rad",   doc="Field line pitch")
    hportamax:              Scalar = built(    unit="m^2",   doc="Maximum available area for horizontal ports")
    hportpmax:              Scalar = built(    unit="m",     doc="Maximum available poloidal extent for horizontal ports")
    hporttmax:              Scalar = built(    unit="m",     doc="Maximum available toroidal extent for horizontal ports")
    iotabar:                Scalar = built(    unit="1",     doc="Rotational transform (reciprocal of tokamak q) for stellarator confinement time scaling laws")
    m_res:                  int    = count(                  doc="Poloidal resonance number")
    max_gyrotron_frequency: Scalar = limit(    unit="Hz",    doc="Maximal available gyrotron frequency (input parameter)")
    n_res:                  int    = count(                  doc="Toroidal resonance number")
    shear:                  Scalar = built(    unit="1",     doc="Magnetic shear, derivative of iotabar")
    vportamax:              Scalar = built(    unit="m^2",   doc="Maximum available area for vertical ports")
    vportpmax:              Scalar = built(    unit="m",     doc="Maximum available poloidal extent for vertical ports")
    vporttmax:              Scalar = built(    unit="m",     doc="Maximum available toroidal extent for vertical ports")
    bt_max_ecrh:            Scalar = operated( unit="T",     doc="Maximum toroidal field set by the ECRH gyrotron frequency limit")
    dlimit_ecrh:            Scalar = operated( unit="1/m^3", doc="Maximum peak plasma electron density for ECRH access (m^-3).")
