from processax.schema._declare import Scalar, area, assumed, built, count, limit, operated


@area
class Divertor:
    """Variables for the divertor models."""

    anginc:                     Scalar = built(    unit="rad",    doc="Angle of incidence of field line on plate")
    deg_div_field_plate:        Scalar = built(    unit="degree", doc="Field line angle wrt divertor target plate")
    betai:                      Scalar = built(    unit="rad",    doc="Poloidal plane angle between divertor plate and leg, inboard")
    betao:                      Scalar = built(    unit="rad",    doc="Poloidal plane angle between divertor plate and leg, outboard")
    f_vol_div_coolant:          Scalar = built(    unit="1",      doc="Divertor coolant fraction")
    den_div_structure:          Scalar = built(    unit="kg/m^3", doc="Divertor structure density")
    dz_divertor:                Scalar = built(    unit="m",      doc="Divertor structure vertical thickness")
    m_div_plate:                Scalar = built(    unit="kg",     doc="Divertor plate mass")
    dx_div_plate:               Scalar = built(    unit="m",      doc="Divertor plate thickness (from Spears, Sept 1990)")
    a_div_surface_total:        Scalar = built(    unit="m^2",    doc="Divertor surface area")
    fdiva:                      Scalar = assumed(  unit="1",      doc="Divertor area fudge factor (for ITER, Sept 1990)")
    f_div_flux_expansion:       Scalar = assumed(  unit="1",      doc="The plasma flux expansion in the divertor (default 2; Wade 2020)")
    pflux_div_heat_load_mw:     Scalar = operated( unit="MW/m^2", doc="Divertor heat load")
    pflux_div_heat_load_max_mw: Scalar = limit(    unit="MW/m^2", doc="Heat load limit")
    prn1:                       Scalar = operated( unit="1",      doc="N-scrape-off / n-average plasma; (input for `i_plasma_pedestal=0`, = nd_plasma_separatrix_electron/nd_plasma_electrons_vol_avg if `i_plasma_pedestal>=1`)")
    tdiv:                       Scalar = assumed(  unit="eV",     doc="Temperature at divertor (input for stellarator only, calculated for tokamaks)")
    xpertin:                    Scalar = assumed(  unit="m^2/s",  doc="Perpendicular heat transport coefficient")
    n_divertors:                int    = count(                   doc="Number of divertors (one or two, from the machine's divertor count node)")
    deg_div_poloidal_plasma:    Scalar = built(    unit="degree", doc="Divertor poloidal angle subtended by plasma")
