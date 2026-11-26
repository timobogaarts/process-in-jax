from processax.schema._declare import Scalar, area, assumed, built, count, operated


@area
class Vacuum:
    """Variables for the vacuum vessel models."""

    n_vv_vacuum_ducts:       int    = count(                     doc="Number of ducts (torus to pumps)")
    dlscal:                  Scalar = assumed(  unit="m**2.4",   doc="Vacuum system duct length scaling")
    pres_vv_chamber_base:    Scalar = operated( unit="Pa",       doc="Base pressure during dwell before gas pre-fill(Pa)")
    pres_div_chamber_burn:   Scalar = operated( unit="Pa",       doc="Divertor chamber pressure during burn")
    outgrat_fw:              Scalar = built(    unit="(Pa*m)/s", doc="Plasma chamber wall outgassing rate")
    m_vv_vacuum_duct_shield: Scalar = built(    unit="kg",       doc="Mass of vacuum duct shield")
    dia_vv_vacuum_ducts:     Scalar = built(    unit="m",        doc="Diameter of duct passage")
    n_vac_pumps_high:        int    = count(                     doc="Number of high vacuum pumps")
