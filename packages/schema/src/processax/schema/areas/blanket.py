from processax.schema._declare import Scalar, area, built


@area
class Blanket:
    """Variables for the blanket models."""

    vol_shld_inboard:                 Scalar = built( unit="m^3",    doc="Volume of inboard shield")
    vol_shld_outboard:                Scalar = built( unit="m^3",    doc="Volume of outboard shield")
    vol_vv_inboard:                   Scalar = built( unit="m^3",    doc="Volume of inboard Vacuum Vessel")
    vol_vv_outboard:                  Scalar = built( unit="m^3",    doc="Volume of outboard Vacuum Vessel")
    dz_pf_cryostat:                   Scalar = built( unit="m",      doc="Clearance between uppermost PF coil and cryostat lid")
    dz_blkt_half:                     Scalar = built( unit="m",      doc="Blanket internal half-height")
    dz_shld_half:                     Scalar = built( unit="m",      doc="Shield internal half-height")
    dz_vv_half:                       Scalar = built( unit="m",      doc="Vacuum vessel internal half-height")
    deg_blkt_inboard_poloidal_plasma: Scalar = built( unit="degree", doc="Inboard blanket poloidal angle subtended by plasma")
