from processax.schema._declare import Scalar, area, built


@area
class FirstWall:
    """Variables for the first wall models."""

    a_fw_total:    Scalar = built( unit="m^2", doc="First wall total surface area")
    a_fw_inboard:  Scalar = built( unit="m^2", doc="Inboard first wall surface area")
    a_fw_outboard: Scalar = built( unit="m^2", doc="Outboard first wall surface area")
