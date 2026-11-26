from processax.schema._declare import Scalar, area, operated


@area
class Rebco:
    """Variables for the REBCO models."""

    coppera_m2: Scalar = operated( unit="A/m^2", doc="TF coil current / copper area")
