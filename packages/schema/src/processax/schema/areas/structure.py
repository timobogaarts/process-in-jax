from processax.schema._declare import Scalar, area, built


@area
class Structure:
    """Variables for the structure models."""

    aintmass: Scalar = built( unit="kg", doc="Intercoil structure mass")
    clgsmass: Scalar = built( unit="kg", doc="Gravity support structure for TF coil, PF coil and intercoil support systems")
    coldmass: Scalar = built( unit="kg", doc="Total mass of components at cryogenic temperatures")
    fncmass:  Scalar = built( unit="kg", doc="PF coil outer support fence mass")
    gsmass:   Scalar = built( unit="kg", doc="Reactor core gravity support mass")
