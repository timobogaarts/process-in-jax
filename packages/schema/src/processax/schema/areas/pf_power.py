from jaxtyping import Array, Float

from processax.schema._declare import Scalar, area, assumed, built, operated


@area
class PfPower:
    """Variables for the PF coil power models."""

    acptmax:                  Scalar                                   = operated( unit="kA",  doc="Average of currents in PF circuits")
    ensxpfm:                  Scalar                                   = operated( unit="MJ",  doc="Maximum stored energy in the PF circuits")
    pfckts:                   Scalar                                   = built(    unit="1",   doc="Number of PF coil circuits")
    spfbusl:                  Scalar                                   = built(    unit="m",   doc="Total PF coil circuit bus length")
    spsmva:                   Scalar                                   = built(    unit="MVA", doc="Sum of PF power supply ratings")
    srcktpm:                  Scalar                                   = operated( unit="kW",  doc="Sum of resistive PF coil power")
    vpfskv:                   Scalar                                   = operated( unit="kV",  doc="PF coil voltage")
    peakpoloidalpower:        Scalar                                   = operated( unit="MW",  doc="Peak absolute rate of change of stored energy in poloidal field")
    poloidalpower:            Float[Array, "*batch n_pulse_intervals"] = operated( unit="MW",  doc="Poloidal power usage at time t.")
    f_p_pf_energy_store_loss: Scalar                                   = assumed(  unit="1",   doc="Fraction of PF magnetic energy moved into/out of storage that is lost each time")
    f_p_pf_psu_loss:          Scalar                                   = assumed(  unit="1",   doc="Fraction of inductive power flow lost in the PF power supplies/converters.")
