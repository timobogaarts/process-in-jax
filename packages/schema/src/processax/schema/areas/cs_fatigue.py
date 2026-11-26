from processax.schema._declare import Scalar, area, assumed, built, limit


@area
class CsFatigue:
    """Variables for the CS fatigue models."""

    residual_sig_hoop:  Scalar = built(   unit="Pa",         doc="Residual hoop stress in structural material")
    n_cycle:            Scalar = limit(   unit="1",          doc="Allowable number of cycles for CS stress model")
    n_cycle_min:        Scalar = limit(   unit="1",          doc="Minimum allowable number of cycles for CS stress model")
    t_crack_vertical:   Scalar = assumed( unit="m",          doc="Initial vertical crack size")
    dr_cs_turn_conduit: Scalar = built(   unit="m",          doc="Thickness of CS conductor conduit")
    dz_cs_turn_conduit: Scalar = built(   unit="m",          doc="Vertical thickness of CS conductor conduit")
    sf_vertical_crack:  Scalar = assumed( unit="1",          doc="Safety factor for vertical crack size")
    sf_radial_crack:    Scalar = assumed( unit="1",          doc="Safety factor for radial crack size")
    sf_fast_fracture:   Scalar = assumed( unit="1",          doc="Safety factor for stress intensity factor")
    paris_coefficient:  Scalar = built(   unit="1",          doc="Paris equation material coefficient")
    paris_power_law:    Scalar = built(   unit="1",          doc="Paris equation material power law")
    walker_coefficient: Scalar = built(   unit="1",          doc="Walker coefficient")
    fracture_toughness: Scalar = built(   unit="MPa*m**0.5", doc="Fracture toughness (MPa m^1/2)")
