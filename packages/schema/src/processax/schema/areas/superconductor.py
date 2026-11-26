from processax.schema._declare import Scalar, area, assumed, built


@area
class Superconductor:
    """A superconductor's data: what a coil wound with it reads of it besides its critical surface. A coil states the one it
    is wound with (`processax.process.models.superconductors_data`)."""

    den_superconductor:          Scalar = built(   unit="kg/m^3", doc="Density of the superconductor")
    ucsc_superconductor:         Scalar = assumed( unit="USD/kg", doc="Unit cost of the superconductor")
    eyoung_superconductor_axial: Scalar = built(   unit="Pa",     doc="Young's modulus of the superconductor along the conductor")
