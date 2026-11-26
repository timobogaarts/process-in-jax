from jaxtyping import Array, Float

from processax.schema._declare import Scalar, area, operated


@area
class Neoclassics:
    """Variables for the neoclassical models."""

    densities:       Float[Array, "*batch n_neoclassics_species"] = operated( unit="1/m^3", doc="Densities of the species that are considered.")
    temperatures:    Float[Array, "*batch n_neoclassics_species"] = operated( unit="J",     doc="Temperature of the species that are considered.")
    dr_densities:    Float[Array, "*batch n_neoclassics_species"] = operated( unit="1/m^3", doc="Radial derivative of the density of the species.")
    dr_temperatures: Float[Array, "*batch n_neoclassics_species"] = operated( unit="J",     doc="Radial derivative of the temperature of the species.")
    chi_process_e:   Scalar                                       = operated( unit="m^2/s", doc="Effective electron thermal diffusivity (chi_PROCESS_e) from core alpha heating to the boundary.")
