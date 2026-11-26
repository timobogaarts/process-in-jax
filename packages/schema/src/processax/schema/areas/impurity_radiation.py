from jaxtyping import Array, Float

from processax.schema._declare import Scalar, area, assumed, operated


@area
class ImpurityRadiation:
    """Variables for the impurity radiation models."""

    radius_plasma_core_norm:       Scalar                                                     = assumed(  unit="1", doc="Normalised radius defining the 'core' region")
    f_p_plasma_core_rad_reduction: Scalar                                                     = assumed(  unit="1", doc="Fraction of radiation from 'core' region")
    n_charge_impurity_profile:     Float[Array, "*batch n_species n_plasma_profile_elements"] = operated( unit="1", doc="Charge profile of impurities.")
    f_nd_impurity_electron_array:  Float[Array, "*batch n_species"]                           = operated( unit="1", doc="2D array of impurity relative densities (n_imp/n_e). The state holds a tuple of one scalar per species: a node or a design variable writes one.")
    f_nd_impurity_electron_heavy:  Float[Array, "*batch n_species"]                           = operated( unit="1", doc="The same with zero at H and He, which the composition computes from it: every other species, stacked once.")
