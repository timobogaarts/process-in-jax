"""Dimensionless plasma parameter node."""

from processax.process.graphs.paths import physics
from processax.process.models.physics.dimensionless_parameters import (
    calculate_dimensionless_plasma_parameters,
)


DimensionlessPlasmaParameters = physics.function(
    calculate_dimensionless_plasma_parameters, "nu_star", "rho_star", "beta_mcdonald"
)
