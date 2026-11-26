"""Stellarator configuration and geometry nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    physics,
)
from processax.process.models.stellarator.geometry import (
    calculate_stellarator_plasma_geometry,
    calculate_stellarator_scaling_factors,
)

StellaratorScalingFactors = physics.function(
    calculate_stellarator_scaling_factors,
    "rminor",
    "eps",
    V.tfcoil.n_tf_coils,
    V.stellarator.f_st_rmajor,
    V.stellarator.f_st_rminor,
    V.stellarator.f_st_n_coils,
    V.stellarator.f_st_b,
    V.stellarator.r_coil_major,
    V.stellarator.r_coil_minor,
    V.stellarator.f_coil_shape,
)


StellaratorPlasmaGeometry = physics.function(
    calculate_stellarator_plasma_geometry,
    "vol_plasma",
    "a_plasma_surface",
    "a_plasma_poloidal",
    "a_plasma_surface_outboard",
    reads={"vol_plasma_ref": V.stellarator_config.vol_plasma},
)
