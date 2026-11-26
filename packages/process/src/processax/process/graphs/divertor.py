"""Divertor heat-flux split and heat-load nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import divertor
from processax.process.models.divertor import (
    calculate_divertor_heat_flux_split,
    calculate_divertor_heat_load_wade,
    calculate_divertor_heat_load_wade_double_null,
)

DivertorHeatFluxSplit = divertor.function(
    calculate_divertor_heat_flux_split,
    "deg_div_poloidal_plasma",
    V.fwbs.f_ster_div_single,
    V.fwbs.p_div_nuclear_heat_total_mw,
    V.fwbs.p_div_rad_total_mw,
)


# Heat load: single or double null.


DivertorHeatLoadWadeSingleNull = divertor.function(
    calculate_divertor_heat_load_wade,
    "pflux_div_heat_load_mw",
    reads={"b_plasma_poloidal_average": V.physics.b_plasma_surface_poloidal_average},
)


DivertorHeatLoadWadeDoubleNull = divertor.function(
    calculate_divertor_heat_load_wade_double_null,
    "pflux_div_heat_load_mw",
    reads={"b_plasma_poloidal_average": V.physics.b_plasma_surface_poloidal_average},
)
