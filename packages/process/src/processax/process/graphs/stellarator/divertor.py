"""Stellarator divertor nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    divertor,
)
from processax.process.models.stellarator.divertor import (
    calculate_divertor,
)

Divertor = divertor.function(
    calculate_divertor,
    "pflux_div_heat_load_mw",
    "a_div_surface_total",
    V.fwbs.f_ster_div_single,
)
