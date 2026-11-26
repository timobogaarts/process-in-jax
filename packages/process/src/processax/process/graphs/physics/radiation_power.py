"""Synchrotron, impurity and total plasma radiation nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import impurity_radiation, physics
from processax.process.models.physics.radiation_power import (
    combine_radiation_powers,
    impurity_radiation_totals_from_indexed_impurities,
    psync_albajar_fidone,
)


SynchrotronRadiationPower = physics.function(psync_albajar_fidone, "pden_plasma_sync_mw")


ImpurityRadiationTotals = impurity_radiation.function(
    impurity_radiation_totals_from_indexed_impurities,
    "pden_impurity_rad_total_mw",
    "pden_impurity_core_rad_total_mw",
    reads={
        "f_nd_impurity_electron_array_0": V.impurity_radiation.f_nd_impurity_electron_array[0],
        "f_nd_impurity_electron_array_1": V.impurity_radiation.f_nd_impurity_electron_array[1],
    },
)


PlasmaRadiationPowers = physics.function(
    combine_radiation_powers,
    "pden_plasma_core_rad_mw_unclipped",
    "pden_plasma_outer_rad_mw_unclipped",
    "pden_plasma_rad_mw",
)
