"""Wiring of `Cryostat`: the minimal closure for `.fwbs.r_cryostat_inboard`."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import fwbs
from processax.process.models.cryostat import (
    calculate_external_cryo_geometry,
)

Cryostat = fwbs.function(
    calculate_external_cryo_geometry,
    "r_cryostat_inboard",
    V.blanket.dz_pf_cryostat,
    "z_cryostat_half_inside",
    V.buildings.dz_tf_cryostat,
    "vol_cryostat_internal",
    "vol_cryostat",
    "dewmkg",
)
