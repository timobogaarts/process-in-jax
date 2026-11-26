"""Central Solenoid stresses."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import pf_coil
from processax.process.models.pfcoil.stresses import (
    calculate_cs_stresses_from_full_width_current,
)

CSCoilStresses = pf_coil.function(
    calculate_cs_stresses_from_full_width_current,
    "stress_hoop_cs_inner",
    "stress_z_cs_self_peak_midplane",
    "forc_z_cs_self_peak_midplane",
    "stress_radial_cs_peak",
    "stress_radial_cs_inner",
    "stress_shear_cs_peak",
    "stress_mises_cs_peak",
    reads={
        "f_poisson_cs_structure": V.tfcoil.poisson_steel,
    },
)
