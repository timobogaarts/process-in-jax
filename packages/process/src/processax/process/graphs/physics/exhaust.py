"""Exhaust and divertor metric nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import physics
from processax.process.models.physics.exhaust import (
    calculate_eu_demo_re_attachment_metric,
    calculate_psep_over_r_metric,
    calculate_radiation_fraction,
)

RadiationFraction = physics.function(
    calculate_radiation_fraction,
    "f_p_plasma_separatrix_rad",
    reads={
        "p_plasma_heating_mw": V.physics.p_plasma_heating_total_mw,
    },
)


EuDemoReAttachmentMetric = physics.function(
    calculate_eu_demo_re_attachment_metric,
    "p_div_bt_q_aspect_rmajor_mw",
    reads={
        "p_plasma_separatrix_mw": V.physics.p_plasma_separatrix_mw_raw,
    },
)


PsepOverRMetric = physics.function(
    calculate_psep_over_r_metric,
    "p_plasma_separatrix_rmajor_mw",
    reads={
        "p_plasma_separatrix_mw": V.physics.p_plasma_separatrix_mw_raw,
    },
)
