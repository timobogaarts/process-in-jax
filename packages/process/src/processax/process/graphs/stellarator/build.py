"""Stellarator build nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    build,
    first_wall,
)
from processax.process.models.stellarator.build import (
    calculate_a_fw_total_no_powerflow,
    calculate_a_fw_total_with_powerflow,
    calculate_blktmodel_blanket_thickness,
    calculate_build,
)

BlktmodelBlanketThickness = build.function(
    calculate_blktmodel_blanket_thickness,
    "dr_blkt_inboard",
    "dr_blkt_outboard",
    "dz_shld_upper",
)


Build = build.function(
    calculate_build,
    "dz_blkt_upper",
    "dr_fw_inboard",
    "dr_fw_outboard",
    "dr_bore",
    "rbld",
    "required_radial_space",
    "available_radial_space",
    "r_shld_inboard_inner",
    "r_shld_outboard_outer",
    "dr_tf_outboard",
    "dr_shld_vv_gap_outboard",
    "r_tf_outboard_mid",
    "rspo",
    V.first_wall.a_fw_total_unadjusted,
)


AFwTotalNoPowerflow = first_wall.function(
    calculate_a_fw_total_no_powerflow,
    "a_fw_total",
)


AFwTotalWithPowerflow = first_wall.function(
    calculate_a_fw_total_with_powerflow,
    "a_fw_total",
)
