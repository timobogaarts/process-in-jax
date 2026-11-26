"""Stellarator first-wall and blanket S1 and S5 nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    fwbs,
)
from processax.process.models.stellarator.stellarator_fwbs_s1_s5 import (
    calculate_cryostat_and_vv_geometry,
    calculate_fw_blanket_shield_geometry_no_powerflow,
    calculate_fw_blanket_shield_geometry_with_powerflow,
)

FwBlanketShieldGeometryNoPowerflow = fwbs.function(
    calculate_fw_blanket_shield_geometry_no_powerflow,
    "life_fw_fpy",
    V.first_wall.a_fw_inboard,
    V.first_wall.a_fw_outboard,
    V.build.a_blkt_total_surface,
    V.build.a_blkt_inboard_surface,
    V.build.a_blkt_outboard_surface,
    "vol_blkt_inboard",
    "vol_blkt_outboard",
    "vol_blkt_total",
    V.build.a_shld_total_surface,
    V.build.a_shld_inboard_surface,
    V.build.a_shld_outboard_surface,
    "vol_shld_total",
    "pnucloss",
    "wallpf",
)

FwBlanketShieldGeometryWithPowerflow = fwbs.function(
    calculate_fw_blanket_shield_geometry_with_powerflow,
    "life_fw_fpy",
    V.first_wall.a_fw_inboard,
    V.first_wall.a_fw_outboard,
    V.build.a_blkt_total_surface,
    V.build.a_blkt_inboard_surface,
    V.build.a_blkt_outboard_surface,
    "vol_blkt_inboard",
    "vol_blkt_outboard",
    "vol_blkt_total",
    V.build.a_shld_total_surface,
    V.build.a_shld_inboard_surface,
    V.build.a_shld_outboard_surface,
    "vol_shld_total",
    "pnucloss",
    "wallpf",
)


CryostatAndVvGeometry = fwbs.function(
    calculate_cryostat_and_vv_geometry,
    "r_cryostat_inboard",
    "vol_cryostat",
    "vol_vv",
    "m_vv",
    "dewmkg",
)
