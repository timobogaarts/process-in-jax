"""First-wall geometry, heat-load and neutron-flux nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    build,
    first_wall,
    physics,
)
from processax.process.models.fw import (
    calculate_first_wall_outputs,
    calculate_first_wall_outputs_double_null,
    calculate_first_wall_outputs_dshaped_double_null,
    calculate_radiated_wall_load_scaled_plasma_surface,
    set_fw_geometry,
)

# First wall: elliptical single null, elliptical double null, or D-shaped double null.


FirstWallSingleNull = first_wall.function(
    calculate_first_wall_outputs,
    "a_fw_inboard",
    "a_fw_outboard",
    "a_fw_total",
    V.physics.p_fw_alpha_mw,
    V.physics.pflux_fw_neutron_mw,
)


FirstWallDoubleNull = first_wall.function(
    calculate_first_wall_outputs_double_null,
    "a_fw_inboard",
    "a_fw_outboard",
    "a_fw_total",
    V.physics.p_fw_alpha_mw,
    V.physics.pflux_fw_neutron_mw,
)


FirstWallDShapedDoubleNull = first_wall.function(
    calculate_first_wall_outputs_dshaped_double_null,
    "a_fw_inboard",
    "a_fw_outboard",
    "a_fw_total",
    V.physics.p_fw_alpha_mw,
    V.physics.pflux_fw_neutron_mw,
)


FirstWallGeometry = build.function(
    set_fw_geometry,
    "dr_fw_inboard",
    "dr_fw_outboard",
)


RadiatedWallLoad = physics.function(
    calculate_radiated_wall_load_scaled_plasma_surface,
    "pflux_fw_rad_mw",
    V.constraints.pflux_fw_rad_max_mw,
)
