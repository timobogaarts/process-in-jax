"""Where the CS and the PF coils are: cross-sections, filament placement, coil centres."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    pf_coil,
)
from processax.process.models.pfcoil.geometry import (
    calculate_cs_geometry_ports,
    calculate_cs_turn_geometry_eu_demo_from_turns,
    calculate_pf_coil_placement_spherical_tokamak,
    calculate_pf_coil_placement_reference,
    calculate_pf_coil_positions,
    calculate_pf_coil_positions_no_central_solenoid,
)

CSCoilGeometry = pf_coil.function(
    calculate_cs_geometry_ports,
    "z_cs_upper",
    "z_cs_lower",
    "r_cs_middle",
    "z_cs_middle",
    "r_cs_outer",
    "r_cs_inner",
    "a_cs_poloidal",
    "a_cs_toroidal",
    "dz_cs_full",
    "dr_cs_full",
)


CSCoilTurnGeometry = pf_coil.function(
    calculate_cs_turn_geometry_eu_demo_from_turns,
    "a_cs_turn",
    "dz_cs_turn",
    "dr_cs_turn",
    "radius_cs_turn_cable_space",
    V.cs_fatigue.dr_cs_turn_conduit,
    V.cs_fatigue.dz_cs_turn_conduit,
)


# Coil placement: the reference topology, or spherical tokamaks.
PFCoilPlacement = pf_coil.function(
    calculate_pf_coil_placement_reference,
    "r_pf_outside_tf_midplane",
    "r_pf_coil_middle_group_array",
    "z_pf_coil_middle_group_array",
)


PFCoilPlacementSphericalTokamak = pf_coil.function(
    calculate_pf_coil_placement_spherical_tokamak,
    "r_pf_outside_tf_midplane",
    "r_pf_coil_middle_group_array",
    "z_pf_coil_middle_group_array",
)


# Coil positions, with and without a central solenoid.
PFCoilPositions = pf_coil.function(
    calculate_pf_coil_positions, "r_pf_coil_middle", "z_pf_coil_middle"
)


PFCoilPositionsNoCentralSolenoid = pf_coil.function(
    calculate_pf_coil_positions_no_central_solenoid,
    "r_pf_coil_middle",
    "z_pf_coil_middle",
)
