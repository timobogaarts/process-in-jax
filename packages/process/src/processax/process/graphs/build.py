"""Tokamak radial and vertical build nodes."""


from processax.process.graphs.paths import build, tfcoil
from processax.process.models.build import (
    calculate_divertor_geometry_conventional,
    calculate_divertor_geometry_spherical_tokamak,
    calculate_dr_shld_vv_gap_outboard,
    calculate_dr_tf_inboard,
    calculate_dr_tf_inner_bore,
    calculate_dr_tf_outboard_superconducting,
    calculate_dr_tf_wp_with_insulation,
    calculate_dx_tf_wp_conductor_max_superconducting,
    calculate_dz_blkt_upper,
    calculate_r_cp_top_from_tf_inboard_out,
    calculate_r_shld_inboard_inner,
    calculate_r_shld_outboard_outer,
    calculate_r_tf_inboard_radii_no_cs_precomp,
    calculate_r_tf_inboard_radii_tf_outside_cs,
    calculate_r_tf_outboard_mid_dshape,
    calculate_r_tf_outboard_mid_picture_frame,
    calculate_r_tf_outboard_mid_unrippled,
    calculate_rbld,
    calculate_ripple_b_tf_plasma_edge_fitted,
    calculate_ripple_b_tf_plasma_edge_picture_frame,
    calculate_tf_top_height_double_null,
    calculate_tf_top_height_single_null,
    calculate_vacuum_vessel_and_shield_radii,
    calculate_z_plasma_xpoint,
    calculate_z_tf_inside_half,
)

PlasmaXpointHeights = build.function(
    calculate_z_plasma_xpoint,
    "z_plasma_xpoint_upper",
    "z_plasma_xpoint_lower",
)


DzBlktUpper = build.function(calculate_dz_blkt_upper, "dz_blkt_upper")


# Divertor geometry: conventional or spherical tokamak.
DivertorGeometryConventional = build.function(
    calculate_divertor_geometry_conventional,
    "dz_xpoint_divertor",
    "rspo",
)


DivertorGeometrySphericalTokamak = build.function(
    calculate_divertor_geometry_spherical_tokamak,
    "dz_xpoint_divertor",
)


ZTfInsideHalf = build.function(
    calculate_z_tf_inside_half,
    "z_tf_inside_half",
)


# Top height: single or double null.


TfTopHeightSingleNull = build.function(
    calculate_tf_top_height_single_null, "z_tf_top", "dz_tf_upper_lower_midplane"
)


TfTopHeightDoubleNull = build.function(
    calculate_tf_top_height_double_null, "z_tf_top", "dz_tf_upper_lower_midplane"
)


BlktUpperThickness = build.function(calculate_dz_blkt_upper, "dz_blkt_upper")


DrTfInboardFromWindingPack = build.function(
    calculate_dr_tf_inboard,
    "dr_tf_inboard",
)


DrTfWpWithInsulationFromInboardBuild = tfcoil.function(
    calculate_dr_tf_wp_with_insulation,
    "dr_tf_wp_with_insulation",
)


TfInboardRadiiTfOutsideCs = build.function(
    calculate_r_tf_inboard_radii_tf_outside_cs,
    "dr_cs_bore",
    "dr_cs_precomp",
    "r_tf_inboard_in",
    "r_tf_inboard_mid",
    "r_tf_inboard_out",
)


TfInboardRadiiNoCsPrecomp = build.function(
    calculate_r_tf_inboard_radii_no_cs_precomp,
    "dr_cs_bore",
    "dr_cs_precomp",
    "r_tf_inboard_in",
    "r_tf_inboard_mid",
    "r_tf_inboard_out",
)


ShldInboardInnerRadius = build.function(
    calculate_r_shld_inboard_inner,
    "r_shld_inboard_inner",
)


ShldOutboardOuterRadius = build.function(
    calculate_r_shld_outboard_outer,
    "r_shld_outboard_outer",
)


DrTfOutboardSuperconducting = build.function(
    calculate_dr_tf_outboard_superconducting, "dr_tf_outboard"
)


WpConductorMaxWidthSuperconducting = tfcoil.function(
    calculate_dx_tf_wp_conductor_max_superconducting, "dx_tf_wp_conductor_max"
)


TfOutboardMidUnrippled = build.function(
    calculate_r_tf_outboard_mid_unrippled, "r_tf_outboard_mid_unrippled"
)


# Outboard ripple constraint: D-shape or picture-frame variant.
TfOutboardMidDShape = build.function(
    calculate_r_tf_outboard_mid_dshape,
    "r_tf_outboard_mid",
)


# Plasma-edge ripple: fitted or picture-frame variant.
TfOutboardEdgeRipple = tfcoil.function(
    calculate_ripple_b_tf_plasma_edge_fitted,
    "ripple_b_tf_plasma_edge",
)


TfOutboardMidPictureFrame = build.function(
    calculate_r_tf_outboard_mid_picture_frame,
    "r_tf_outboard_mid",
)


TfOutboardEdgeRipplePictureFrame = tfcoil.function(
    calculate_ripple_b_tf_plasma_edge_picture_frame,
    "ripple_b_tf_plasma_edge",
)


ShldVvGapOutboard = build.function(
    calculate_dr_shld_vv_gap_outboard, "dr_shld_vv_gap_outboard"
)


TfInnerBore = build.function(calculate_dr_tf_inner_bore, "dr_tf_inner_bore")


VacuumVesselAndShieldRadiiTfOutsideCs = build.function(
    calculate_vacuum_vessel_and_shield_radii,
    "r_vv_inboard_out",
    "r_sh_inboard_in",
    "r_sh_inboard_out",
)


RadialBuildToPlasmaCentre = build.function(
    calculate_rbld,
    "rbld",
)


RCpTopFromTfInboardOut = build.function(
    calculate_r_cp_top_from_tf_inboard_out, "r_cp_top"
)
