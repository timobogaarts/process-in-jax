"""Stellarator coil geometry, winding-pack and material nodes."""

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    build,
    stellarator,
    tfcoil,
)
from processax.process.models.stellarator.coils.calculate import (
    calculate_bi2212_winding_pack_intersect_inputs,
    calculate_casing,
    calculate_coil_cross_sectional_area,
    calculate_coil_half_widths,
    calculate_coil_radial_thickness,
    calculate_coil_toroidal_thickness,
    calculate_coils_summary_variables,
    calculate_croco_rebco_winding_pack_intersect_inputs,
    calculate_current,
    calculate_durham_nbti_winding_pack_intersect_inputs,
    calculate_durham_rebco_winding_pack_intersect_inputs,
    calculate_horizontal_ports,
    calculate_iter_nb3sn_winding_pack_intersect_inputs,
    calculate_len_tf_coil,
    calculate_old_lubell_nbti_winding_pack_intersect_inputs,
    calculate_plasma_facing_coil_area,
    calculate_stored_magnetic_energy,
    calculate_tfcryoarea,
    calculate_user_defined_nb3sn_winding_pack_intersect_inputs,
    calculate_vertical_ports,
    calculate_winding_pack_geometry,
    calculate_wst_nb3sn_winding_pack_intersect_inputs,
    calculate_z_tf_inside_half,
    select_coil_coil_toroidal_gap,
    winding_pack_post_intersect,
)

CoilToroidalThickness = tfcoil.function(
    calculate_coil_toroidal_thickness, "dx_tf_inboard_out_toroidal"
)


CoilRadialThickness = build.function(
    calculate_coil_radial_thickness,
    "dr_tf_inboard",
)


CoilCrossSectionalArea = tfcoil.function(
    calculate_coil_cross_sectional_area,
    "a_tf_leg_outboard",
    "a_tf_coil_inboard_case",
    reads={"a_tf_wp_with_insulation": V.tfcoil.a_tf_wp_with_insulation},
)


CoilHalfWidths = tfcoil.function(calculate_coil_half_widths, "tfocrn", "tficrn")


PlasmaFacingCoilArea = tfcoil.function(
    calculate_plasma_facing_coil_area, "tfsai", "tfsao"
)


CoilCoilToroidalGap = tfcoil.function(
    select_coil_coil_toroidal_gap,
    "toroidalgap",
)


CoilsSummaryVariables = tfcoil.function(
    calculate_coils_summary_variables,
    "a_tf_inboard_total",
    "c_tf_total",
    "j_tf_coil_full_area",
    "r_b_tf_inboard_peak_symmetric",
    reads={"awp_rad": V.tfcoil.dr_tf_wp_with_insulation},
)


StoredMagneticEnergy = tfcoil.function(
    calculate_stored_magnetic_energy,
    "e_tf_magnetic_stored_total_gj",
)


WindingPackGeometry = tfcoil.function(
    calculate_winding_pack_geometry, "a_tf_turn_cable_space_no_void", "a_tf_turn_steel"
)


# Not a stored field: threaded through the winding-pack and summary nodes.
CoilCurrent = stellarator.function(
    calculate_current,
    "coilcurrent",
    "f_st_i_total",
)


# Pre-`intersect` winding-pack inputs, by `.tfcoil.i_tf_sc_mat`.


# Sampling divisors per material; CroCo REBCO differs.
_ORDINARY    = {"sample_lower_divisor": 40.0, "guess_divisor": 10.0}
_CROCO_REBCO = {"sample_lower_divisor": 150.0, "guess_divisor": 20.0}

_INTERSECT_OUTPUTS = ("wp_width_r", "lhs", "rhs", cx.start(V.stellarator.wp_width_r_min))  # the guess is where the intersect's unknown starts

IterNb3snWindingPackIntersectInputs        = stellarator.function(calculate_iter_nb3sn_winding_pack_intersect_inputs, *_INTERSECT_OUTPUTS, reads=_ORDINARY)
Bi2212WindingPackIntersectInputs           = stellarator.function(calculate_bi2212_winding_pack_intersect_inputs, *_INTERSECT_OUTPUTS, reads=_ORDINARY)
OldLubellNbtiWindingPackIntersectInputs    = stellarator.function(calculate_old_lubell_nbti_winding_pack_intersect_inputs, *_INTERSECT_OUTPUTS, reads=_ORDINARY)
UserDefinedNb3snWindingPackIntersectInputs = stellarator.function(calculate_user_defined_nb3sn_winding_pack_intersect_inputs, *_INTERSECT_OUTPUTS, reads=_ORDINARY)
WstNb3snWindingPackIntersectInputs         = stellarator.function(calculate_wst_nb3sn_winding_pack_intersect_inputs, *_INTERSECT_OUTPUTS, reads=_ORDINARY)
CrocoRebcoWindingPackIntersectInputs       = stellarator.function(calculate_croco_rebco_winding_pack_intersect_inputs, *_INTERSECT_OUTPUTS, reads=_CROCO_REBCO)
DurhamNbtiWindingPackIntersectInputs       = stellarator.function(calculate_durham_nbti_winding_pack_intersect_inputs, *_INTERSECT_OUTPUTS, reads=_ORDINARY)
DurhamRebcoWindingPackIntersectInputs      = stellarator.function(calculate_durham_rebco_winding_pack_intersect_inputs, *_INTERSECT_OUTPUTS, reads=_ORDINARY)


WindingPackTotalSizePost = tfcoil.function(
    winding_pack_post_intersect,
    "b_tf_inboard_peak_symmetric",
    "dx_tf_wp_primary_toroidal",
    "dx_tf_wp_secondary_toroidal",
    "dr_tf_wp_with_insulation",
    "j_tf_wp",
    "n_tf_coil_turns",
    "c_tf_turn",
    "a_tf_wp_conductor",
    "a_tf_wp_extra_void",
    "a_tf_coil_wp_turn_insulation",
    "a_tf_wp_steel",
    V.tfcoil.a_tf_wp_no_insulation,
    V.tfcoil.a_tf_wp_with_insulation,
)


CoilCasing = tfcoil.function(
    calculate_casing, "dr_tf_plasma_case", "dx_tf_side_case_min"
)


VerticalPorts = stellarator.function(
    calculate_vertical_ports,
    "vporttmax",
    "vportpmax",
    "vportamax",
)


HorizontalPorts = stellarator.function(
    calculate_horizontal_ports,
    "hporttmax",
    "hportpmax",
    "hportamax",
)


ZTfInsideHalf = build.function(
    calculate_z_tf_inside_half,
    "z_tf_inside_half",
)


LenTfCoil = tfcoil.function(
    calculate_len_tf_coil,
    "len_tf_coil",
)


TfCryoArea = tfcoil.function(
    calculate_tfcryoarea,
    "tfcryoarea",
)
