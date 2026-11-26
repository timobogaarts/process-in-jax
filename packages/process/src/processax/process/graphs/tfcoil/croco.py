"""CroCo (cross-conductor) REBCO TF coil nodes."""

import cottax.assemblies.jax as cx
from cottax.assemblies.jax import V

from processax.process.graphs.paths import superconducting_tfcoil, tfcoil
from processax.process.models.tfcoil.croco import (
    croco_averaged_turn_geometry_from_current_per_turn,
    croco_cable_geometry,
    croco_cable_space_properties,
    croco_inboard_areas_and_fractions,
    croco_superconductor_properties_gl_rebco,
    croco_superconductor_properties_hijc_rebco,
    croco_turn_cable_space_cooling_fraction,
    tf_current_sharing_residual_gl_rebco,
    tf_current_sharing_residual_hijc_rebco,
    tf_current_sharing_start_rebco,
)
from processax.process.graphs.tfcoil.superconducting import TfTemperatureMargin


# Turn geometry from current per turn, with the turn-dimension flags off.
CrocoAveragedTurnGeometryFromCurrentPerTurn = tfcoil.function(
    croco_averaged_turn_geometry_from_current_per_turn,
    "a_tf_turn_insulation",
    "n_tf_coil_turns",
    "dx_tf_turn_general",
    V.superconducting_tfcoil.dr_tf_turn,
    V.superconducting_tfcoil.dx_tf_turn,
    "dx_tf_turn_conduit_full_average",
    V.superconducting_tfcoil.dx_tf_turn_cable_space_average,
)


CrocoCableSpaceProperties = superconducting_tfcoil.function(
    croco_cable_space_properties,
    "dia_tf_turn_croco_cable",
    V.tfcoil.a_tf_turn_cable_space_no_void,
    "a_tf_turn_cable_space_effective",
    V.tfcoil.a_tf_turn_steel,
)


CrocoCableGeometry = superconducting_tfcoil.function(
    croco_cable_geometry,
    "dia_tf_croco_strand_tape_region",
    "n_tf_croco_strand_hts_tapes",
    "a_tf_croco_strand_copper_total",
    "a_tf_croco_strand_hastelloy",
    "a_tf_croco_strand_solder",
    "a_tf_croco_strand_rebco",
    "a_tf_croco_strand",
    "dr_tf_hts_tape",
    "dx_tf_hts_tape_total",
    "dx_tf_croco_strand_tape_stack",
    reads={
        "dia_croco_strand": V.superconducting_tfcoil.dia_tf_turn_croco_cable,
        "dx_croco_strand_copper": V.superconducting_tfcoil.dx_tf_croco_strand_copper,
        "dx_hts_tape_rebco": V.superconducting_tfcoil.dx_tf_hts_tape_rebco,
        "dx_hts_tape_copper": V.superconducting_tfcoil.dx_tf_hts_tape_copper,
        "dx_hts_tape_hastelloy": V.superconducting_tfcoil.dx_tf_hts_tape_hastelloy,
    },
)


CrocoInboardAreasAndFractions = tfcoil.function(
    croco_inboard_areas_and_fractions,
    "a_tf_wp_coolant_channels",
    "a_tf_wp_conductor",
    "a_tf_wp_extra_void",
    "a_tf_coil_wp_turn_insulation",
    "a_tf_wp_steel",
    V.superconducting_tfcoil.a_tf_coil_inboard_steel,
    V.superconducting_tfcoil.f_a_tf_coil_inboard_steel,
    V.superconducting_tfcoil.a_tf_coil_inboard_insulation,
    V.superconducting_tfcoil.f_a_tf_coil_inboard_insulation,
)


CrocoTurnCableSpaceCoolingFraction = superconducting_tfcoil.function(
    croco_turn_cable_space_cooling_fraction,
    "f_a_tf_turn_cable_space_cooling",
)


# CroCo superconductor properties, one variant per REBCO critical surface.
HazeltonZhaiRebcoCrocoSuperconductorProperties = tfcoil.function(
    croco_superconductor_properties_hijc_rebco,
    "j_tf_wp_critical",
    "j_crit_str_tf",
    V.superconducting_tfcoil.f_c_tf_turn_operating_critical,
    V.superconducting_tfcoil.j_tf_coil_turn,
    V.superconducting_tfcoil.j_tf_superconductor,
    V.superconducting_tfcoil.cur_tf_turn_croco_strand_critical,
    V.superconducting_tfcoil.c_tf_turn_cables_critical,
    V.superconducting_tfcoil.j_tf_superconductor_critical,
    V.superconducting_tfcoil.b_tf_superconductor_critical_zero_temp_strain,
    V.superconducting_tfcoil.temp_tf_superconductor_critical_zero_field_strain,
    reads={
        "b_tf_inboard_peak": V.tfcoil.b_tf_inboard_peak_with_ripple,
        "cur_tf_turn": V.tfcoil.c_tf_turn,
        "temp_tf_peak": V.tfcoil.tftmp,
    },
)


DurhamRebcoCrocoSuperconductorProperties = tfcoil.function(
    croco_superconductor_properties_gl_rebco,
    "j_tf_wp_critical",
    "j_crit_str_tf",
    V.superconducting_tfcoil.f_c_tf_turn_operating_critical,
    V.superconducting_tfcoil.j_tf_coil_turn,
    V.superconducting_tfcoil.j_tf_superconductor,
    V.superconducting_tfcoil.cur_tf_turn_croco_strand_critical,
    V.superconducting_tfcoil.c_tf_turn_cables_critical,
    V.superconducting_tfcoil.j_tf_superconductor_critical,
    V.superconducting_tfcoil.b_tf_superconductor_critical_zero_temp_strain,
    V.superconducting_tfcoil.temp_tf_superconductor_critical_zero_field_strain,
    reads={
        "b_tf_inboard_peak": V.tfcoil.b_tf_inboard_peak_with_ripple,
        "cur_tf_turn": V.tfcoil.c_tf_turn,
        "temp_tf_peak": V.tfcoil.tftmp,
        "strain": V.tfcoil.str_wp,
    },
)


# CroCo temperature margin: the REBCO tapes start from the operating temperature.
RebcoCurrentSharingStart = tfcoil.function(tf_current_sharing_start_rebco, cx.start(V.tfcoil.temp_tf_current_sharing))


DurhamRebcoCrocoTemperatureMargin = TfTemperatureMargin(
    start=RebcoCurrentSharingStart,
    current_sharing=tfcoil.residual(tf_current_sharing_residual_gl_rebco, "temp_tf_current_sharing"),
)


HazeltonZhaiRebcoCrocoTemperatureMargin = TfTemperatureMargin(
    start=RebcoCurrentSharingStart,
    current_sharing=tfcoil.residual(tf_current_sharing_residual_hijc_rebco, "temp_tf_current_sharing"),
)
