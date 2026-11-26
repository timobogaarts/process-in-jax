"""Device-agnostic TF coil nodes, shared by the superconducting coil."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    superconducting_tfcoil,
    tfcoil,
)
from processax.process.models.tfcoil.base import (
    calculate_r_b_tf_inboard_peak,
    calculate_tf_global_geometry_circular_case,
    calculate_tf_global_geometry_straight_case,
    dr_tf_plasma_case_from_fraction,
    dr_tf_plasma_case_from_input,
    dx_tf_side_case_min_from_fraction,
    generic_tf_coil_area_and_masses,
    tf_coil_self_inductance_d_shape,
    tf_coil_self_inductance_picture_frame,
    tf_coil_shape_inner_d_shape_double_null,
    tf_coil_shape_inner_d_shape_single_null,
    tf_coil_shape_inner_picture_frame_tart,
    tf_current,
    tf_stored_magnetic_energy,
)


# TF global geometry: circular or straight plasma case.
TfGlobalGeometryCircularCase = superconducting_tfcoil.function(
    calculate_tf_global_geometry_circular_case,
    "rad_tf_coil_inboard_toroidal_half",
    "tan_theta_coil",
    V.tfcoil.a_tf_inboard_total,
    "r_tf_outboard_in",
    "r_tf_outboard_out",
    V.tfcoil.dx_tf_inboard_out_toroidal,
    V.tfcoil.a_tf_leg_outboard,
    V.tfcoil.dr_tf_full_midplane,
    V.tfcoil.dr_tf_internal_midplane,
)


TfGlobalGeometryStraightCase = superconducting_tfcoil.function(
    calculate_tf_global_geometry_straight_case,
    "rad_tf_coil_inboard_toroidal_half",
    "tan_theta_coil",
    V.tfcoil.a_tf_inboard_total,
    "r_tf_outboard_in",
    "r_tf_outboard_out",
    V.tfcoil.dx_tf_inboard_out_toroidal,
    V.tfcoil.a_tf_leg_outboard,
    V.tfcoil.dr_tf_full_midplane,
    V.tfcoil.dr_tf_internal_midplane,
)


# Settles `dr_tf_plasma_case` from the requested thickness, clamped at the minimum the geometry allows.
DrTfPlasmaCaseFromInput = tfcoil.function(
    dr_tf_plasma_case_from_input,
    "dr_tf_plasma_case",
    reads={"dr_tf_plasma_case": "dr_tf_plasma_case_requested"},
)


DrTfPlasmaCaseFromFraction = tfcoil.function(
    dr_tf_plasma_case_from_fraction,
    "dr_tf_plasma_case",
)


DxTfSideCaseMinFromFraction = tfcoil.function(
    dx_tf_side_case_min_from_fraction,
    "dx_tf_side_case_min",
)


RBTfInboardPeak = tfcoil.function(
    calculate_r_b_tf_inboard_peak,
    "r_b_tf_inboard_peak",
)


TfCurrent = tfcoil.function(
    tf_current,
    "b_tf_inboard_peak_symmetric",
    "c_tf_total",
    V.superconducting_tfcoil.c_tf_coil,
    "j_tf_coil_full_area",
)


# TF coil shape: D-shaped (single or double null) or picture-frame.
TfCoilShapeDShapeSingleNull = tfcoil.function(
    tf_coil_shape_inner_d_shape_single_null,
    "len_tf_coil",
    "tfa",
    "tfb",
    "r_tf_arc",
    "z_tf_arc",
)


TfCoilShapeDShapeDoubleNull = tfcoil.function(
    tf_coil_shape_inner_d_shape_double_null,
    "len_tf_coil",
    "tfa",
    "tfb",
    "r_tf_arc",
    "z_tf_arc",
)


TfCoilShapePictureFrameTart = tfcoil.function(
    tf_coil_shape_inner_picture_frame_tart,
    "len_tf_coil",
    "tfa",
    "tfb",
    "r_tf_arc",
    "z_tf_arc",
)


# TF self-inductance: D-shaped or picture-frame.
TfCoilSelfInductanceDShape = tfcoil.function(
    tf_coil_self_inductance_d_shape,
    "ind_tf_coil",
)


TfCoilSelfInductancePictureFrame = tfcoil.function(
    tf_coil_self_inductance_picture_frame,
    "ind_tf_coil",
)


TfStoredMagneticEnergy = tfcoil.function(
    tf_stored_magnetic_energy,
    "e_tf_magnetic_stored_total",
    "e_tf_magnetic_stored_total_gj",
    "e_tf_coil_magnetic_stored",
)


GenericTfCoilAreaAndMasses = tfcoil.function(
    generic_tf_coil_area_and_masses,
    "tfocrn",
    "tficrn",
    "tfcryoarea",
)
