"""TF coil stress chain: field and force, peak stress and strain nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    tfcoil,
)
from processax.process.models.tfcoil.stress import (
    N_RADIAL_ARRAY,
    tf_field_and_force_clamped_joints,
    tf_stress_extended_plane_strain_bucked_case,
    tf_stress_plane_stress_bucked_case,
)


# TF field and force; clamped joints, the default.
TfFieldAndForceClampedJoints = tfcoil.function(
    tf_field_and_force_clamped_joints,
    "cforce",
    "vforce",
    "vforce_outboard",
    V.superconducting_tfcoil.vforce_inboard_tot,
)


# TF peak stress and strain: one variant per stress model, bucking and turn geometry.


# Averaged turn: one cable-space width.
TfStressPlaneStressBuckedCaseAveragedTurn = tfcoil.function(
    tf_stress_plane_stress_bucked_case,
    "sig_tf_wp",
    "sig_tf_case",
    "str_wp",
    "casestr",
    "insstrain",
    reads={
        "dx_tf_turn_cable_space_eyoung": "dx_tf_turn_cable_space_average",
        "n_radial_array": N_RADIAL_ARRAY,
    },
)


# Integer turns: radial cable-space dimension.
TfStressPlaneStressBuckedCaseIntegerTurn = tfcoil.function(
    tf_stress_plane_stress_bucked_case,
    "sig_tf_wp",
    "sig_tf_case",
    "str_wp",
    "casestr",
    "insstrain",
    reads={
        "dx_tf_turn_cable_space_eyoung": "dr_tf_turn_cable_space",
        "n_radial_array": N_RADIAL_ARRAY,
    },
)


# Extended plane strain, averaged turn.
TfStressExtendedPlaneStrainBuckedCaseAveragedTurn = tfcoil.function(
    tf_stress_extended_plane_strain_bucked_case,
    "sig_tf_wp",
    "sig_tf_case",
    "str_wp",
    reads={
        "dx_tf_turn_cable_space_eyoung": "dx_tf_turn_cable_space_average",
        "n_radial_array": N_RADIAL_ARRAY,
    },
)
