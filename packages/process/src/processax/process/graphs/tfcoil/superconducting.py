"""CICC superconducting TF coil nodes."""

import jax.numpy as jnp
import cottax.assemblies.jax as cx
import equinox as eqx
from cottax.assemblies.jax import Explicit, Implicit, V

from processax.process.graphs.paths import (
    superconducting_tfcoil,
    tfcoil,
)
from processax.process.models.tfcoil.superconducting import (
    calculate_a_tf_turn,
    calculate_vv_stress_on_quench,
    cicc_averaged_turn_geometry_from_current_per_turn,
    cicc_integer_turn_geometry,
    cicc_superconductor_properties_durham_nbti,
    cicc_superconductor_properties_itersc,
    cicc_superconductor_properties_lubell_nbti,
    cicc_superconductor_properties_wst_nb3sn,
    dx_tf_side_case_double_rectangular,
    dx_tf_side_case_rectangular,
    dx_tf_side_case_trapezoidal,
    peak_b_tf_inboard_with_ripple_flat,
    peak_b_tf_inboard_with_ripple_kovari,
    superconducting_tf_coil_areas_and_masses_conventional,
    superconducting_tf_coil_areas_and_masses_spherical_tokamak,
    superconducting_tf_wp_geometry_double_rectangular,
    superconducting_tf_wp_geometry_rectangular,
    superconducting_tf_wp_geometry_trapezoidal,
    tf_case_areas_circular_front,
    tf_case_areas_straight_front,
    tf_cicc_inboard_areas_and_fractions,
    tf_current_sharing_residual_iter_nb3sn,
    tf_current_sharing_residual_lubell_nbti,
    tf_current_sharing_residual_wst_nb3sn,
    tf_current_sharing_start_iter_nb3sn,
    tf_current_sharing_start_lubell_nbti,
    tf_current_sharing_start_wst_nb3sn,
    tf_temperature_margin,
    tf_wp_currents,
)

_RIPPLE_FIT_COEFFICIENTS = {
    16: (0.28101, 1.8481, -0.88159, 0.93834),
    18: (0.29153, 1.81600, -0.84178, 0.90426),
    20: (0.29853, 1.82130, -0.85031, 0.89808),
}


_WP_GEOMETRY_OUTPUTS = (
    "r_tf_wp_inboard_inner",
    "r_tf_wp_inboard_outer",
    "r_tf_wp_inboard_centre",
    "dx_tf_wp_toroidal_min",
    "dr_tf_wp_no_insulation",
    "dx_tf_wp_primary_toroidal",
    "dx_tf_wp_secondary_toroidal",
    "dx_tf_wp_toroidal_average",
    "a_tf_wp_with_insulation",
    "a_tf_wp_no_insulation",
    "a_tf_wp_ground_insulation",
)  # output order shared by the winding-pack geometry nodes


# Winding-pack geometry: rectangular, double-rectangular or trapezoidal.
SuperconductingTfWpGeometryRectangular = superconducting_tfcoil.function(
    superconducting_tf_wp_geometry_rectangular,
    "r_tf_wp_inboard_inner",
    "r_tf_wp_inboard_outer",
    "r_tf_wp_inboard_centre",
    "dx_tf_wp_toroidal_min",
    "dr_tf_wp_no_insulation",
    V.tfcoil.dx_tf_wp_primary_toroidal,
    V.tfcoil.dx_tf_wp_secondary_toroidal,
    "dx_tf_wp_toroidal_average",
    "a_tf_wp_with_insulation",
    "a_tf_wp_no_insulation",
    "a_tf_wp_ground_insulation",
)


SuperconductingTfWpGeometryDoubleRectangular = superconducting_tfcoil.function(
    superconducting_tf_wp_geometry_double_rectangular,
    "r_tf_wp_inboard_inner",
    "r_tf_wp_inboard_outer",
    "r_tf_wp_inboard_centre",
    "dx_tf_wp_toroidal_min",
    "dr_tf_wp_no_insulation",
    V.tfcoil.dx_tf_wp_primary_toroidal,
    V.tfcoil.dx_tf_wp_secondary_toroidal,
    "dx_tf_wp_toroidal_average",
    "a_tf_wp_with_insulation",
    "a_tf_wp_no_insulation",
    "a_tf_wp_ground_insulation",
)


SuperconductingTfWpGeometryTrapezoidal = superconducting_tfcoil.function(
    superconducting_tf_wp_geometry_trapezoidal,
    "r_tf_wp_inboard_inner",
    "r_tf_wp_inboard_outer",
    "r_tf_wp_inboard_centre",
    "dx_tf_wp_toroidal_min",
    "dr_tf_wp_no_insulation",
    V.tfcoil.dx_tf_wp_primary_toroidal,
    V.tfcoil.dx_tf_wp_secondary_toroidal,
    "dx_tf_wp_toroidal_average",
    "a_tf_wp_with_insulation",
    "a_tf_wp_no_insulation",
    "a_tf_wp_ground_insulation",
)


# TF case areas: circular or straight front case.
TfCaseAreasCircularFront = tfcoil.function(
    tf_case_areas_circular_front,
    "a_tf_coil_inboard_case",
    "a_tf_coil_outboard_case",
    V.superconducting_tfcoil.a_tf_plasma_case,
    V.superconducting_tfcoil.a_tf_coil_nose_case
)


TfCaseAreasStraightFront = tfcoil.function(
    tf_case_areas_straight_front,
    "a_tf_coil_inboard_case",
    "a_tf_coil_outboard_case",
    V.superconducting_tfcoil.a_tf_plasma_case,
    V.superconducting_tfcoil.a_tf_coil_nose_case
)


# Sidewall case thickness: rectangular, double-rectangular or trapezoidal winding pack.
DxTfSideCaseRectangular = superconducting_tfcoil.function(
    dx_tf_side_case_rectangular,
    "dx_tf_side_case_average",
    V.tfcoil.dx_tf_side_case_peak,
)


DxTfSideCaseDoubleRectangular = superconducting_tfcoil.function(
    dx_tf_side_case_double_rectangular,
    "dx_tf_side_case_average",
    V.tfcoil.dx_tf_side_case_peak,
)


DxTfSideCaseTrapezoidal = superconducting_tfcoil.function(
    dx_tf_side_case_trapezoidal,
    "dx_tf_side_case_average",
    V.tfcoil.dx_tf_side_case_peak,
)


TfWpCurrents = tfcoil.function(
    tf_wp_currents,
    "j_tf_wp"
)


# Peak inboard field with ripple, by coil count; the fits share one body.
_PEAK_B_TF_INBOARD_WITH_RIPPLE_OUTPUTS = (
    "tf_fit_t",
    "tf_fit_z",
    "f_b_tf_inboard_peak_ripple_symmetric",
    V.tfcoil.b_tf_inboard_peak_with_ripple,
)

PeakBTfInboardWithRipple16Coils = superconducting_tfcoil.function(
    peak_b_tf_inboard_with_ripple_kovari,
    *_PEAK_B_TF_INBOARD_WITH_RIPPLE_OUTPUTS,
    reads={"coefficients": jnp.asarray(_RIPPLE_FIT_COEFFICIENTS[16])},
)


PeakBTfInboardWithRipple18Coils = superconducting_tfcoil.function(
    peak_b_tf_inboard_with_ripple_kovari,
    *_PEAK_B_TF_INBOARD_WITH_RIPPLE_OUTPUTS,
    reads={"coefficients": jnp.asarray(_RIPPLE_FIT_COEFFICIENTS[18])},
)


PeakBTfInboardWithRipple20Coils = superconducting_tfcoil.function(
    peak_b_tf_inboard_with_ripple_kovari,
    *_PEAK_B_TF_INBOARD_WITH_RIPPLE_OUTPUTS,
    reads={"coefficients": jnp.asarray(_RIPPLE_FIT_COEFFICIENTS[20])},
)


# Other coil counts: 1.09 times the symmetric peak.
PeakBTfInboardWithRippleFlatAllowance = tfcoil.function(
    peak_b_tf_inboard_with_ripple_flat, "b_tf_inboard_peak_with_ripple"
)


# CICC turn geometry: averaged or integer turns.


CiccAveragedTurnGeometryFromCurrentPerTurn = tfcoil.function(
    cicc_averaged_turn_geometry_from_current_per_turn,
    "a_tf_turn_cable_space_no_void",
    "a_tf_turn_steel",
    "a_tf_turn_insulation",
    "n_tf_coil_turns",
    "dx_tf_turn_general",
    V.superconducting_tfcoil.dr_tf_turn,
    V.superconducting_tfcoil.dx_tf_turn,
    "dx_tf_turn_conduit_full_average",
    V.superconducting_tfcoil.radius_tf_turn_cable_space_corners,
    V.superconducting_tfcoil.dx_tf_turn_cable_space_average,
    V.superconducting_tfcoil.a_tf_turn_cable_space_effective,
    V.superconducting_tfcoil.f_a_tf_turn_cable_space_cooling
)


# Integer turns: rectangular, on a fixed layers x pancakes grid.
CiccIntegerTurnGeometry = superconducting_tfcoil.function(
    cicc_integer_turn_geometry,
    "radius_tf_turn_cable_space_corners",
    "dr_tf_turn",
    "dx_tf_turn",
    V.tfcoil.a_tf_turn_cable_space_no_void,
    V.tfcoil.a_tf_turn_steel,
    V.tfcoil.a_tf_turn_insulation,
    V.tfcoil.c_tf_turn,
    V.tfcoil.n_tf_coil_turns,
    "dr_tf_turn_conduit_full",
    "dx_tf_turn_conduit_full_toroidal",
    V.tfcoil.dx_tf_turn_conduit_full_average,
    "dr_tf_turn_cable_space",
    "dx_tf_turn_cable_space",
    "dx_tf_turn_cable_space_average",
    "a_tf_turn_cable_space_effective",
    "f_a_tf_turn_cable_space_cooling",
    V.tfcoil.dx_tf_turn_general,
)


CiccInboardAreasAndFractions = tfcoil.function(
    tf_cicc_inboard_areas_and_fractions,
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


TfTurnArea = tfcoil.function(calculate_a_tf_turn, "a_tf_turn")


# TF coil areas and masses, conventional or spherical tokamak; the superconductor density is `.tfcoil.den_tf_sc_material`.


_TF_COIL_MASSES = {
    "Conventional": (
        superconducting_tf_coil_areas_and_masses_conventional,
        "m_tf_coil_wp_insulation",
        "cplen",
        "m_tf_coil_case",
        "m_tf_coil_superconductor",
        "m_tf_coil_copper",
        "m_tf_wp_steel_conduit",
        "m_tf_coil_wp_turn_insulation",
        "m_tf_coil_conductor",
        "m_tf_coil",
        "m_tf_coils_total",
    ),
    "SphericalTokamak": (
        superconducting_tf_coil_areas_and_masses_spherical_tokamak,
        "m_tf_coil_wp_insulation",
        "cplen",
        "m_tf_coil_case",
        "m_tf_coil_superconductor",
        "m_tf_coil_copper",
        "m_tf_wp_steel_conduit",
        "m_tf_coil_wp_turn_insulation",
        "m_tf_coil_conductor",
        "m_tf_coil",
        "m_tf_coils_total",
        "whtcp",
        "whttflgs",
    ),
}  # per variant


def _tf_coil_masses(arm):
    """The occupant for this arm."""
    body, *outputs = _TF_COIL_MASSES[arm]
    return tfcoil.function(
        body,
        *outputs,
        reads={
            "den_tf_sc_material": V.tfcoil.superconductor.den_superconductor,
        },
    )


SuperconductingTfCoilAreasAndMassesConventional = _tf_coil_masses("Conventional")


SuperconductingTfCoilAreasAndMassesSphericalTokamak = _tf_coil_masses("SphericalTokamak")


VvStressOnQuench = superconducting_tfcoil.function(
    calculate_vv_stress_on_quench,
    "vv_stress_quench",
)


# CICC superconductor properties, one variant per critical surface.
IterNb3snCiccSuperconductorProperties = tfcoil.function(
    cicc_superconductor_properties_itersc,
    "j_tf_wp_critical",
    "j_crit_str_tf",
    V.superconducting_tfcoil.f_c_tf_turn_operating_critical,
    V.superconducting_tfcoil.j_tf_coil_turn,
    V.superconducting_tfcoil.j_tf_superconductor,
    V.superconducting_tfcoil.c_tf_turn_cables_critical,
    V.superconducting_tfcoil.j_tf_superconductor_critical,
    V.superconducting_tfcoil.b_tf_superconductor_critical_zero_temp_strain,
    V.superconducting_tfcoil.temp_tf_superconductor_critical_zero_field_strain,
    reads={
        "b_tf_inboard_peak": V.tfcoil.b_tf_inboard_peak_with_ripple,
        "strain": V.tfcoil.str_wp,
        "temp_tf_coolant_peak_field": V.tfcoil.tftmp,
        "b_c20max": 32.97,
        "temp_c0max": 16.06,
    },
)


UserDefinedNb3snCiccSuperconductorProperties = tfcoil.function(
    cicc_superconductor_properties_itersc,
    "j_tf_wp_critical",
    "j_crit_str_tf",
    V.superconducting_tfcoil.f_c_tf_turn_operating_critical,
    V.superconducting_tfcoil.j_tf_coil_turn,
    V.superconducting_tfcoil.j_tf_superconductor,
    V.superconducting_tfcoil.c_tf_turn_cables_critical,
    V.superconducting_tfcoil.j_tf_superconductor_critical,
    V.superconducting_tfcoil.b_tf_superconductor_critical_zero_temp_strain,
    V.superconducting_tfcoil.temp_tf_superconductor_critical_zero_field_strain,
    reads={
        "b_tf_inboard_peak": V.tfcoil.b_tf_inboard_peak_with_ripple,
        "strain": V.tfcoil.str_wp,
        "temp_tf_coolant_peak_field": V.tfcoil.tftmp,
        "b_c20max": V.tfcoil.bcritsc,
        "temp_c0max": V.tfcoil.tcritsc,
    },
)


WstNb3snCiccSuperconductorProperties = tfcoil.function(
    cicc_superconductor_properties_wst_nb3sn,
    "j_tf_wp_critical",
    "j_crit_str_tf",
    V.superconducting_tfcoil.f_c_tf_turn_operating_critical,
    V.superconducting_tfcoil.j_tf_coil_turn,
    V.superconducting_tfcoil.j_tf_superconductor,
    V.superconducting_tfcoil.c_tf_turn_cables_critical,
    V.superconducting_tfcoil.j_tf_superconductor_critical,
    V.superconducting_tfcoil.b_tf_superconductor_critical_zero_temp_strain,
    V.superconducting_tfcoil.temp_tf_superconductor_critical_zero_field_strain,
    reads={
        "b_tf_inboard_peak": V.tfcoil.b_tf_inboard_peak_with_ripple,
        "strain": V.tfcoil.str_wp,
        "temp_tf_coolant_peak_field": V.tfcoil.tftmp,
    },
)


OldLubellNbtiCiccSuperconductorProperties = tfcoil.function(
    cicc_superconductor_properties_lubell_nbti,
    "j_tf_wp_critical",
    "j_crit_str_tf",
    V.superconducting_tfcoil.f_c_tf_turn_operating_critical,
    V.superconducting_tfcoil.j_tf_coil_turn,
    V.superconducting_tfcoil.j_tf_superconductor,
    V.superconducting_tfcoil.c_tf_turn_cables_critical,
    V.superconducting_tfcoil.j_tf_superconductor_critical,
    V.superconducting_tfcoil.b_tf_superconductor_critical_zero_temp_strain,
    V.superconducting_tfcoil.temp_tf_superconductor_critical_zero_field_strain,
    reads={
        "b_tf_inboard_peak": V.tfcoil.b_tf_inboard_peak_with_ripple,
        "temp_tf_coolant_peak_field": V.tfcoil.tftmp,
    },
)


DurhamNbtiCiccSuperconductorProperties = tfcoil.function(
    cicc_superconductor_properties_durham_nbti,
    "j_tf_wp_critical",
    "j_crit_str_tf",
    V.superconducting_tfcoil.f_c_tf_turn_operating_critical,
    V.superconducting_tfcoil.j_tf_coil_turn,
    V.superconducting_tfcoil.j_tf_superconductor,
    V.superconducting_tfcoil.c_tf_turn_cables_critical,
    V.superconducting_tfcoil.j_tf_superconductor_critical,
    V.superconducting_tfcoil.b_tf_superconductor_critical_zero_temp_strain,
    V.superconducting_tfcoil.temp_tf_superconductor_critical_zero_field_strain,
    reads={
        "b_tf_inboard_peak": V.tfcoil.b_tf_inboard_peak_with_ripple,
        "strain": V.tfcoil.str_wp,
        "temp_tf_coolant_peak_field": V.tfcoil.tftmp,
    },
)


# TF temperature margin, one variant per critical surface: the current-sharing temperature of each critical surface, and the margin from it.
TfTemperatureMarginFromCurrentSharing = tfcoil.function(tf_temperature_margin, "temp_tf_superconductor_margin", "temp_margin")


class TfTemperatureMargin(eqx.Module):
    """The temperature margin of one critical surface: where the root find starts, the current-sharing temperature it holds at the operating current, and the margin."""

    start:           Explicit
    current_sharing: Implicit
    margin:          Explicit = TfTemperatureMarginFromCurrentSharing


IterNb3snTfSuperconductorTemperatureMargin = TfTemperatureMargin(
    start=tfcoil.function(tf_current_sharing_start_iter_nb3sn, cx.start(V.tfcoil.temp_tf_current_sharing)),
    current_sharing=tfcoil.residual(tf_current_sharing_residual_iter_nb3sn, "temp_tf_current_sharing"),
)


UserDefinedNb3snTfSuperconductorTemperatureMargin = IterNb3snTfSuperconductorTemperatureMargin


WstNb3snTfSuperconductorTemperatureMargin = TfTemperatureMargin(
    start=tfcoil.function(tf_current_sharing_start_wst_nb3sn, cx.start(V.tfcoil.temp_tf_current_sharing)),
    current_sharing=tfcoil.residual(tf_current_sharing_residual_wst_nb3sn, "temp_tf_current_sharing"),
)


OldLubellNbtiTfSuperconductorTemperatureMargin = TfTemperatureMargin(
    start=tfcoil.function(tf_current_sharing_start_lubell_nbti, cx.start(V.tfcoil.temp_tf_current_sharing)),
    current_sharing=tfcoil.residual(tf_current_sharing_residual_lubell_nbti, "temp_tf_current_sharing"),
)
