"""TF coil namespaces: the superconducting coil and its CICC and CroCo turns."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit

from processax.process.graphs.tfcoil.superconducting import (
    TfTemperatureMargin,
)


class SuperconductingTfCoil(eqx.Module):
    """What every superconducting TF coil has, whichever turn it is wound with."""

    # ---- the geometry every TF coil model shares --------------------------

    tf_global_geometry:              Explicit        = dataclasses.field( kw_only=True)  # circular or straight front case
    dr_tf_plasma_case:               Explicit        = dataclasses.field( kw_only=True)  # plasma-case clamp
    dx_tf_side_case_min:             Explicit | None = dataclasses.field( kw_only=True)  # sidewall minimum; None when given as an input
    r_b_tf_inboard_peak:             Explicit        = dataclasses.field( kw_only=True)  # radius of the peak inboard field
    tf_current:                      Explicit        = dataclasses.field( kw_only=True)  # total current and peak symmetric field
    tf_coil_shape:                   Explicit        = dataclasses.field( kw_only=True)  # coil length, by TF shape and device
    tf_coil_self_inductance:         Explicit        = dataclasses.field( kw_only=True)  # self-inductance, D-shape or picture-frame
    tf_stored_magnetic_energy:       Explicit        = dataclasses.field( kw_only=True)  # stored magnetic energy
    generic_tf_coil_area_and_masses: Explicit        = dataclasses.field( kw_only=True)  # TF coil areas and masses

    # ---- the winding pack, the turns and the masses -------------

    superconducting_tf_wp_geometry:           Explicit = dataclasses.field( kw_only=True)  # winding-pack geometry
    tf_case_areas:                            Explicit = dataclasses.field( kw_only=True)  # TF case areas
    dx_tf_side_case:                          Explicit = dataclasses.field( kw_only=True)  # side case thickness
    tf_wp_currents:                           Explicit = dataclasses.field( kw_only=True)  # winding-pack current density
    peak_b_tf_inboard_with_ripple:            Explicit = dataclasses.field( kw_only=True)  # peak inboard field with ripple
    tf_turn_area:                             Explicit = dataclasses.field( kw_only=True)  # turn area
    superconducting_tf_coil_areas_and_masses: Explicit = dataclasses.field( kw_only=True)  # superconducting coil areas and masses

    # ---- the vertical tension and the peak stresses ----------------------

    tf_field_and_force: Explicit = dataclasses.field( kw_only=True)  # in-plane force and vertical tension
    tf_stress:          Explicit = dataclasses.field( kw_only=True)  # stress and strain

    # ---- the temperature margin and the two quench limits ---------------------------

    tf_superconductor_temperature_margin: TfTemperatureMargin = dataclasses.field( kw_only=True)  # superconductor temperature margin
    vv_stress_on_quench:                  Explicit            = dataclasses.field( kw_only=True)  # vacuum-vessel stress on quench

    # ---- quench ---

    tf_coil_dump_quench_voltage:         Explicit = dataclasses.field( kw_only=True)  # dump quench voltage
    tf_coil_quench_heat_current_density: Explicit = dataclasses.field( kw_only=True)  # quench heat current density


class CiccSuperconductingTfCoil(SuperconductingTfCoil):
    """A cable-in-conduit superconducting TF coil: the tokamak's magnet system."""

    cicc_turn_geometry:               Explicit = dataclasses.field( kw_only=True)  # CICC turn geometry
    cicc_inboard_areas_and_fractions: Explicit = dataclasses.field( kw_only=True)  # CICC inboard areas and fractions
    cicc_superconductor_properties:   Explicit = dataclasses.field( kw_only=True)  # CICC superconductor properties


class CrocoSuperconductingTfCoil(SuperconductingTfCoil):
    """A CroCo (cross-conductor) REBCO-tape superconducting TF coil."""

    croco_turn_geometry:               Explicit = dataclasses.field( kw_only=True)  # CroCo turn geometry
    croco_cable_space_properties:      Explicit = dataclasses.field( kw_only=True)  # CroCo cable space of one turn
    croco_cable_geometry:              Explicit = dataclasses.field( kw_only=True)  # CroCo strand
    croco_inboard_areas_and_fractions: Explicit = dataclasses.field( kw_only=True)  # CroCo inboard areas and fractions

    croco_turn_cable_space_cooling_fraction: Explicit = dataclasses.field(kw_only=True)  # cooling fraction

    croco_superconductor_properties: Explicit = dataclasses.field(kw_only=True)  # CroCo superconductor properties
