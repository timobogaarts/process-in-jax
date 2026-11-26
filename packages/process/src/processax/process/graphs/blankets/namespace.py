"""CCFE HCPB blanket namespace."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit


class CcfeHcpb(eqx.Module):
    """The CCFE helium-cooled pebble-bed blanket: geometry, masses, neutronics, pumping."""

    # ---- the geometry `component_masses` runs on ----------------

    blanket_half_height:      Explicit = dataclasses.field( kw_only=True)  # blanket half-height
    blanket_areas:            Explicit = dataclasses.field( kw_only=True)  # blanket areas
    blanket_volumes:          Explicit = dataclasses.field( kw_only=True)  # blanket volumes
    blanket_coverage_factors: Explicit = dataclasses.field( kw_only=True)  # blanket coverage factors

    # ---- the poloidal angles run() computes next ---------------------------

    inboard_poloidal_angle: Explicit = dataclasses.field(kw_only=True)  # inboard poloidal angle

    # ---- masses ------------------------------------------------------------

    first_wall_coolant_void_fractions: Explicit = dataclasses.field( kw_only=True)  # first-wall coolant void fractions (breaks a read cycle)
    divertor_surface_and_plate_mass:   Explicit = dataclasses.field( kw_only=True)  # divertor surface and plate mass
    component_masses:                  Explicit = dataclasses.field( kw_only=True)  # component masses

    # ---- the four nuclear-heating routines, in `run()`'s order -------------

    nuclear_heating_magnets:         Explicit        = dataclasses.field( kw_only=True)  # nuclear heating, magnets
    nuclear_heating_fw:              Explicit        = dataclasses.field( kw_only=True)
    nuclear_heating_blanket:         Explicit        = dataclasses.field( kw_only=True)  # nuclear heating, blanket
    nuclear_heating_shield:          Explicit        = dataclasses.field( kw_only=True)  # nuclear heating, shield
    centrepost_neutronics:           Explicit | None = dataclasses.field( kw_only=True)  # centrepost neutronics
    nuclear_heating_renormalisation: Explicit        = dataclasses.field( kw_only=True)  # nuclear heating renormalisation

    # ---- powerflow_calc ----------------------------------------------------

    first_wall_radiation_powers: Explicit = dataclasses.field( kw_only=True)  # first-wall radiation powers
    pumping_power:               Explicit = dataclasses.field( kw_only=True)  # pumping power
