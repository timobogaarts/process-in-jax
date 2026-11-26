"""Toroidal and total magnetic-field nodes."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit, V

from processax.process.graphs.stellarator.plasma_physics import (
    calculate_total_field,
)
from processax.process.graphs.paths import physics
from processax.process.models.physics.plasma_fields import (
    calculate_plasma_inboard_toroidal_field,
    calculate_plasma_outboard_toroidal_field,
)


TotalMagneticField = physics.function(calculate_total_field, "b_plasma_total")


PlasmaInboardToroidalField = physics.function(
    calculate_plasma_inboard_toroidal_field, "b_plasma_inboard_toroidal"
)


PlasmaOutboardToroidalField = physics.function(
    calculate_plasma_outboard_toroidal_field, "b_plasma_outboard_toroidal"
)


TotalMagneticFieldInboard = physics.function(
    calculate_total_field,
    "b_plasma_inboard_total",
    reads={
        "b_plasma_toroidal_on_axis": V.physics.b_plasma_inboard_toroidal,
    },
)


TotalMagneticFieldOutboard = physics.function(
    calculate_total_field,
    "b_plasma_outboard_total",
    reads={
        "b_plasma_toroidal_on_axis": V.physics.b_plasma_outboard_toroidal,
    },
)


class PlasmaFields(eqx.Module):
    """Tokamak magnetic-field slots."""

    surface_averaged_poloidal_field: Explicit = dataclasses.field( kw_only=True)  # the Peng variant is not implemented
    total_magnetic_field:            Explicit = dataclasses.field( kw_only=True)  # `.physics.b_plasma_total`
    plasma_inboard_toroidal_field:   Explicit = dataclasses.field( kw_only=True)  # `.physics.b_plasma_inboard_toroidal`
    plasma_outboard_toroidal_field:  Explicit = dataclasses.field( kw_only=True)  # `.physics.b_plasma_outboard_toroidal`
    total_magnetic_field_inboard:    Explicit = dataclasses.field( kw_only=True)  # `.physics.b_plasma_inboard_total`
    total_magnetic_field_outboard:   Explicit = dataclasses.field( kw_only=True)  # `.physics.b_plasma_outboard_total`
