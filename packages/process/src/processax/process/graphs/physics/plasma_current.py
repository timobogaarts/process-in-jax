"""Tokamak plasma-current nodes."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit

from processax.process.graphs.paths import physics
from processax.process.models.physics.plasma_current import (
    calculate_current_profile_index_wesson,
    calculate_cylindrical_safety_factor,
    calculate_internal_inductance_wesson,
    calculate_plasma_current_fiesta,
    calculate_plasma_current_ipdg89,
)


# Plasma current: the IPDG89 or FIESTA (spherical tokamak) scaling.
Ipdg89PlasmaCurrent = physics.function(calculate_plasma_current_ipdg89, "plasma_current")


FiestaStPlasmaCurrent = physics.function(
    calculate_plasma_current_fiesta, "plasma_current"
)


PlasmaCylindricalSafetyFactor = physics.function(
    calculate_cylindrical_safety_factor, "qstar"
)


# Current profile index: Wesson; a machine without the node states it.
WessonCurrentProfileIndex = physics.function(
    calculate_current_profile_index_wesson, "alphaj"
)


# Normalised internal inductance: Wesson.
WessonInternalInductance = physics.function(
    calculate_internal_inductance_wesson, "ind_plasma_internal_norm"
)


class TokamakPlasmaCurrent(eqx.Module):
    """Tokamak plasma-current slots."""

    plasma_current:            Explicit        = dataclasses.field( kw_only=True)  # the plasma-current scaling
    cylindrical_safety_factor: Explicit        = dataclasses.field( kw_only=True)
    current_profile_index:     Explicit | None = dataclasses.field( kw_only=True)  # `None` when the machine states `alphaj`
