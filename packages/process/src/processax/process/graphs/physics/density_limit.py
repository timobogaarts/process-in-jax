"""Tokamak density-limit nodes."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit, V

from processax.process.graphs.paths import physics
from processax.process.models.physics.density_limit import (
    calculate_greenwald_density_limit,
    calculate_greenwald_fraction,
    select_enforced_density_limit_greenwald,
)


# Greenwald limit, written to `.physics.nd_plasma_electron_max_array[6]`.
GreenwaldDensityLimit = physics.function(
    calculate_greenwald_density_limit,
    V.physics.nd_plasma_electron_max_array[6],
    reads={
        "c_plasma": V.physics.plasma_current,
    },
)


# Enforced limit: the Greenwald element of the density-limit array.
EnforcedDensityLimitGreenwald = physics.function(
    select_enforced_density_limit_greenwald,
    "nd_plasma_electrons_max",
    reads={
        "nd_plasma_electron_max_array_7": V.physics.nd_plasma_electron_max_array[6],
    },
)


GreenwaldFraction = physics.function(
    calculate_greenwald_fraction,
    "f_nd_plasma_greenwald",
    reads={
        "nd_plasma_electron_max_array_7": V.physics.nd_plasma_electron_max_array[6],
    },
)


class TokamakDensityLimit(eqx.Module):
    """Tokamak density-limit slots."""

    greenwald_density_limit: Explicit = dataclasses.field( kw_only=True)  # `.physics.nd_plasma_electron_max_array[6]`
    enforced_density_limit:  Explicit = dataclasses.field( kw_only=True)  # the enforced density limit
    greenwald_fraction:      Explicit = dataclasses.field( kw_only=True)  # `.physics.f_nd_plasma_greenwald`
