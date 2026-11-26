"""Shield half-height and volume nodes."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit, V

from processax.process.graphs.paths import blanket
from processax.process.models.shield import (
    calculate_shield_half_height_double_null,
    calculate_shield_half_height_single_null,
    calculate_shield_volumes_dshaped,
    calculate_shield_volumes_elliptical,
)


# Shield half-height: double or single null.


DoubleNullShieldHalfHeight = blanket.function(
    calculate_shield_half_height_double_null,
    "dz_shld_half",
)


SingleNullShieldHalfHeight = blanket.function(
    calculate_shield_half_height_single_null,
    "dz_shld_half",
)


# Shield volumes: elliptical or D-shaped shape arm.


EllipticalShieldVolumes = blanket.function(
    calculate_shield_volumes_elliptical,
    "vol_shld_inboard",
    "vol_shld_outboard",
    V.fwbs.vol_shld_total,
)


DShapedShieldVolumes = blanket.function(
    calculate_shield_volumes_dshaped,
    "vol_shld_inboard",
    "vol_shld_outboard",
    V.fwbs.vol_shld_total,
)


class TokamakShield(eqx.Module):
    """Shield half-height and volume slots."""

    half_height: Explicit = dataclasses.field( kw_only=True)  # Divertor count: single or double null
    volumes:     Explicit = dataclasses.field( kw_only=True)  # Shape arm: elliptical or D-shaped
