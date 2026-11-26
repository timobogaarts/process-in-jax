"""Tokamak blanket component-volume nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import blanket, build, fwbs
from processax.process.models.blankets.blanket_library import (
    apply_coverage_factors_double_null,
    apply_coverage_factors_single_null,
    calculate_blkt_half_height_double_null,
    calculate_blkt_half_height_single_null,
    calculate_blkt_inboard_poloidal_plasma_angle,
    calculate_dshaped_blkt_areas,
    calculate_dshaped_blkt_volumes,
    calculate_elliptical_blkt_areas,
    calculate_elliptical_blkt_volumes,
)


# Blanket half-height: single or double null, by `n_divertors`.


BlanketHalfHeightSingleNull = blanket.function(
    calculate_blkt_half_height_single_null,
    "dz_blkt_half",
)


BlanketHalfHeightDoubleNull = blanket.function(
    calculate_blkt_half_height_double_null,
    "dz_blkt_half",
)


# Blanket areas: elliptical or D-shaped shape arm.


# Blanket volumes: elliptical or D-shaped shape arm.


EllipticalBlanketAreas = build.function(
    calculate_elliptical_blkt_areas,
    "a_blkt_inboard_surface_full_coverage",
    "a_blkt_outboard_surface_full_coverage",
    "a_blkt_total_surface_full_coverage",
)


DShapedBlanketAreas = build.function(
    calculate_dshaped_blkt_areas,
    "a_blkt_inboard_surface_full_coverage",
    "a_blkt_outboard_surface_full_coverage",
    "a_blkt_total_surface_full_coverage",
)


EllipticalBlanketVolumes = fwbs.function(
    calculate_elliptical_blkt_volumes,
    "vol_blkt_inboard_full_coverage",
    "vol_blkt_outboard_full_coverage",
    "vol_blkt_total_full_coverage",
)


DShapedBlanketVolumes = fwbs.function(
    calculate_dshaped_blkt_volumes,
    "vol_blkt_inboard_full_coverage",
    "vol_blkt_outboard_full_coverage",
    "vol_blkt_total_full_coverage",
)


# Blanket coverage factors, by `n_divertors`.


BlanketCoverageFactorsSingleNull = build.function(
    apply_coverage_factors_single_null,
    "a_blkt_outboard_surface",
    "a_blkt_total_surface",
    V.fwbs.vol_blkt_outboard,
    V.fwbs.vol_blkt_inboard,
    "a_blkt_inboard_surface",
    V.fwbs.vol_blkt_total,
)


BlanketCoverageFactorsDoubleNull = build.function(
    apply_coverage_factors_double_null,
    "a_blkt_outboard_surface",
    "a_blkt_total_surface",
    V.fwbs.vol_blkt_outboard,
    V.fwbs.vol_blkt_inboard,
    "a_blkt_inboard_surface",
    V.fwbs.vol_blkt_total,
)


BlanketInboardPoloidalAngle = blanket.function(
    calculate_blkt_inboard_poloidal_plasma_angle,
    "deg_blkt_inboard_poloidal_plasma",
)
