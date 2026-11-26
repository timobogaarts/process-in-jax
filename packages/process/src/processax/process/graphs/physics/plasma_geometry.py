"""Plasma geometry nodes."""

from processax.process.graphs.paths import physics
from processax.process.models.physics.plasma_geometry import (
    calculate_geometry_double_arc,
    calculate_minor_radius,
    calculate_shape_create_data_eu_demo_x_point,
    calculate_shape_ipdg89_x_point,
)


PlasmaMinorRadius = physics.function(calculate_minor_radius, "rminor", "eps")


# Elongation and triangularity, one variant per shape parameterisation.
Ipdg89XPointPlasmaShape = physics.function(
    calculate_shape_ipdg89_x_point, "kappa95", "triang95"
)


CreateDataEuDemoXPointPlasmaShape = physics.function(
    calculate_shape_create_data_eu_demo_x_point, "kappa95", "kappa", "triang95"
)


# Poloidal length, volume and areas, one variant per cross-section shape.
DoubleArcPlasmaGeometry = physics.function(
    calculate_geometry_double_arc,
    "len_plasma_poloidal",
    "vol_plasma",
    "a_plasma_poloidal",
    "a_plasma_surface",
)
