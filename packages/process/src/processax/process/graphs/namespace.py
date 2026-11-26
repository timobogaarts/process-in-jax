"""The namespaces of the model modules that are files rather than packages."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit


class Build(eqx.Module):
    """The tokamak's radial and vertical build."""

    plasma_xpoint_heights:          Explicit        = dataclasses.field( kw_only=True)  # X-point heights, upper and lower
    divertor_geometry:              Explicit | None = dataclasses.field( kw_only=True)  # conventional or spherical-tokamak geometry; `None` when the machine states `dz_xpoint_divertor`
    z_tf_inside_half:               Explicit        = dataclasses.field( kw_only=True)  # Inboard TF half-height
    tf_top_height:                  Explicit        = dataclasses.field( kw_only=True)  # TF top height and midplane offset; single or double null
    blkt_upper_thickness:           Explicit        = dataclasses.field( kw_only=True)  # Upper blanket thickness, mean of the two radial thicknesses
    dr_tf_inboard_winding_pack:     Explicit        = dataclasses.field( kw_only=True)  # Inboard TF winding-pack thickness
    tf_inboard_radii:               Explicit        = dataclasses.field( kw_only=True)  # Inboard TF radii; one arm implemented
    vacuum_vessel_and_shield_radii: Explicit        = dataclasses.field( kw_only=True)  # Vacuum vessel and shield radii; one arm implemented
    radial_build_to_plasma_centre:  Explicit        = dataclasses.field( kw_only=True)  # Radial build to plasma centre; should equal rmajor (constraint 11)
    shld_inboard_inner_radius:      Explicit        = dataclasses.field( kw_only=True)  # built inwards from the plasma
    shld_outboard_outer_radius:     Explicit        = dataclasses.field( kw_only=True)  # built outwards from the plasma
    r_cp_top:                       Explicit        = dataclasses.field( kw_only=True)  # Centrepost top radius; resistive spherical-tokamak arm not implemented
    dr_tf_outboard:                 Explicit        = dataclasses.field( kw_only=True)  # Outboard TF leg thickness
    wp_conductor_max_width:         Explicit        = dataclasses.field( kw_only=True)  # Maximum winding-pack conductor width
    tf_outboard_mid_unrippled:      Explicit        = dataclasses.field( kw_only=True)  # Unrippled outboard TF midplane radius
    tf_outboard_mid:                Explicit        = dataclasses.field( kw_only=True)  # Outboard TF midplane radius, by TF shape
    tf_outboard_edge_ripple:        Explicit        = dataclasses.field( kw_only=True)  # Plasma-edge TF ripple, from the second ripple fit
    shld_vv_gap_outboard:           Explicit        = dataclasses.field( kw_only=True)  # Outboard shield to vacuum-vessel gap
    tf_inner_bore:                  Explicit        = dataclasses.field( kw_only=True)  # Midplane TF bore between the two legs


class Divertor(eqx.Module):
    """The tokamak divertor: the heat-flux split and a heat-load variant."""

    heat_flux_split: Explicit = dataclasses.field( kw_only=True)  # Heat-flux split between the divertors
    heat_load:       Explicit = dataclasses.field( kw_only=True)  # Heat-load model: Wade, single or double null
