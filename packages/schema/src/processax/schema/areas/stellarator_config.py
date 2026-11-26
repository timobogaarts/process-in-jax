from jax_sbgeom.coils import FiniteSizeCoilSet
from jax_sbgeom.flux_surfaces import FluxSurface

from processax.schema._declare import Scalar, area, assumed, built, count, limit, operated


@area
class StellaratorConfig:
    """Variables for the stellarator configuration."""

    symmetry:                       int               = count(                   doc="Number of field periods")
    coilspermodule:                 int               = count(                   doc="Coils per module")
    rmajor_ref:                     Scalar            = built(    unit="m",      doc="Reference Point for major radius where all the other variables are determined")
    rminor_ref:                     Scalar            = built(    unit="m",      doc="Reference Point for minor radius where all the other variables are determined")
    coil_rmajor:                    Scalar            = built(    unit="m",      doc="Reference Point for coil major radius")
    coil_rminor:                    Scalar            = built(    unit="m",      doc="Reference Point for coil minor radius")
    bt_ref:                         Scalar            = operated( unit="T",      doc="Reference Point for toroidal b where all the other variables are determined")
    wp_area:                        Scalar            = built(    unit="m^2",    doc="Winding pack area at the reference point")
    wp_bmax:                        Scalar            = built(    unit="T",      doc="The maximal magnetic field in the winding pack at the reference size of the winding pack")
    i0:                             Scalar            = operated( unit="MA",     doc="Coil current needed for b0 at the reference point")
    a1:                             Scalar            = assumed(  unit="1",      doc="Magnetic field fit parameter a1 (for the maximal field on the coils)")
    a2:                             Scalar            = assumed(  unit="1",      doc="Magnetic field fit parameter a2")
    dmin:                           Scalar            = built(    unit="m",      doc="Minimal intercoil distance at the reference point")
    inductance:                     Scalar            = built(    unit="H",      doc="Inductance at the reference point")
    coilsurface:                    Scalar            = built(    unit="m^2",    doc="Coil surface at the reference point")
    coillength:                     Scalar            = built(    unit="m",      doc="Total coil length at the reference point")
    max_portsize_width:             Scalar            = built(    unit="m",      doc="Port size in toroidal direction at the reference point")
    maximal_coil_height:            Scalar            = built(    unit="m",      doc="The maximal coil height at reference point.")
    min_plasma_coil_distance:       Scalar            = built(    unit="m",      doc="The minimal distance between coil and plasma at the reference point")
    derivative_min_lcfs_coils_dist: Scalar            = built(    unit="1",      doc="The derivative of min_plasma_coil_distance wrt to the minor plasma radius at the reference point")
    vol_plasma:                     Scalar            = built(    unit="m^3",    doc="The plasma volume at the reference point. Scales as a*R^2.")
    plasma_surface:                 Scalar            = built(    unit="m^2",    doc="The plasma surface a the reference point.")
    wp_ratio:                       Scalar            = built(    unit="1",      doc="Ratio radial to toroidal length of the winding pack. (a1 and a2 should be calculated using this value)")
    max_force_density:              Scalar            = built(    unit="MN/m^3", doc="Maximal toroidal and radially averaged force density at reference point in a WP cross section")
    max_force_density_mnm:          Scalar            = built(    unit="MN/m",   doc="Maximal integrated force density at reference point in a WP cross section")
    min_bend_radius:                Scalar            = built(    unit="m",      doc="Minimal bending radius at reference point")
    epseff:                         Scalar            = built(    unit="1",      doc="Maximal epsilon effective in the core region")
    max_lateral_force_density:      Scalar            = built(    unit="MN/m",   doc="Maximal lateral force density of the coil set")
    max_radial_force_density:       Scalar            = built(    unit="MN/m",   doc="Maximal radial force density of the coil set")
    centering_force_max_mn:         Scalar            = built(    unit="MN",     doc="Maximal centering force of a coil in the coil set")
    centering_force_min_mn:         Scalar            = built(    unit="MN",     doc="Minimal centering force of a coil in the coil set (negative means pointing outwards)")
    centering_force_avg_mn:         Scalar            = built(    unit="MN",     doc="Average centering force the coils in the coil set")
    neutron_peakfactor:             Scalar            = assumed(  unit="1",      doc="The neutron peaking factor determined through inhomogeneities on the stellarator wall (qmax/qavg)")
    coils:                          FiniteSizeCoilSet = built(    unit="m",      doc="The coil set: centrelines and the frame the winding-pack cross-section is oriented in (all nfp periods, ordered by toroidal angle)")
    plasma_boundary:                FluxSurface       = built(    unit="m",      doc="The plasma boundary and the flux surfaces inside it (VMEC Fourier representation)")
    wp_width_radial:                Scalar            = built(    unit="m",      doc="Radial width of the coil winding pack")
    bmax_target:                    Scalar            = limit(    unit="T",      doc="Maximum field allowed on the coil winding pack")
