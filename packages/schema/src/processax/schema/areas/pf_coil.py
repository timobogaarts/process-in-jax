import dataclasses

from jaxtyping import Array, Float

from processax.schema._declare import Scalar, area, assumed, built, limit, operated
from processax.schema.areas.superconductor import Superconductor


@area
class CoilField:
    """A field per coil, held at the granularity its nodes write: the PF coils together, the central solenoid apart."""

    pf: Float[Array, "*batch n_pf_coils"] = operated( unit="T", doc="One entry per PF coil.")
    cs: Scalar                            = operated( unit="T", doc="The central solenoid, if there is one.")


@area
class PfCoil:
    """Variables for the PF coil models."""

    ricpf:                                Scalar                                                = operated( unit="MA",         doc="Sum of absolute peak PF/CS coil currents (sum of abs of c_pf_cs_coils_peak_ma)")
    stress_z_cs_self_peak_midplane:       Scalar                                                = operated( unit="Pa",         doc="Peak axial stress (z) in central solenoid at midplane due to its own field (when at peak current)")
    stress_hoop_cs_inner:                 Scalar                                                = operated( unit="Pa",         doc="Hoop stress in central solenoid at inboard edge due to its own field (when at peak current)")
    stress_radial_cs_peak:                Scalar                                                = operated( unit="Pa",         doc="Radial stress in central solenoid at midplane due to its own field (when at peak current)")
    stress_radial_cs_inner:               Scalar                                                = operated( unit="Pa",         doc="Radial stress in central solenoid at inboard edge due to its own field (when at peak current)")
    stress_mises_cs_peak:                 Scalar                                                = operated( unit="Pa",         doc="Von Mises stress in central solenoid at midplane due to its own field (when at peak current)")
    forc_z_cs_self_peak_midplane:         Scalar                                                = operated( unit="N",          doc="Axial force (z) on central solenoid at midplane due to its own field (when at peak current)")
    ccls:                                 Float[Array, "*batch n_pf_groups"]                    = operated( unit="A",          doc="Current in each PF coil group at flat-top (A). One entry per PF coil group (`n_pf_coil_groups` entries).")
    ccl0:                                 Float[Array, "*batch n_pf_groups"]                    = operated( unit="A",          doc="Current in each PF coil group when the plasma is initiated (A). One entry per PF coil group (`n_pf_coil_groups` entries).")
    alfapf:                               Scalar                                                = assumed(  unit="1",          doc="Smoothing parameter used in PF coil current calculation at the beginning of pulse (BoP)")
    stress_cs_steel_max:                  Scalar                                                = limit(    unit="Pa",         doc="Max allowable stress in Central Solenoid structural material")
    a_cs_toroidal:                        Scalar                                                = built(    unit="m^2",        doc="Central solenoid top-down toroidal cross-sectional area")
    a_cs_poloidal:                        Scalar                                                = built(    unit="m^2",        doc="Central solenoid vertical cross-sectional area")
    a_cs_steel_poloidal:                  Scalar                                                = built(    unit="m^2",        doc="Central solenoid vertical cross-sectional area of steel")
    a_cs_turn:                            Scalar                                                = built(    unit="m^2",        doc="Central solenoid (OH) turn cross-sectional area")
    a_cs_cable_space:                     Scalar                                                = built(    unit="m^2",        doc="Central solenoid conductor+void area with area of steel subtracted")
    b_cs_self_outer_midplane:             Scalar                                                = operated( unit="T",          doc="Magnetic field at outer edge of central solenoid at midplane due to its own current")
    b_cs_peak_flat_top_end:               Scalar                                                = operated( unit="T",          doc="Maximum field in central solenoid at end of flat-top (EoF)")
    b_cs_peak_pulse_start:                Scalar                                                = operated( unit="T",          doc="Maximum field in central solenoid at beginning of pulse")
    j_cs_pulse_start:                     Scalar                                                = operated( unit="A/m^2",      doc="Central solenoid overall current density at beginning of pulse")
    j_cs_flat_top_end:                    Scalar                                                = operated( unit="A/m^2",      doc="Central solenoid overall current density at end of flat-top (`sweep variable 62`)")
    c_pf_coil_turn:                       Float[Array, "*batch n_pf_circuits n_pf_time_points"] = operated( unit="A",          doc="Current per turn in coil i at time j. One entry per PF coil, then the central solenoid if there is one, then the plasma (`n_cs_pf_coils` + 1 entries).")
    c_pf_coil_turn_peak_input:            Float[Array, "*batch n_pf_slots"]                     = operated( unit="A",          doc="Peak current per turn input for PF coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    c_pf_cs_coil_pulse_start_ma:          Float[Array, "*batch n_pf_slots"]                     = operated( unit="MA",         doc="PF coil current array, at beginning of pulse Indexed by coil number, not group number. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    c_pf_cs_coil_flat_top_ma:             Float[Array, "*batch n_pf_slots"]                     = operated( unit="MA",         doc="PF coil current array, at flat top Indexed by coil number, not group number. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    c_pf_cs_coil_pulse_end_ma:            Float[Array, "*batch n_pf_slots"]                     = operated( unit="MA",         doc="PF coil current array, at end of pulse Indexed by coil number, not group number. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    etapsu:                               Scalar                                                = assumed(  unit="1",          doc="Efficiency of transfer of PF stored energy into or out of storage.")
    f_j_cs_start_end_flat_top:            Scalar                                                = operated( unit="1",          doc="Ratio of central solenoid overall current density at beginning of flat-top / end of flat-top")
    f_j_cs_start_pulse_end_flat_top:      Scalar                                                = operated( unit="1",          doc="Ratio of central solenoid overall current density at beginning of pulse / end of flat-top")
    fcuohsu:                              Scalar                                                = built(    unit="1",          doc="Copper fraction of strand in central solenoid")
    fcupfsu:                              Scalar                                                = built(    unit="1",          doc="Copper fraction of cable conductor (PF coils)")
    j_crit_str_cs:                        Scalar                                                = operated( unit="A/m^2",      doc="Superconductor strand critical current density under operating conditions in central solenoid. Necessary for the cost calculation in $/kA m")
    j_crit_str_pf:                        Scalar                                                = operated( unit="A/m^2",      doc="Superconductor strand critical current density under operating conditions in PF coils. Necessary for the cost calculation in $/kA m")
    j_cs_conductor_critical_pulse_start:  Scalar                                                = operated( unit="A/m^2",      doc="Central solenoid superconductor critical current density at beginning-of-pulse")
    j_cs_conductor_critical_flat_top_end: Scalar                                                = operated( unit="A/m^2",      doc="Central solenoid superconductor critical current density at end-of-flattop")
    f_z_cs_tf_internal:                   Scalar                                                = built(    unit="1",          doc="Central solenoid height / TF coil internal height")
    f_a_cs_turn_steel:                    Scalar                                                = built(    unit="1",          doc="Fraction of CS turn poloidal area that is steel")
    pf_current_safety_factor:             Scalar                                                = limit(    unit="1",          doc="Ratio of permissible PF coil conductor current density to critical conductor current density based on short-sample DC measurements")
    pfcaseth:                             Float[Array, "*batch n_pf_slots"]                     = built(    unit="m",          doc="Steel case thickness for PF coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    rho_pf_coil:                          Scalar                                                = built(    unit="(ohm*m)",    doc="PF coil resistivity (if i_pf_conductor=1/RESISTIVE)")
    rho_pf_coil_requested:                Scalar                                                = built(    unit="(ohm*m)",    doc="Requested PF coil resistivity, which `rho_pf_coil` is settled from")
    rhopfbus:                             Scalar                                                = built(    unit="(ohm*m)",    doc="Resistivity of CS and PF coil bus bars (irrespective of whether the coils themselves are superconducting or resistive)")
    m_pf_coil_max:                        Scalar                                                = built(    unit="tonnes",     doc="Mass of heaviest PF coil")
    r_pf_coil_outer_max:                  Scalar                                                = built(    unit="m",          doc="Radius of largest PF coil")
    p_pf_electric_supplies_mw:            Scalar                                                = operated( unit="MW",         doc="Total mean wall plug power dissipated in PFC and CS power supplies (issue #713)")
    r_pf_coil_inner:                      Float[Array, "*batch n_pf_slots"]                     = built(    unit="m",          doc="Inner radius of coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    r_pf_coil_outer:                      Float[Array, "*batch n_pf_slots"]                     = built(    unit="m",          doc="Outer radius of coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    c_pf_cs_coils_peak_ma:                Float[Array, "*batch n_pf_slots"]                     = operated( unit="(MA*turns)", doc="Peak current in coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    j_pf_coil_wp_peak:                    Float[Array, "*batch n_pf_slots"]                     = operated( unit="A/m^2",      doc="Average winding pack current density of PF coil i at time of peak current in that coil (calculated for `i_pf_location=1` coils). One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    j_cs_critical_flat_top_end:           Scalar                                                = limit(    unit="A/m^2",      doc="Allowable central solenoid current density at end of flat-top")
    j_cs_critical_pulse_start:            Scalar                                                = limit(    unit="A/m^2",      doc="Allowable central solenoid current density at beginning of pulse")
    r_cs_middle:                          Scalar                                                = built(    unit="m",          doc="Radius to the centre of the central solenoid")
    r_cs_inner:                           Scalar                                                = built(    unit="m",          doc="Inner radius of the central solenoid")
    r_cs_outer:                           Scalar                                                = built(    unit="m",          doc="Outer radius of the central solenoid")
    z_cs_upper:                           Scalar                                                = built(    unit="m",          doc="Z location of upper end of central solenoid")
    z_cs_lower:                           Scalar                                                = built(    unit="m",          doc="Z location of lower end of central solenoid")
    z_cs_middle:                          Scalar                                                = built(    unit="m",          doc="Z location of middle of central solenoid")
    dz_cs_full:                           Scalar                                                = built(    unit="m",          doc="Full height of the central solenoid")
    dr_pf_tf_outboard_out_offset:         Scalar                                                = built(    unit="m",          doc="Radial distance from outboard TF coil leg to centre of `i_pf_location=3` PF coils")
    r_pf_coil_middle:                     Float[Array, "*batch n_pf_slots"]                     = built(    unit="m",          doc="Radius of PF coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    rpf2:                                 Scalar                                                = built(    unit="m",          doc="Offset of radial position of `i_pf_location=2` PF coils from being at rmajor (offset = rpf2*triang*rminor)")
    rref:                                 Float[Array, "*batch n_pf_groups"]                    = built(    unit="1",          doc="PF coil radial positioning adjuster: - for groups j with i_pf_location(j) = 1; rref(j) is ignored - for groups j with i_pf_location(j) = 2; rref(j) is ignored - for groups j with i_pf_location(j) = 3; rref(j) is ignored - for groups j with i_pf_location(j) = 4; rref(j) is radius of the coil in units of minor radii from the major radius (r = rmajor + rref*rminor). One entry per PF coil group (`n_pf_coil_groups` entries).")
    stress_shear_cs_peak:                 Scalar                                                = operated( unit="MPa",        doc="Peak achieved shear stress (Tresca criterion) in central solenoid")
    sigpfcalw:                            Scalar                                                = limit(    unit="MPa",        doc="Maximum permissible tensile stress in steel coil cases for superconducting PF coils (`i_pf_conductor=0`)")
    sigpfcf:                              Scalar                                                = built(    unit="1",          doc="Fraction of JxB hoop force supported by steel case for superconducting PF coils (`i_pf_conductor=0`)")
    ind_pf_cs_plasma_mutual:              Float[Array, "*batch n_pf_circuits n_pf_circuits"]    = operated( unit="H",          doc="Mutual inductance matrix. One entry per PF coil, then the central solenoid if there is one, then the plasma (`n_cs_pf_coils` + 1 entries).")
    temp_cs_superconductor_margin:        Scalar                                                = operated( unit="K",          doc="Central solenoid temperature margin")
    temp_cs_superconductor_operating:     Scalar                                                = operated( unit="K",          doc="Central solenoid operating temperature")
    temp_cs_current_sharing_flat_top_end: Scalar                                                = operated( unit="K",          doc="Central solenoid current-sharing temperature at the end of flat-top: where the superconductor's critical current density equals its operating current density")
    temp_cs_current_sharing_pulse_start:  Scalar                                                = operated( unit="K",          doc="Central solenoid current-sharing temperature at the pulse start")
    j_cs_superconductor:                  Scalar                                                = operated( unit="A/m^2",      doc="Central solenoid operating current density in the superconductor filaments alone")
    n_pf_coil_turns:                      Float[Array, "*batch n_pf_slots"]                     = built(    unit="1",          doc="Number of turns in PF coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    f_a_pf_coil_void:                     Float[Array, "*batch n_pf_slots"]                     = built(    unit="1",          doc="Winding pack void fraction of PF coil i for coolant. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    f_a_cs_void:                          Scalar                                                = built(    unit="1",          doc="Void fraction of central solenoid conductor for coolant")
    vs_cs_pf_total_burn:                  Scalar                                                = operated( unit="Wb",         doc="Total flux swing available for burn")
    vs_cs_pf_total_pulse:                 Scalar                                                = operated( unit="Wb",         doc="Total flux swing for pulse")
    f_c_pf_cs_peak_time_array:            Float[Array, "*batch n_pf_slots n_pf_time_points"]    = operated( unit="1",          doc="PF, CS coil current relative to peak current at time points 1 to 6. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    m_pf_coil_conductor_total:            Scalar                                                = built(    unit="kg",         doc="Total mass of the PF coil conductor")
    m_pf_coil_structure_total:            Scalar                                                = built(    unit="kg",         doc="Total mass of the PF coil structure")
    m_pf_coil_conductor:                  Float[Array, "*batch n_pf_slots"]                     = built(    unit="kg",         doc="Conductor mass for PF coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    m_pf_coil_structure:                  Float[Array, "*batch n_pf_slots"]                     = built(    unit="kg",         doc="Structure mass for PF coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    z_pf_coil_upper:                      Float[Array, "*batch n_pf_slots"]                     = built(    unit="m",          doc="Upper point of PF coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    z_pf_coil_lower:                      Float[Array, "*batch n_pf_slots"]                     = built(    unit="m",          doc="Lower point of PF coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    z_pf_coil_middle:                     Float[Array, "*batch n_pf_slots"]                     = built(    unit="m",          doc="Z (height) location of PF coil i. One entry per PF coil, then the central solenoid if there is one (`n_cs_pf_coils` entries).")
    zref:                                 Float[Array, "*batch n_pf_groups"]                    = built(    unit="1",          doc="PF coil vertical positioning adjuster: - for groups j with i_pf_location(j) = 1; zref(j) is ignored - for groups j with i_pf_location(j) = 2 AND itart=1 (only); zref(j) is distance of centre of PF coil from inside edge of TF coil (remember that PF coils for STs lie within the TF coil) - for groups j with i_pf_location(j) = 3; zref(j) = ratio of height of coil group j to plasma minor radius</UL> - for groups j with i_pf_location(j) = 4; zref(j) = ratio of height of coil group j to plasma minor radius</UL>. One entry per PF coil group (`n_pf_coil_groups` entries).")
    f_dr_dz_cs_turn:                      Scalar                                                = built(    unit="1",          doc="Ratio of CS coil turn conduit length to depth")
    dr_cs_turn:                           Scalar                                                = built(    unit="m",          doc="Length of CS coil turn conduit")
    dr_cs_full:                           Scalar                                                = built(    unit="m",          doc="Full radial thickness of the central solenoid")
    dz_cs_turn:                           Scalar                                                = built(    unit="m",          doc="Depth/width of CS coil turn conduit")
    radius_cs_turn_corners:               Scalar                                                = built(    unit="m",          doc="Radius of curvature of CS coil turn corners")
    radius_cs_turn_cable_space:           Scalar                                                = built(    unit="m",          doc="Length of CS coil turn conduit length")
    r_pf_outside_tf_midplane:             Scalar                                                = built(    unit="m",          doc="Radial position of PF coil at the midplane.")

    # sub-areas: each a group of quantities a machine states as one value
    superconductor:    Superconductor = dataclasses.field( default_factory=Superconductor)  # the PF coils'
    cs_superconductor: Superconductor = dataclasses.field( default_factory=Superconductor)  # the central solenoid's
    b_pf_coil_peak:    CoilField      = dataclasses.field( default_factory=CoilField)       # peak field at each coil's inner edge
    bpf2:              CoilField      = dataclasses.field( default_factory=CoilField)       # peak field at each coil's outer edge
