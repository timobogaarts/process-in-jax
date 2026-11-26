from processax.schema._declare import Scalar, area, limit


@area
class Constraints:
    """Variables for the constraints."""

    b_tf_inboard_max:                  Scalar = limit( unit="T",      doc="Maximum peak toroidal field (`constraint equation 25`)")
    p_hcd_injected_min_mw:             Scalar = limit( unit="MW",     doc="Minimum auxiliary power (`constraint equation 40`)")
    f_nd_plasma_electron_limit_max:    Scalar = limit( unit="1",      doc="Max allowed fraction of electron density limit (`constraint equation 5`)")
    f_p_plasma_separatrix_rad_max:     Scalar = limit( unit="1",      doc="Maximum allowed plasma radiation fraction at the separatrix (`constraint equation 17`)")
    f_j_tf_wp_critical_max:            Scalar = limit( unit="1",      doc="Max allowed ratio of TF winding pack current density to critical current density (`constraint equation 33`)")
    q95_fixed:                         Scalar = limit( unit="1",      doc="Fixed safety factor q at 95% flux surface (`constraint equation 68`)")
    fjohc:                             Scalar = limit( unit="1",      doc="Constraint margin for central solenoid current at end-of-flattop (`constraint equation 26`)")
    fjohc0:                            Scalar = limit( unit="1",      doc="Constraint margin for central solenoid current at beginning of pulse (`constraint equation 27`)")
    pflux_fw_rad_max:                  Scalar = limit( unit="MW/m^2", doc="Maximum permitted radiation wall load (`constraint equation 67`)")
    flu_tf_neutron_fast_max:           Scalar = limit( unit="1/m^2",  doc="Max allowed fast neutron fluence on TF coil (`blktmodel>0`) (`constraint equation 53`) Also used for demountable magnets (itart = 1) and superconducting coils (i_tf_sup = 1) and quench protection To set the CP lifetime (`constraint equation 85`)")
    f_fw_rad_max:                      Scalar = limit( unit="1",      doc="Peaking factor for radiation wall load (`constraint equation 67`)")
    pflux_fw_rad_max_mw:               Scalar = limit( unit="MW/m^2", doc="Peak radiation wall load (`constraint equation 67`)")
    p_plant_electric_net_required_mw:  Scalar = limit( unit="MW",     doc="Required net electric power (`constraint equation 16`)")
    p_fusion_total_max_mw:             Scalar = limit( unit="MW",     doc="Maximum fusion power (`constraint equation 9`)")
    p_div_bt_q_aspect_rmajor_max_mw:   Scalar = limit( unit="MW/m",   doc="Max allowed value of PₛₑₚBₜ / q₉₅AR₀ (`constraint equation 68`)")
    p_plasma_separatrix_rmajor_max_mw: Scalar = limit( unit="MW/m",   doc="Maximum allowed ratio of power crossing the separatrix to plasma major radius (Pₛₑₚ / R₀) (`constraint equation 56`)")
    t_burn_min:                        Scalar = limit( unit="s",      doc="Minimum burn time (KE - no longer itv., see issue #706)")
    pflux_fw_neutron_max_mw:           Scalar = limit( unit="MW/m^2", doc="Allowable neutron wall-load (`constraint equation 8`)")
    f_t_alpha_energy_confinement_min:  Scalar = limit( unit="1",      doc="Minimum allowed value for f_t_alpha_energy_confinement, the ratio of alpha particle to energy confinement times (`constraint equation 62`)")
    f_h_mode_margin:                   Scalar = limit( unit="1",      doc="Sets the constraint bound of the L-H power threshold limit for H-mode I.e. p_plasma_separatrix_mw / p_l_h_threshold_mw >= f_h_mode_margin")
