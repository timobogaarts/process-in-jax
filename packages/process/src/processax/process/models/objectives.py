"""The figures of merit: which one a study minimises, and in which direction, is the problem's."""


def objective_metric_1(rmajor):
    """Figure of merit: major radius (m)."""
    return 0.2 * rmajor


def objective_metric_3(pflux_fw_neutron_mw):
    """Figure of merit: neutron wall load (MW/m^2)."""
    return pflux_fw_neutron_mw


def objective_metric_4(tfcmw, srcktpm):
    """Figure of merit: TF plus PF power (MW)."""
    return (tfcmw + 1.0e-3 * srcktpm) / 10.0


def objective_metric_5(big_q_plasma):
    """Figure of merit: fusion gain Q."""
    return big_q_plasma


def objective_metric_6(coe):
    """Figure of merit: cost of electricity."""
    return coe / 100.0


def objective_metric_7_direct(cdirt):
    """Figure of merit: direct capital cost, when no reactor is costed."""
    return cdirt / 1.0e3


def objective_metric_7_reactor(concost):
    """Figure of merit: constructed capital cost, when a reactor is costed."""
    return concost / 1.0e4


def objective_metric_8(aspect):
    """Figure of merit: aspect ratio."""
    return aspect


def objective_metric_9(pflux_div_heat_load_mw):
    """Figure of merit: divertor heat load (MW/m^2)."""
    return pflux_div_heat_load_mw


def objective_metric_10(b_plasma_toroidal_on_axis):
    """Figure of merit: toroidal field on axis (T)."""
    return b_plasma_toroidal_on_axis


def objective_metric_11(p_hcd_injected_total_mw):
    """Figure of merit: total injected power (MW)."""
    return p_hcd_injected_total_mw


def objective_metric_14(t_plant_pulse_burn):
    """Figure of merit: pulse burn time (s)."""
    return t_plant_pulse_burn / 2.0e4


def objective_metric_15_modelled(f_t_plant_available):
    """Figure of merit: plant availability factor, as computed by the availability model."""
    return f_t_plant_available


def objective_metric_16(rmajor, t_plant_pulse_burn):
    """Figure of merit: major radius and pulse burn time combined."""
    return 0.95 * (rmajor / 9.0) - 0.05 * (t_plant_pulse_burn / 7200.0)


def objective_metric_17(p_plant_electric_net_mw):
    """Figure of merit: net electrical output (MW)."""
    return p_plant_electric_net_mw / 500.0


def objective_metric_18():
    """Null figure of merit."""
    return 1.0


def objective_metric_19(big_q_plasma, t_plant_pulse_burn):
    """Figure of merit: fusion gain and pulse burn time combined."""
    return -0.5 * (big_q_plasma / 20.0) - 0.5 * (t_plant_pulse_burn / 7200.0)
