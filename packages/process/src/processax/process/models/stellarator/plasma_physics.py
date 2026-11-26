"""Stellarator plasma physics: field, beta, fusion power, radiation, wall loads, heating and stored energy."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_sqrt
from processax.process.models import constants


def calculate_total_field(b_plasma_toroidal_on_axis, b_plasma_surface_poloidal_average):
    """Total field (T) from the toroidal and poloidal components."""
    return safe_sqrt(b_plasma_toroidal_on_axis**2 + b_plasma_surface_poloidal_average**2)


def calculate_poloidal_field_from_rotational_transform(
    rminor, b_plasma_toroidal_on_axis, rmajor, iotabar
):
    """Poloidal field (T) from the rotational transform. It depends on no field quantity, so it introduces no cycle."""
    return rminor * b_plasma_toroidal_on_axis / rmajor * iotabar


def calculate_stellarator_beta_and_rho_star(
    beta_fast_alpha,
    beta_beam,
    nd_plasma_electrons_vol_avg,
    temp_plasma_electron_density_weighted_kev,
    nd_plasma_ions_total_vol_avg,
    temp_plasma_ion_density_weighted_kev,
    b_plasma_total,
    vol_plasma,
    m_ions_total_amu,
    nd_plasma_electron_line,
    b_plasma_toroidal_on_axis,
    eps,
    rmajor,
):
    """Total beta, stored thermal energy and normalised gyroradius, from the field and the density and temperature profiles."""
    beta_total_vol_avg = (
        beta_fast_alpha
        + beta_beam
        + 2.0e3
        * constants.RMU0
        * constants.ELECTRON_CHARGE
        * (
            nd_plasma_electrons_vol_avg * temp_plasma_electron_density_weighted_kev
            + nd_plasma_ions_total_vol_avg * temp_plasma_ion_density_weighted_kev
        )
        / b_plasma_total**2
    )
    e_plasma_beta = (
        1.5e0
        * beta_total_vol_avg
        * b_plasma_total
        * b_plasma_total
        / (2.0e0 * constants.RMU0)
        * vol_plasma
    )
    rho_star = safe_sqrt(
        2.0e0
        * constants.PROTON_MASS
        * m_ions_total_amu
        * e_plasma_beta
        / (3.0e0 * vol_plasma * nd_plasma_electron_line)
    ) / (constants.ELECTRON_CHARGE * b_plasma_toroidal_on_axis * eps * rmajor)

    return beta_total_vol_avg, e_plasma_beta, rho_star


def calculate_fusion_power_totals_mw(
    dt_power_density_plasma, dhe3_power_density, dd_power_density, vol_plasma
):
    """Total D-T, D-He3 and D-D fusion power (MW), from the fusion power densities."""
    p_plasma_dt_mw = dt_power_density_plasma * vol_plasma
    p_dhe3_total_mw = dhe3_power_density * vol_plasma
    p_dd_total_mw = dd_power_density * vol_plasma
    return p_plasma_dt_mw, p_dhe3_total_mw, p_dd_total_mw


def calculate_fusion_totals_no_beam(fusden_plasma, fusden_plasma_alpha, p_plasma_dt_mw):
    """Total fusion rates and D-T power (MW) with no neutral beam: the plasma values, unchanged.

    The beam arm is not implemented.
    """
    return fusden_plasma, fusden_plasma_alpha, p_plasma_dt_mw


def calculate_clipped_radiation_powers(
    pden_plasma_core_rad_mw_unclipped, pden_plasma_outer_rad_mw_unclipped, vol_plasma
):
    """Clipped core and outer radiation power densities (MW/m^3), and the two total radiated powers (MW). Clipped at zero from below."""
    pden_plasma_core_rad_mw = jnp.maximum(pden_plasma_core_rad_mw_unclipped, 0.0)
    pden_plasma_outer_rad_mw = jnp.maximum(pden_plasma_outer_rad_mw_unclipped, 0.0)
    # Core radiation uses `vol_plasma`, not the core volume, as in PROCESS.
    return (
        pden_plasma_core_rad_mw,
        pden_plasma_outer_rad_mw,
        pden_plasma_core_rad_mw * vol_plasma,
        pden_plasma_outer_rad_mw * vol_plasma,
    )


def _wall_load_scaled_plasma_surface(ffwal, power_mw, a_plasma_surface):
    """Neutron wall load (MW/m^2) over the plasma surface, scaled by `ffwal`. Reads no first-wall field."""
    return ffwal * power_mw / a_plasma_surface


def _wall_load_first_wall_area_pre_2014(power_mw, fhole, a_fw_total):
    """Neutron wall load (MW/m^2) over the first-wall area, less the hole fraction (pre-2014 power flow)."""
    return (1.0e0 - fhole) * power_mw / a_fw_total


def _wall_load_first_wall_area_comprehensive_2014(
    power_mw, fhole, a_fw_total, f_a_fw_outboard_hcd, f_ster_div_single
):
    """Neutron wall load (MW/m^2) over the first-wall area, also less the HCD and divertor solid angles (2014 power flow)."""
    return (
        (1.0e0 - fhole - f_a_fw_outboard_hcd - f_ster_div_single) * power_mw / a_fw_total
    )


def calculate_neutron_wall_load_scaled_plasma_surface(
    ffwal, p_neutron_total_mw, a_plasma_surface
):
    """Neutron wall load (MW/m^2), scaled-plasma-surface arm."""
    return _wall_load_scaled_plasma_surface(ffwal, p_neutron_total_mw, a_plasma_surface)


def calculate_neutron_wall_load_first_wall_area_pre_2014(
    p_neutron_total_mw, fhole, a_fw_total
):
    """Neutron wall load (MW/m^2), first-wall-area arm, pre-2014 power flow."""
    return _wall_load_first_wall_area_pre_2014(p_neutron_total_mw, fhole, a_fw_total)


def calculate_neutron_wall_load_first_wall_area_comprehensive_2014(
    p_neutron_total_mw, fhole, a_fw_total, f_a_fw_outboard_hcd, f_ster_div_single
):
    """Neutron wall load (MW/m^2), first-wall-area arm, 2014 power flow."""
    return _wall_load_first_wall_area_comprehensive_2014(
        p_neutron_total_mw, fhole, a_fw_total, f_a_fw_outboard_hcd, f_ster_div_single
    )


def calculate_heating_and_radiation_power_ignited(
    f_p_alpha_plasma_deposited,
    p_alpha_total_mw,
    p_non_alpha_charged_mw,
    p_plasma_ohmic_mw,
    pden_plasma_rad_mw,
    vol_plasma,
    f_rad,
):
    """Heating and radiation power (MW) for an ignited plasma: no injected heating."""
    return _heating_and_radiation_power(
        0.0,
        f_p_alpha_plasma_deposited,
        p_alpha_total_mw,
        p_non_alpha_charged_mw,
        p_plasma_ohmic_mw,
        pden_plasma_rad_mw,
        vol_plasma,
        f_rad,
    )


def calculate_heating_and_radiation_power_non_ignited(
    f_p_alpha_plasma_deposited,
    p_alpha_total_mw,
    p_non_alpha_charged_mw,
    p_plasma_ohmic_mw,
    pden_plasma_rad_mw,
    vol_plasma,
    f_rad,
    p_hcd_injected_total_mw,
):
    """Heating and radiation power (MW) for a non-ignited plasma; the injected heating is added after the clamp."""
    return _heating_and_radiation_power(
        p_hcd_injected_total_mw,
        f_p_alpha_plasma_deposited,
        p_alpha_total_mw,
        p_non_alpha_charged_mw,
        p_plasma_ohmic_mw,
        pden_plasma_rad_mw,
        vol_plasma,
        f_rad,
    )


def _heating_and_radiation_power(
    p_hcd_added_mw,
    f_p_alpha_plasma_deposited,
    p_alpha_total_mw,
    p_non_alpha_charged_mw,
    p_plasma_ohmic_mw,
    pden_plasma_rad_mw,
    vol_plasma,
    f_rad,
):
    """Shared body of the heating and radiation power, given the injected heating term."""
    p_plasma_rad_mw_raw = pden_plasma_rad_mw * vol_plasma

    powht = (
        f_p_alpha_plasma_deposited * p_alpha_total_mw
        + p_non_alpha_charged_mw
        + p_plasma_ohmic_mw
        - p_plasma_rad_mw_raw
    )
    powht = jnp.maximum(0.00001e0, powht)

    powht = powht + p_hcd_added_mw

    psolradmw = f_rad * powht
    p_plasma_separatrix_mw = powht - psolradmw
    p_plasma_separatrix_mw = jnp.maximum(0.001e0, p_plasma_separatrix_mw)

    p_plasma_rad_mw = jnp.maximum(0.0e0, p_plasma_rad_mw_raw) + psolradmw

    p_fw_alpha_mw = p_alpha_total_mw * (1.0e0 - f_p_alpha_plasma_deposited)

    return p_plasma_rad_mw, psolradmw, p_plasma_separatrix_mw, p_fw_alpha_mw


def calculate_radiated_wall_load_scaled_plasma_surface(
    ffwal,
    a_plasma_surface,
    p_plasma_rad_mw,
    f_fw_rad_max,
    f_p_alpha_plasma_deposited,
    p_alpha_total_mw,
    p_non_alpha_charged_mw,
    p_plasma_ohmic_mw,
    p_hcd_injected_total_mw,
):
    """Radiated wall load (MW/m^2) and radiated fraction, scaled-plasma-surface arm."""
    return _radiated_wall_load(
        _wall_load_scaled_plasma_surface(ffwal, p_plasma_rad_mw, a_plasma_surface),
        p_plasma_rad_mw,
        f_fw_rad_max,
        f_p_alpha_plasma_deposited,
        p_alpha_total_mw,
        p_non_alpha_charged_mw,
        p_plasma_ohmic_mw,
        p_hcd_injected_total_mw,
    )


def calculate_radiated_wall_load_first_wall_area_pre_2014(
    fhole,
    a_fw_total,
    p_plasma_rad_mw,
    f_fw_rad_max,
    f_p_alpha_plasma_deposited,
    p_alpha_total_mw,
    p_non_alpha_charged_mw,
    p_plasma_ohmic_mw,
    p_hcd_injected_total_mw,
):
    """Radiated wall load (MW/m^2) and radiated fraction, first-wall-area arm, pre-2014 power flow."""
    return _radiated_wall_load(
        _wall_load_first_wall_area_pre_2014(p_plasma_rad_mw, fhole, a_fw_total),
        p_plasma_rad_mw,
        f_fw_rad_max,
        f_p_alpha_plasma_deposited,
        p_alpha_total_mw,
        p_non_alpha_charged_mw,
        p_plasma_ohmic_mw,
        p_hcd_injected_total_mw,
    )


def calculate_radiated_wall_load_first_wall_area_comprehensive_2014(
    fhole,
    a_fw_total,
    f_a_fw_outboard_hcd,
    f_ster_div_single,
    p_plasma_rad_mw,
    f_fw_rad_max,
    f_p_alpha_plasma_deposited,
    p_alpha_total_mw,
    p_non_alpha_charged_mw,
    p_plasma_ohmic_mw,
    p_hcd_injected_total_mw,
):
    """Radiated wall load (MW/m^2) and radiated fraction, first-wall-area arm, 2014 power flow."""
    return _radiated_wall_load(
        _wall_load_first_wall_area_comprehensive_2014(
            p_plasma_rad_mw, fhole, a_fw_total, f_a_fw_outboard_hcd, f_ster_div_single
        ),
        p_plasma_rad_mw,
        f_fw_rad_max,
        f_p_alpha_plasma_deposited,
        p_alpha_total_mw,
        p_non_alpha_charged_mw,
        p_plasma_ohmic_mw,
        p_hcd_injected_total_mw,
    )


def _radiated_wall_load(
    pflux_fw_rad_mw,
    p_plasma_rad_mw,
    f_fw_rad_max,
    f_p_alpha_plasma_deposited,
    p_alpha_total_mw,
    p_non_alpha_charged_mw,
    p_plasma_ohmic_mw,
    p_hcd_injected_total_mw,
):
    """Radiated wall load bound and total radiated fraction, shared by the arms, given each arm's photon flux."""
    pflux_fw_rad_max_mw = pflux_fw_rad_mw * f_fw_rad_max

    rad_fraction_total = p_plasma_rad_mw / (
        f_p_alpha_plasma_deposited * p_alpha_total_mw
        + p_non_alpha_charged_mw
        + p_plasma_ohmic_mw
        + p_hcd_injected_total_mw
    )

    return pflux_fw_rad_mw, pflux_fw_rad_max_mw, rad_fraction_total


def calculate_thermal_energy_totals(
    eden_plasma_electrons_thermal_vol_avg,
    eden_plasma_ions_thermal_vol_avg,
    e_plasma_electrons_thermal,
    e_plasma_ions_thermal,
):
    """Stored thermal energy density and total, the electron and ion parts summed."""
    eden_plasma_thermal_vol_avg = (
        eden_plasma_electrons_thermal_vol_avg + eden_plasma_ions_thermal_vol_avg
    )
    e_plasma_thermal_total = e_plasma_electrons_thermal + e_plasma_ions_thermal
    return eden_plasma_thermal_vol_avg, e_plasma_thermal_total


def select_stellarator_beta_and_stored_energy(
    beta_fast_alpha,
    beta_beam,
    nd_plasma_electrons_vol_avg,
    temp_plasma_electron_density_weighted_kev,
    nd_plasma_ions_total_vol_avg,
    temp_plasma_ion_density_weighted_kev,
    b_plasma_total,
    vol_plasma,
    m_ions_total_amu,
    nd_plasma_electron_line,
    b_plasma_toroidal_on_axis,
    eps,
    rmajor,
):
    """The beta and stored-energy outputs of `calculate_stellarator_beta_and_rho_star`."""
    beta_total_vol_avg, e_plasma_beta, _rho_star = (
        calculate_stellarator_beta_and_rho_star(
            beta_fast_alpha,
            beta_beam,
            nd_plasma_electrons_vol_avg,
            temp_plasma_electron_density_weighted_kev,
            nd_plasma_ions_total_vol_avg,
            temp_plasma_ion_density_weighted_kev,
            b_plasma_total,
            vol_plasma,
            m_ions_total_amu,
            nd_plasma_electron_line,
            b_plasma_toroidal_on_axis,
            eps,
            rmajor,
        )
    )
    return beta_total_vol_avg, e_plasma_beta
