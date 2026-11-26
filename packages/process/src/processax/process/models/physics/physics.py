"""Tokamak physics: fields, radiation and separatrix power, ramp times, beta, and the Coulomb logarithm."""

import jax.numpy as jnp

from processax.process.models import constants


def calculate_surface_averaged_poloidal_field_amperes(cur_plasma, len_plasma_poloidal):
    """Surface-averaged poloidal field from Ampere's law (T)."""
    return constants.RMU0 * cur_plasma / len_plasma_poloidal


def calculate_unclipped_radiation_powers(
    pden_plasma_core_rad_mw_unclipped,
    pden_plasma_outer_rad_mw_unclipped,
    vol_plasma,
):
    """Core and outer radiation power densities (MW/m^3) and their volume integrals (MW).
    Not clipped at zero, unlike the stellarator: a negative core density propagates through.
    """
    pden_plasma_core_rad_mw = pden_plasma_core_rad_mw_unclipped
    pden_plasma_outer_rad_mw = pden_plasma_outer_rad_mw_unclipped
    return (
        pden_plasma_core_rad_mw,
        pden_plasma_outer_rad_mw,
        pden_plasma_core_rad_mw * vol_plasma,
        pden_plasma_outer_rad_mw * vol_plasma,
    )


def calculate_total_radiation_power(pden_plasma_rad_mw, vol_plasma):
    """Total radiated power (MW)."""
    return pden_plasma_rad_mw * vol_plasma


def calculate_separatrix_power(
    f_p_alpha_plasma_deposited,
    p_alpha_total_mw,
    p_non_alpha_charged_mw,
    p_hcd_injected_total_mw,
    p_plasma_ohmic_mw,
    p_plasma_rad_mw,
):
    """Power crossing the separatrix (MW), before the positivity transform. May be negative."""
    return (
        f_p_alpha_plasma_deposited * p_alpha_total_mw
        + p_non_alpha_charged_mw
        + p_hcd_injected_total_mw
        + p_plasma_ohmic_mw
        - p_plasma_rad_mw
    )


def force_positive_separatrix_power(p_plasma_separatrix_mw_raw):
    """Positivity transform of the separatrix power (MW): p / (1 - exp(-p)). Smooth, not a clip.
    Returns nan at exactly zero, as PROCESS does.
    """
    return p_plasma_separatrix_mw_raw / (1 - jnp.exp(-p_plasma_separatrix_mw_raw))


def calculate_pulsed_plant_ramp_times(plasma_current):
    """Plasma-current ramp-up and ramp-down times (s) for a pulsed plant: plasma_current / 1e5 s."""
    t_plant_pulse_plasma_current_ramp_up = plasma_current / 1.0e5
    return (
        t_plant_pulse_plasma_current_ramp_up,
        t_plant_pulse_plasma_current_ramp_up,
    )


def calculate_continuous_plant_ramp_times(plasma_current):
    """Plasma-current ramp times (s) for a continuous plant: plasma_current / 5e5 s, all three equal."""
    t_plant_pulse_plasma_current_ramp_up = plasma_current / 5.0e5
    return (
        t_plant_pulse_plasma_current_ramp_up,
        t_plant_pulse_plasma_current_ramp_up,
        t_plant_pulse_plasma_current_ramp_up,
    )


def calculate_plasma_energy_from_beta(beta, b_field, vol_plasma):
    """Plasma stored energy derived from beta (J)."""
    return (1.5e0 * beta * b_field**2) / (2.0e0 * constants.RMU0) * vol_plasma


def plasma_ohmic_heating(
    f_c_plasma_inductive,
    kappa95,
    plasma_current,
    rmajor,
    rminor,
    temp_plasma_electron_density_weighted_kev,
    vol_plasma,
    zeff,
    plasma_res_factor,
):
    """Ohmic heating power (MW), its density (MW/m^3), the neo-classical factor and plasma resistance
    (ohm), IPDG89. Known defect kept as in PROCESS: the chained comparison 2.5 >= A <= 4.0 tests A
    <= 2.5, not 2.5 to 4.0.
    """
    t10 = temp_plasma_electron_density_weighted_kev / 10.0

    res_plasma = (
        plasma_res_factor * 2.15e-9 * zeff * rmajor / (kappa95 * rminor**2 * t10**1.5)
    )

    # Chained comparison, as in PROCESS: tests A <= 2.5.
    f_res_plasma_neo = jnp.where(
        rmajor / rminor <= 2.5, 1.0, 4.3 - 0.6 * rmajor / rminor
    )

    res_plasma = res_plasma * f_res_plasma_neo

    pden_plasma_ohmic_mw = (
        f_c_plasma_inductive * plasma_current**2 * res_plasma * 1.0e-6 / vol_plasma
    )

    p_plasma_ohmic_mw = pden_plasma_ohmic_mw * vol_plasma

    return pden_plasma_ohmic_mw, p_plasma_ohmic_mw, f_res_plasma_neo, res_plasma


def calculate_coulomb_logarithm_ion_electron(
    nd_plasma_electrons_vol_avg, temp_plasma_electron_vol_avg_kev
):
    """Coulomb logarithm for ion-electron collisions (dimensionless)."""
    return (
        31.3
        - (jnp.log(nd_plasma_electrons_vol_avg) / 2.0)
        + jnp.log(temp_plasma_electron_vol_avg_kev * 1000.0)
    )


def calculate_pflux_plasma_surface_neutron_avg_mw(p_neutron_total_mw, a_plasma_surface):
    """Average neutron flux through the plasma surface (MW/m^2), from the total neutron power."""
    return p_neutron_total_mw / a_plasma_surface


def calculate_beta_norm_max_wesson(ind_plasma_internal_norm):
    """Wesson normalised beta limit, beta_N_max = 4 l_i."""
    return 4 * ind_plasma_internal_norm


def calculate_beta_limit_from_norm(
    b_plasma_toroidal_on_axis,
    beta_norm_max,
    plasma_current,
    rminor,
):
    """Maximum volume-averaged beta from the normalised limit (AEA FUS 172). The 0.01 converts the
    Troyon coefficient from percent.
    """
    return (
        0.01
        * beta_norm_max
        * (plasma_current / 1.0e6)
        / (rminor * b_plasma_toroidal_on_axis)
    )


def calculate_toroidal_beta(
    beta_total_vol_avg,
    b_plasma_total,
    b_plasma_toroidal_on_axis,
):
    """Volume-averaged toroidal beta (dimensionless)."""
    return beta_total_vol_avg * b_plasma_total**2 / b_plasma_toroidal_on_axis**2


def calculate_poloidal_beta(b_plasma_total, b_plasma_poloidal_average, beta):
    """Volume-averaged poloidal beta (dimensionless), after Freidberg (2007), p. 270."""
    return beta * (b_plasma_total / b_plasma_poloidal_average) ** 2


def calculate_thermal_beta(beta_total_vol_avg, beta_fast_alpha, beta_beam):
    """Volume-averaged thermal beta: total less the fast-alpha and beam contributions."""
    return beta_total_vol_avg - beta_fast_alpha - beta_beam
