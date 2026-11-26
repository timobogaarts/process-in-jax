"""Heating and current drive: ECRH, secondary and primary systems, and the fusion gain."""

import jax.numpy as jnp

from processax.process.models import constants


def user_input_electron_cyclotron_efficiency(
    eta_cd_norm_ecrh, nd_plasma_electrons_vol_avg, rmajor
):
    """ECRH current drive efficiency from a user-supplied normalised gamma."""
    dene20 = nd_plasma_electrons_vol_avg * 1.0e-20
    return eta_cd_norm_ecrh / (dene20 * rmajor)


def _freethy_efficiency(cutoff, temp_plasma_electron_vol_avg_kev, n_charge_plasma_effective_vol_avg, rmajor,
                        nd_plasma_electrons_vol_avg, b_plasma_toroidal_on_axis, n_ecrh_harmonic, feffcd):
    """ECCD efficiency from the Freethy model, scaled by feffcd. cutoff(fc, fp, n_ecrh_harmonic) is the
    wave cut-off frequency.
    """
    fc = (
        1
        / (2 * jnp.pi)
        * constants.ELECTRON_CHARGE
        * b_plasma_toroidal_on_axis
        / constants.ELECTRON_MASS
    )

    fp = (
        1
        / (2 * jnp.pi)
        * jnp.sqrt(
            nd_plasma_electrons_vol_avg
            * constants.ELECTRON_CHARGE**2
            / (constants.ELECTRON_MASS * constants.EPSILON0)
        )
    )

    # ECCD scaling factor: 0.18 tuned to a GRAY study, then the Zeff correction.
    xi_cd = 0.18e0 * (4.8e0 / (2 + n_charge_plasma_effective_vol_avg))

    eta_cd = (
        xi_cd
        * temp_plasma_electron_vol_avg_kev
        / (3.27e0 * rmajor * (nd_plasma_electrons_vol_avg / 1.0e19))
    )

    f_cutoff = cutoff(fc, fp, n_ecrh_harmonic)

    # Coupling factor: 1 unless the cut-off is below the cyclotron harmonic, smoothed by tanh.
    a = 0.1
    cutoff_factor = 0.5 * (
        1 + jnp.tanh((2 / a) * ((n_ecrh_harmonic * fc - f_cutoff) / fp - a))
    )

    return eta_cd * cutoff_factor * feffcd


def freethy_electron_cyclotron_efficiency_o_mode(temp_plasma_electron_vol_avg_kev, n_charge_plasma_effective_vol_avg,
                                                 rmajor, nd_plasma_electrons_vol_avg, b_plasma_toroidal_on_axis,
                                                 n_ecrh_harmonic, feffcd):
    """Freethy ECCD efficiency, O-mode: the cut-off is the plasma frequency."""
    return _freethy_efficiency(lambda fc, fp, n: fp, temp_plasma_electron_vol_avg_kev, n_charge_plasma_effective_vol_avg,
                               rmajor, nd_plasma_electrons_vol_avg, b_plasma_toroidal_on_axis, n_ecrh_harmonic, feffcd)


def freethy_electron_cyclotron_efficiency_x_mode(temp_plasma_electron_vol_avg_kev, n_charge_plasma_effective_vol_avg,
                                                 rmajor, nd_plasma_electrons_vol_avg, b_plasma_toroidal_on_axis,
                                                 n_ecrh_harmonic, feffcd):
    """Freethy ECCD efficiency, X-mode: right-hand cut-off.
    As upstream: the harmonic multiplies fc**2 inside the root.
    """
    return _freethy_efficiency(lambda fc, fp, n: 0.5 * (fc + jnp.sqrt(n * fc**2 + 4 * fp**2)),
                               temp_plasma_electron_vol_avg_kev, n_charge_plasma_effective_vol_avg, rmajor,
                               nd_plasma_electrons_vol_avg, b_plasma_toroidal_on_axis, n_ecrh_harmonic, feffcd)


def hcd_secondary_driven_current(
    eta_cd_hcd_secondary, p_hcd_secondary_injected_mw, plasma_current
):
    """Secondary-system driven current (A) and its fraction of the plasma current."""
    c_hcd_secondary_driven = eta_cd_hcd_secondary * p_hcd_secondary_injected_mw * 1.0e6
    return c_hcd_secondary_driven, c_hcd_secondary_driven / plasma_current


def hcd_primary_injected_power_mw(
    f_c_plasma_auxiliary,
    f_c_plasma_hcd_secondary,
    plasma_current,
    eta_cd_hcd_primary,
):
    """Primary-system injected power (MW) needed for the auxiliary current fraction the secondary does
    not supply.
    """
    return (
        1.0e-6
        * (f_c_plasma_auxiliary - f_c_plasma_hcd_secondary)
        * plasma_current
        / eta_cd_hcd_primary
    )


def electron_cyclotron_primary_powers(
    p_hcd_ecrh_injected_secondary_mw,
    p_hcd_primary_injected_mw,
    p_hcd_primary_extra_heat_mw,
    eta_ecrh_injector_wall_plug,
):
    """ECRH primary wall-plug power (MW) and total ECRH injected power (MW)."""
    p_hcd_primary_total_mw = p_hcd_primary_injected_mw + p_hcd_primary_extra_heat_mw

    p_hcd_primary_electric_mw = p_hcd_primary_total_mw / eta_ecrh_injector_wall_plug
    p_hcd_ecrh_injected_total_mw = (
        p_hcd_ecrh_injected_secondary_mw + p_hcd_primary_total_mw
    )
    p_hcd_ecrh_electric_mw = p_hcd_ecrh_injected_total_mw / eta_ecrh_injector_wall_plug
    return (
        p_hcd_ecrh_injected_total_mw,
        p_hcd_ecrh_electric_mw,
        eta_ecrh_injector_wall_plug,
        p_hcd_primary_electric_mw,
    )


def hcd_injected_power_total_mw(
    p_hcd_primary_injected_mw,
    p_hcd_primary_extra_heat_mw,
    p_hcd_secondary_injected_mw,
    p_hcd_secondary_extra_heat_mw,
):
    """Total injected power that contributes to heating (MW). Also read by
    PlasmaPowerLossNonIgnitedCoreRadiation in confinement_time.py.
    """
    return (
        p_hcd_primary_injected_mw
        + p_hcd_primary_extra_heat_mw
        + p_hcd_secondary_injected_mw
        + p_hcd_secondary_extra_heat_mw
    )


def hcd_electric_total_mw(p_hcd_primary_electric_mw, p_hcd_secondary_electric_mw):
    """Total wall-plug power of the heating systems (MW)."""
    return p_hcd_primary_electric_mw + p_hcd_secondary_electric_mw


def hcd_electric_total_mw_ignited():
    """Total wall-plug power of the heating systems on an ignited plasma (MW): taken as zero."""
    return 0.0


def fusion_gain(
    p_fusion_total_mw,
    p_hcd_injected_total_mw,
    p_beam_orbit_loss_mw,
    p_plasma_ohmic_mw,
):
    """Fusion gain Q: fusion power over injected, orbit-loss and ohmic power. No guard against zero
    input power.
    """
    return p_fusion_total_mw / (
        p_hcd_injected_total_mw + p_beam_orbit_loss_mw + p_plasma_ohmic_mw
    )

