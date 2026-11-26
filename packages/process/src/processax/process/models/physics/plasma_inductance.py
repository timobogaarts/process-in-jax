"""Plasma inductance: Wesson, Menard and the iter-3 internal inductance, and volt-second requirements."""

import jax.numpy as jnp

from processax.process.models import constants

RMU0 = constants.RMU0
"""Vacuum permeability (H/m)."""


def calculate_internal_inductance_wesson(alphaj):
    """Normalised internal inductance l_i from the Wesson scaling, using the current profile index alphaj."""
    return jnp.log(1.65 + 0.89 * alphaj)


def calculate_internal_inductance_menard(kappa):
    """Normalised internal inductance l_i for a spherical tokamak, Menard fit (recommended for kappa >
    2.5).
    """
    return 3.4 - kappa


def calculate_normalised_internal_inductance_iter_3(
    b_plasma_poloidal_vol_avg, c_plasma, vol_plasma, rmajor
):
    """Normalised internal inductance l_i(3) (dimensionless). The caller passes the surface poloidal
    field as b_plasma_poloidal_vol_avg; the name does not match the field.
    """
    return (
        2 * vol_plasma * b_plasma_poloidal_vol_avg**2 / (RMU0**2 * c_plasma**2 * rmajor)
    )


def calculate_volt_second_requirements(
    csawth,
    eps,
    f_c_plasma_inductive,
    ejima_coeff,
    kappa,
    rmajor,
    res_plasma,
    plasma_current,
    t_plant_pulse_fusion_ramp,
    t_plant_pulse_burn,
    ind_plasma_internal_norm,
):
    """Volt-seconds (Wb) for ramp-up and burn, plasma inductance (H) and burn loop voltage (V).
    Returns (vs_plasma_internal, ind_plasma_total, vs_plasma_burn_required, vs_plasma_ramp_required,
    vs_self_ind_ramp, vs_res_ramp, vs_plasma_total_required, v_plasma_loop_burn).
    """
    ind_plasma_internal = RMU0 * rmajor * ind_plasma_internal_norm / 2.0
    vs_plasma_internal = ind_plasma_internal * plasma_current

    # Start-up resistive component: ITER formula without the 10 V-s add-on.
    vs_res_ramp = ejima_coeff * RMU0 * plasma_current * rmajor

    # Hirshman and Neilson fit for the external inductance.
    aeps = (1.0 + 1.81 * jnp.sqrt(eps) + 2.05 * eps) * jnp.log(8.0 / eps) - (
        2.0 + 9.25 * jnp.sqrt(eps) - 1.21 * eps
    )
    beps = 0.73 * jnp.sqrt(eps) * (1.0 + 2.0 * eps**4 - 6.0 * eps**5 + 3.7 * eps**6)
    ind_plasma_external = rmajor * RMU0 * aeps * (1.0 - eps) / (1.0 - eps + beps * kappa)

    ind_plasma_total = ind_plasma_external + ind_plasma_internal

    vs_self_ind_ramp = ind_plasma_total * plasma_current
    vs_plasma_ramp_required = vs_res_ramp + vs_self_ind_ramp

    # Flat-top loop voltage, enhanced for MHD sawtooth effects.
    v_plasma_loop_burn = plasma_current * res_plasma * f_c_plasma_inductive
    v_burn_resistive = v_plasma_loop_burn * csawth

    vs_plasma_burn_required = v_burn_resistive * (
        t_plant_pulse_fusion_ramp + t_plant_pulse_burn
    )
    vs_plasma_total_required = vs_plasma_ramp_required + vs_plasma_burn_required

    return (
        vs_plasma_internal,
        ind_plasma_total,
        vs_plasma_burn_required,
        vs_plasma_ramp_required,
        vs_self_ind_ramp,
        vs_res_ramp,
        vs_plasma_total_required,
        v_plasma_loop_burn,
    )


def internal_inductance_norm_scalings(
    alphaj,
    kappa,
    b_plasma_surface_poloidal_average,
    plasma_current,
    vol_plasma,
    rmajor,
):
    """The three normalised internal inductance scalings, evaluated together."""
    return (
        calculate_internal_inductance_wesson(alphaj),
        calculate_internal_inductance_menard(kappa),
        calculate_normalised_internal_inductance_iter_3(
            b_plasma_poloidal_vol_avg=b_plasma_surface_poloidal_average,
            c_plasma=plasma_current,
            vol_plasma=vol_plasma,
            rmajor=rmajor,
        ),
    )


def internal_inductance_norm_wesson(ind_plasma_internal_norm_wesson):
    """The Wesson normalised internal inductance."""
    return ind_plasma_internal_norm_wesson
