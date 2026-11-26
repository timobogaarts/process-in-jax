"""Tokamak-only physics namespaces."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit


class TokamakPhysics(eqx.Module):
    """Tokamak radiation, separatrix and ohmic heating slots."""

    unclipped_radiation_powers:  Explicit = dataclasses.field( kw_only=True)  # the stellarator clips the same function's output
    total_radiation_power:       Explicit = dataclasses.field( kw_only=True)
    separatrix_power:            Explicit = dataclasses.field( kw_only=True)  # ignited or not
    ohmic_heating:               Explicit = dataclasses.field( kw_only=True)
    positive_separatrix_power:   Explicit = dataclasses.field( kw_only=True)  # `.physics.p_plasma_separatrix_mw`
    re_attachment_metric:        Explicit = dataclasses.field( kw_only=True)  # `.physics.p_div_bt_q_aspect_rmajor_mw`
    psep_over_r_metric:          Explicit = dataclasses.field( kw_only=True)  # `.physics.p_plasma_separatrix_rmajor_mw`
    coulomb_logarithm:           Explicit = dataclasses.field( kw_only=True)  # `.physics.dlamie`
    plasma_surface_neutron_flux: Explicit = dataclasses.field( kw_only=True)  # `.physics.pflux_plasma_surface_neutron_avg_mw`


class TokamakPlasmaBeta(eqx.Module):
    """Tokamak beta: energy, limit, and the toroidal, poloidal and thermal betas."""

    energy_from_beta: Explicit        = dataclasses.field( kw_only=True)  # `.physics.e_plasma_beta`
    norm_max:         Explicit | None = dataclasses.field( kw_only=True)  # `None` when the machine states `beta_norm_max`
    limit:            Explicit        = dataclasses.field( kw_only=True)  # `.physics.beta_vol_avg_max`
    toroidal:         Explicit        = dataclasses.field( kw_only=True)  # `.physics.beta_toroidal_vol_avg`
    poloidal:         Explicit        = dataclasses.field( kw_only=True)  # `.physics.beta_poloidal_vol_avg`
    thermal:          Explicit        = dataclasses.field( kw_only=True)  # `.physics.beta_thermal_vol_avg`


class TokamakPulse(eqx.Module):
    """Tokamak pulse: plasma-current ramp times and pulse durations."""

    ramp_times: Explicit        = dataclasses.field( kw_only=True)  # pulsed or steady state
    durations:  Explicit        = dataclasses.field( kw_only=True)  # pulse-duration sums
    burn_time:  Explicit | None = dataclasses.field( kw_only=True)


class TokamakCurrentDrive(eqx.Module):
    """Tokamak heating and current drive slots."""

    primary_efficiency:       Explicit = dataclasses.field( kw_only=True)  # one variant per primary heating and current drive method
    secondary_driven_current: Explicit = dataclasses.field( kw_only=True)
    primary_injected_power:   Explicit = dataclasses.field( kw_only=True)
    primary_powers:           Explicit = dataclasses.field( kw_only=True)  # by primary method, with or without a secondary
    injected_power_total:     Explicit = dataclasses.field( kw_only=True)
    electric_total:           Explicit = dataclasses.field( kw_only=True)  # zero when ignited; otherwise primary plus secondary electric power
    fusion_gain:              Explicit = dataclasses.field( kw_only=True)


class TokamakPlasmaGeom(eqx.Module):
    """Tokamak plasma cross-section slots."""

    minor_radius: Explicit = dataclasses.field( kw_only=True)  # `.physics.rminor` and `.physics.eps`
    shape:        Explicit = dataclasses.field( kw_only=True)  # elongation and triangularity
    geometry:     Explicit = dataclasses.field( kw_only=True)  # poloidal length, volume and areas
