"""Plasma physics namespaces: profiles, confinement time, and `Physics`."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit


class ProfileParameterisationParabolic(eqx.Module):
    """Parabolic profiles, with no pedestal."""

    ecrh_density_limit:             Explicit | None = dataclasses.field( kw_only=True)  # stellarator only
    parabolic_temperature_profile:  Explicit        = dataclasses.field( kw_only=True)
    parabolic_on_axis_densities:    Explicit        = dataclasses.field( kw_only=True)
    parabolic_on_axis_temperatures: Explicit        = dataclasses.field( kw_only=True)
    parabolic_gradient_lengths:     Explicit        = dataclasses.field( kw_only=True)
    # Line-average and density-weighted temperatures, used by fusion reactivity and beta.
    parabolic_profile_values: Explicit = dataclasses.field(kw_only=True)
    # Resets the L-mode pedestal and separatrix values.
    l_mode_profile_reset: Explicit = dataclasses.field(kw_only=True)


class ProfileParameterisationPedestal(eqx.Module):
    """Pedestal profiles."""

    pedestal_separatrix:           Explicit = dataclasses.field( kw_only=True)  # from fractions or densities
    pedestal_temperature_profile:  Explicit = dataclasses.field( kw_only=True)
    pedestal_on_axis_densities:    Explicit = dataclasses.field( kw_only=True)
    pedestal_on_axis_temperatures: Explicit = dataclasses.field( kw_only=True)
    # Mirrors `parabolic_profile_values`.
    pedestal_profile_values: Explicit = dataclasses.field(kw_only=True)


class PhysicsProfiles(eqx.Module):
    """Plasma profile shapes and their volume averages."""

    parameterisation: (
        ProfileParameterisationParabolic | ProfileParameterisationPedestal
    ) = dataclasses.field(kw_only=True)  # parabolic or pedestal

    profile_factors: Explicit = dataclasses.field(kw_only=True)
    # Shared by both arms.
    profile_grid:        Explicit = dataclasses.field( kw_only=True)
    ne_profile_integral: Explicit = dataclasses.field( kw_only=True)
    te_profile_integral: Explicit = dataclasses.field( kw_only=True)
    density_profile:     Explicit = dataclasses.field( kw_only=True)
    # Runs in both pedestal arms. None: the ion temperature is an input at `.physics.temp_plasma_ion_vol_avg_kev`.
    ion_vol_avg_temperature: Explicit | None = dataclasses.field(kw_only=True)


class PhysicsConfinementTime(eqx.Module):
    """Energy confinement: the head, the scaling law, and the tail."""

    inputs:                    Explicit = dataclasses.field( kw_only=True)  # unit conversions for the confinement laws
    elongation:                Explicit = dataclasses.field( kw_only=True)  # `.physics.kappa_ipb`
    power_loss:                Explicit = dataclasses.field( kw_only=True)  # `.physics.p_plasma_loss_mw`
    scaling:                   Explicit = dataclasses.field( kw_only=True)  # the confinement law
    double_and_triple_product: Explicit = dataclasses.field( kw_only=True)  # `.physics.ntau` and `.physics.nTtau`
    tail:                      Explicit = dataclasses.field( kw_only=True)  # everything after the confinement law
    hstar:                     Explicit = dataclasses.field( kw_only=True)  # `.physics.hstar`


class Physics(eqx.Module):
    """Plasma physics: composition, profiles, fusion rates, beta, exhaust."""

    fusion_power_totals_mw: Explicit = dataclasses.field(kw_only=True)
    # The non-beam fusion totals; the beam arm has no node.
    fusion_totals_no_beam:       Explicit               = dataclasses.field( kw_only=True)
    profiles:                    PhysicsProfiles        = dataclasses.field( kw_only=True)
    confinement_time:            PhysicsConfinementTime = dataclasses.field( kw_only=True)
    fusion_rates:                Explicit               = dataclasses.field( kw_only=True)
    set_fusion_powers:           Explicit               = dataclasses.field( kw_only=True)
    synchrotron_radiation_power: Explicit               = dataclasses.field( kw_only=True)
    # All 14 species; the species set is fixed at graph assembly.
    impurity_radiation_totals:    Explicit = dataclasses.field( kw_only=True)
    plasma_radiation_powers:      Explicit = dataclasses.field( kw_only=True)
    ion_electron_equilibration:   Explicit = dataclasses.field( kw_only=True)
    auxiliary_physics_quantities: Explicit = dataclasses.field( kw_only=True)
    total_plasma_heating_power:   Explicit = dataclasses.field( kw_only=True)
    electron_thermal_energy:      Explicit = dataclasses.field( kw_only=True)
    ion_thermal_energy:           Explicit = dataclasses.field( kw_only=True)
    fast_alpha_fraction:          Explicit = dataclasses.field( kw_only=True)  # ITER physics rules or Ward
    fast_alpha_beta:              Explicit = dataclasses.field( kw_only=True)
    # The composition reads the stack of the species a machine states and writes H and He: disjoint places, so no `Cut` is needed.
    heavy_impurity_fractions:                       Explicit = dataclasses.field( kw_only=True)
    beam_ions:                                      Explicit = dataclasses.field( kw_only=True)  # ignited (none) or not
    plasma_composition:                             Explicit = dataclasses.field( kw_only=True)
    calculate_effective_charge_ionisation_profiles: Explicit = dataclasses.field( kw_only=True)
    dimensionless_plasma_parameters:                Explicit = dataclasses.field( kw_only=True)
    radiation_fraction:                             Explicit = dataclasses.field( kw_only=True)
