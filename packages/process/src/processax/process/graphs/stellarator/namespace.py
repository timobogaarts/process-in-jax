"""Device namespaces: coils, FWBS, and `Stellarator`."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit, Implicit


class StellaratorCoils(eqx.Module):
    """The modular-coil set: geometry, current, casing, ports, structure, cryogenics."""

    coil_toroidal_thickness:   Explicit = dataclasses.field( kw_only=True)
    coil_radial_thickness:     Explicit = dataclasses.field( kw_only=True)
    coil_cross_sectional_area: Explicit = dataclasses.field( kw_only=True)
    coil_half_widths:          Explicit = dataclasses.field( kw_only=True)
    plasma_facing_coil_area:   Explicit = dataclasses.field( kw_only=True)
    coil_coil_toroidal_gap:    Explicit = dataclasses.field( kw_only=True)
    coils_summary_variables:   Explicit = dataclasses.field( kw_only=True)
    stored_magnetic_energy:    Explicit = dataclasses.field( kw_only=True)
    winding_pack_geometry:     Explicit = dataclasses.field( kw_only=True)
    coil_current:              Explicit = dataclasses.field( kw_only=True)
    coil_casing:               Explicit = dataclasses.field( kw_only=True)
    vertical_ports:            Explicit = dataclasses.field( kw_only=True)
    horizontal_ports:          Explicit = dataclasses.field( kw_only=True)
    # Owns `.build.z_tf_inside_half`, not `Build`.
    z_tf_inside_half: Explicit = dataclasses.field(kw_only=True)
    # Carved out of the inline `st_coil` geometry block, like `ZTfInsideHalf`.
    tf_cryo_area: Explicit = dataclasses.field(kw_only=True)
    # Bound fresh: no feedback path leads back into it.
    len_tf_coil:       Explicit = dataclasses.field( kw_only=True)
    coils_mass:        Explicit = dataclasses.field( kw_only=True)  # TF coil mass at `.tfcoil.den_tf_sc_material`
    max_force_density: Explicit = dataclasses.field( kw_only=True)
    maximum_stress:    Explicit = dataclasses.field( kw_only=True)
    quench_protection: Explicit = dataclasses.field( kw_only=True)
    # `winding_pack_total_size`, split around `Intersect`.
    winding_pack_intersect_inputs: Explicit = dataclasses.field( kw_only=True)  # one variant per superconductor
    intersect:                     Implicit = dataclasses.field( kw_only=True)
    winding_pack_total_size_post:  Explicit = dataclasses.field( kw_only=True)


class StellaratorFwbs(eqx.Module):
    """First wall, blanket and shield."""

    blanket_shield_power: Explicit = dataclasses.field( kw_only=True)  # by blanket model, power flow and coolant pumping
    blanket_masses:       Explicit = dataclasses.field( kw_only=True)  # by blanket model and blanket type

    # S1: with or without the power flow.
    fw_blanket_shield_geometry: Explicit = dataclasses.field( kw_only=True)
    cryostat_and_vv_geometry:   Explicit = dataclasses.field( kw_only=True)
    # Reads `.divertor.a_div_surface_total` from `Divertor`, which runs first.
    divertor_plate_mass: Explicit = dataclasses.field( kw_only=True)
    shield_mass:         Explicit = dataclasses.field( kw_only=True)


class Stellarator(eqx.Module):
    """Everything device-specific: the machine's own geometry, coils, and FWBS."""

    config:                        dict | None      = dataclasses.field( kw_only=True)  # the `.stellarator_config.*` fields: None, stated (in the machine's own values), or computed by a graph placed in this slot
    heating:                       Explicit         = dataclasses.field( kw_only=True)  # auxiliary heating method
    fw_area:                       Explicit         = dataclasses.field( kw_only=True)  # first-wall area, with or without the power flow
    coils:                         StellaratorCoils = dataclasses.field( kw_only=True)
    fwbs:                          StellaratorFwbs  = dataclasses.field( kw_only=True)
    sudo_density_limit:            Explicit         = dataclasses.field( kw_only=True)
    structure_masses:              Explicit         = dataclasses.field( kw_only=True)
    build:                         Explicit         = dataclasses.field( kw_only=True)
    divertor:                      Explicit         = dataclasses.field( kw_only=True)
    injected_power_total:          Explicit         = dataclasses.field( kw_only=True)
    beam_current:                  Explicit         = dataclasses.field( kw_only=True)
    fusion_gain:                   Explicit         = dataclasses.field( kw_only=True)
    pulse_durations:               Explicit         = dataclasses.field( kw_only=True)
    profile_values:                Explicit         = dataclasses.field( kw_only=True)
    effective_thermal_diffusivity: Explicit         = dataclasses.field( kw_only=True)
    # `rho_star` is owned by `DimensionlessPlasmaParameters`; this node discards it.
    stellarator_beta_and_stored_energy:       Explicit = dataclasses.field( kw_only=True)
    poloidal_field_from_rotational_transform: Explicit = dataclasses.field( kw_only=True)
    total_field:                              Explicit = dataclasses.field( kw_only=True)
    # Owns the clipped `.physics.pden_plasma_*_rad_mw` fields and produces `.physics.p_plasma_inner_rad_mw`.
    clipped_radiation_powers:        Explicit = dataclasses.field( kw_only=True)
    neutron_wall_load:               Explicit = dataclasses.field( kw_only=True)  # scaled to the plasma surface, or over the first-wall area
    heating_and_radiation_power:     Explicit = dataclasses.field( kw_only=True)  # ignited or not
    radiated_wall_load_and_fraction: Explicit = dataclasses.field( kw_only=True)  # same arms as `neutron_wall_load`
    thermal_energy_totals:           Explicit = dataclasses.field( kw_only=True)
    stellarator_scaling_factors:     Explicit = dataclasses.field( kw_only=True)
    stellarator_plasma_geometry:     Explicit = dataclasses.field( kw_only=True)
