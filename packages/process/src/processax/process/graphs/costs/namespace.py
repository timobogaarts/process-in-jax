"""The cost model namespace: which cost nodes this machine has."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit


class Costs(eqx.Module):
    """The 1990 cost model."""

    # Fields without a default are the machine's to fill.
    convert_fpy_to_calendar: Explicit = dataclasses.field( kw_only=True)
    structures_cost:         Explicit = dataclasses.field( kw_only=True)  # Account 21
    # Magnetic confinement: there are no inertial-fusion variants.
    first_wall_cost: Explicit = dataclasses.field( kw_only=True)  # Account 221.1
    blanket_cost:    Explicit = dataclasses.field( kw_only=True)  # Account 221.2
    shield_cost:     Explicit = dataclasses.field( kw_only=True)  # Account 221.3
    # Reactor structure: a tokamak slot, `None` on a stellarator.
    reactor_structure_cost: Explicit | None = dataclasses.field(
        kw_only=True
    )  # Account 221.4
    divertor_cost: Explicit = dataclasses.field( kw_only=True)  # Account 221.5
    reactor_cost:  Explicit = dataclasses.field( kw_only=True)  # Account 221 total
    # Account 222.1: superconducting TF magnet; the resistive arm is not registered.
    tf_magnet_cost_superconducting: Explicit        = dataclasses.field( kw_only=True)
    pf_magnet_cost:                 Explicit | None = dataclasses.field( kw_only=True)  # Account 222.2; None on a stellarator
    # Accounts 221.4, 222.2 and 225.2 are `None` on a stellarator (no PF coils, no reactor structure).
    vacuum_vessel_assembly_cost: Explicit = dataclasses.field( kw_only=True)  # Account 222.3
    magnets_cost:                Explicit = dataclasses.field( kw_only=True)  # Account 222 total
    power_injection_cost:        Explicit = dataclasses.field( kw_only=True)  # Account 223
    vacuum_system_cost:          Explicit = dataclasses.field( kw_only=True)  # Account 224
    tf_coil_power_conditioning_cost: Explicit = dataclasses.field(
        kw_only=True
    )  # Account 225.1
    pf_coil_power_conditioning_cost: Explicit | None = dataclasses.field(
        kw_only=True
    )  # Account 225.2; None on a stellarator
    # `None` on a steady-state plant.
    energy_storage_cost:              Explicit | None = dataclasses.field( kw_only=True)  # Account 225.3
    power_conditioning_cost:          Explicit        = dataclasses.field( kw_only=True)  # Account 225 total
    reactor_cooling_system_cost:      Explicit        = dataclasses.field( kw_only=True)  # Account 2261
    auxiliary_component_cooling_cost: Explicit        = dataclasses.field( kw_only=True)
    cryogenic_system_cost:            Explicit        = dataclasses.field( kw_only=True)  # Account 2263
    heat_transport_system_cost:       Explicit        = dataclasses.field( kw_only=True)  # Account 226 total
    fuelling_system_cost:             Explicit        = dataclasses.field( kw_only=True)  # Account 2271
    # Account 2272; also writes `.physics.wtgpd`, the one field outside `.costs.*`.
    fuel_processing_cost:              Explicit = dataclasses.field( kw_only=True)
    atmospheric_recovery_cost:         Explicit = dataclasses.field( kw_only=True)  # Account 2273
    nuclear_building_ventilation_cost: Explicit = dataclasses.field( kw_only=True)
    fuel_handling_cost:                Explicit = dataclasses.field( kw_only=True)  # Account 227 total
    instrumentation_and_control_cost:  Explicit = dataclasses.field( kw_only=True)
    maintenance_equipment_cost:        Explicit = dataclasses.field( kw_only=True)  # Account 229
    fusion_power_island_cost:          Explicit = dataclasses.field( kw_only=True)  # Account 22 total
    turbine_plant_equipment_cost: Explicit = dataclasses.field(
        kw_only=True
    )  # Account 23
    switchyard_cost:               Explicit        = dataclasses.field( kw_only=True)  # Account 241
    transformers_cost:             Explicit        = dataclasses.field( kw_only=True)  # Account 242
    low_voltage_cost:              Explicit        = dataclasses.field( kw_only=True)  # Account 243
    diesel_generators_cost:        Explicit        = dataclasses.field( kw_only=True)  # Account 244
    auxiliary_facility_power_cost: Explicit        = dataclasses.field( kw_only=True)  # Account 245
    electric_plant_equipment_cost: Explicit        = dataclasses.field( kw_only=True)
    misc_plant_equipment_cost:     Explicit        = dataclasses.field( kw_only=True)  # Account 25
    heat_rejection_cost:           Explicit        = dataclasses.field( kw_only=True)  # Account 26
    total_plant_direct_cost:       Explicit        = dataclasses.field( kw_only=True)
    indirect_costs:                Explicit        = dataclasses.field( kw_only=True)  # Account 9
    constructed_cost:              Explicit        = dataclasses.field( kw_only=True)
    cost_of_electricity:           Explicit | None = dataclasses.field( kw_only=True)  # None when there is no cost of electricity
