"""Power subsystem namespace: thermal and electric flows, and cryogenics."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit


class Power(eqx.Module):
    """Thermal and electric power flows, cryogenics, and the plant's own consumption."""

    pf_coil_power: Explicit | None = dataclasses.field( kw_only=True)  # `Power.pfpwr`; tokamak only
    tf_power:      Explicit        = dataclasses.field( kw_only=True)  # TF power supplies: superconducting or resistive

    coolant_pump_powers:        Explicit        = dataclasses.field( kw_only=True)
    blanket_heat:               Explicit        = dataclasses.field( kw_only=True)  # by blanket coolant
    component_heat_deposited:   Explicit        = dataclasses.field( kw_only=True)
    shield_heat:                Explicit        = dataclasses.field( kw_only=True)  # by whether the primary circuit cools the shield
    primary_heat:               Explicit        = dataclasses.field( kw_only=True)  # by whether the conversion takes the divertor heat
    secondary_heat:             Explicit        = dataclasses.field( kw_only=True)
    delta_eta:                  Explicit        = dataclasses.field( kw_only=True)
    eta_turbine:                Explicit | None = dataclasses.field( kw_only=True)  # `.heat_transport.eta_turbine`; `None` when unused
    etath_liq:                  Explicit | None = dataclasses.field( kw_only=True)  # `.heat_transport.etath_liq`; the variant matches `eta_turbine`
    temp_turbine_coolant_in:    Explicit | None = dataclasses.field( kw_only=True)  # by thermal conversion and blanket coolant; `None` when it is an input
    p_fw_div_heat_deposited_mw: Explicit | None = dataclasses.field( kw_only=True)  # not owned under `MECHANICAL_WITH_PRESSURE_DROP` pumping
    p_fw_blkt_coolant_pump_mw:  Explicit | None = dataclasses.field( kw_only=True)  # `.primary_pumping.p_fw_blkt_coolant_pump_mw`; owned here for two pumping settings

    # The raw `Cryo` node is not registered; these three replace it.
    cryo_q_nuc:   Explicit | None = dataclasses.field( kw_only=True)  # `.fwbs.qnuc`; `None` when it is an input
    cryo_q_loads: Explicit | None = dataclasses.field( kw_only=True)  # `.power.qss`/`qac`/`qcl`/`qmisc`; `None` when `Power.cryo` is never called
    cryo_loads:   Explicit        = dataclasses.field( kw_only=True)  # cryogenic loads
    acpow:        Explicit        = dataclasses.field( kw_only=True)  # plant AC power: from the line, or through a motor-generator flywheel

    gross_electric_power:          Explicit = dataclasses.field( kw_only=True)  # gross electric power: single coolant or liquid breeder
    centrepost_coolant_pump_power: Explicit = dataclasses.field( kw_only=True)  # centrepost coolant pump power: absent or resistive
