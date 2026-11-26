"""The PF coil system's two namespaces: `.tokamak.cs_coil` and `.tokamak.pf_coil`."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit

from processax.process.graphs.pfcoil.superconductor import (
    CSTemperatureMargin,
)


class CSCoil(eqx.Module):
    """The central solenoid: seven slots."""

    geometry:                    Explicit            = dataclasses.field( kw_only=True)  # CS cross-section and scaling filaments
    turn_geometry:               Explicit            = dataclasses.field( kw_only=True)  # CS turn geometry and conduit
    current_density_pulse_start: Explicit            = dataclasses.field( kw_only=True)  # CS current density at pulse start
    flux_swing:                  Explicit            = dataclasses.field( kw_only=True)  # CS flux-swing balance
    peak_field:                  Explicit            = dataclasses.field( kw_only=True)  # CS peak field at flat-top end and pulse start
    critical_current:            Explicit            = dataclasses.field( kw_only=True)  # CS critical current
    temperature_margin:          CSTemperatureMargin = dataclasses.field( kw_only=True)  # CS temperature margin
    stresses:                    Explicit            = dataclasses.field( kw_only=True)  # CS hoop, axial and radial stresses


class PFCoil(eqx.Module):
    """The PF coil set, with the inductance and volt-second accounting."""

    placement:               Explicit = dataclasses.field( kw_only=True)  # `(r, z)` positions of the four PF groups
    positions:               Explicit = dataclasses.field( kw_only=True)  # group positions, flattened per coil
    initiation_currents:     Explicit = dataclasses.field( kw_only=True)  # plasma-initiation currents
    equilibrium_currents:    Explicit = dataclasses.field( kw_only=True)  # equilibrium currents and required vertical field
    time_point_currents:     Explicit = dataclasses.field( kw_only=True)  # per-coil currents at the pulse time points
    waveform:                Explicit = dataclasses.field( kw_only=True)  # peak currents and waveform fraction array
    peak_field:              Explicit = dataclasses.field( kw_only=True)  # peak field at each PF coil
    sizes:                   Explicit = dataclasses.field( kw_only=True)  # coil cross-sections, turns and extents
    masses:                  Explicit = dataclasses.field( kw_only=True)  # conductor and structure masses
    strand_critical_current: Explicit = dataclasses.field( kw_only=True)  # PF strand critical current density, last coil
    inductance:              Explicit = dataclasses.field( kw_only=True)  # mutual-inductance matrix
    turn_currents:           Explicit = dataclasses.field( kw_only=True)  # per-turn circuit currents
    volt_seconds:            Explicit = dataclasses.field( kw_only=True)  # volt-seconds
