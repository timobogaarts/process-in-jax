"""What current each PF coil group carries, at each of the three time points."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import pf_coil
from processax.process.models.pfcoil.currents import (
    calculate_cs_flux_swing_for_topology,
    calculate_equilibrium_currents,
    calculate_j_cs_pulse_start,
    calculate_plasma_initiation_currents,
    calculate_plasma_initiation_currents_no_central_solenoid,
    calculate_time_point_currents_for_topology,
    calculate_time_point_currents_no_central_solenoid_for_topology,
)

CSCurrentDensityPulseStart = pf_coil.function(
    calculate_j_cs_pulse_start, "j_cs_pulse_start"
)


# Initiation currents, with and without a central solenoid.
PFCoilInitiationCurrents = pf_coil.function(
    calculate_plasma_initiation_currents,
    "ssq0",
    "ccl0",
)


PFCoilInitiationCurrentsNoCentralSolenoid = pf_coil.function(
    calculate_plasma_initiation_currents_no_central_solenoid,
    "ssq0",
    "ccl0",
)


# Equilibrium currents: one node for either topology.
PFCoilEquilibriumCurrents = pf_coil.function(
    calculate_equilibrium_currents,
    "ccls",
    V.physics.b_plasma_vertical_required,
)


CSFluxSwing = pf_coil.function(
    calculate_cs_flux_swing_for_topology,
    "f_j_cs_start_end_flat_top",
)


# Time-point currents, with and without a central solenoid.
PFCoilTimePointCurrents = pf_coil.function(
    calculate_time_point_currents_for_topology,
    "c_pf_cs_coil_pulse_start_ma",
    "c_pf_cs_coil_flat_top_ma",
    "c_pf_cs_coil_pulse_end_ma",
    "ccl0_ma",
    "ccls_ma",
)


PFCoilTimePointCurrentsNoCentralSolenoid = pf_coil.function(
    calculate_time_point_currents_no_central_solenoid_for_topology,
    "c_pf_cs_coil_pulse_start_ma",
    "c_pf_cs_coil_flat_top_ma",
    "c_pf_cs_coil_pulse_end_ma",
    "ccl0_ma",
    "ccls_ma",
    "f_j_cs_start_end_flat_top",
)
