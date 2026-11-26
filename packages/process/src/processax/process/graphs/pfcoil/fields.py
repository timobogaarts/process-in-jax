"""Poloidal fields of circular current loops, and PF and CS peak fields."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import pf_coil
from processax.process.models.pfcoil.fields import (
    calculate_coil_current_waveform,
    calculate_cs_peak_fields_reference_widths,
    calculate_pf_coil_peak_fields_no_central_solenoid,
    calculate_pf_coil_peak_fields_reference_arm,
)

# Peak field, with and without a central solenoid.
PFCoilPeakField = pf_coil.function(
    calculate_pf_coil_peak_fields_reference_arm,
    V.pf_coil.b_pf_coil_peak.pf,
    V.pf_coil.bpf2.pf,
)


PFCoilPeakFieldNoCentralSolenoid = pf_coil.function(
    calculate_pf_coil_peak_fields_no_central_solenoid,
    V.pf_coil.b_pf_coil_peak.pf,
    V.pf_coil.bpf2.pf,
)


# Current waveform: one node for either topology.
PFCoilCurrentWaveform = pf_coil.function(
    calculate_coil_current_waveform,
    "c_pf_cs_coils_peak_ma",
    "f_c_pf_cs_peak_time_array",
)


# CS peak field at flat-top end and pulse start.


CSCoilPeakField = pf_coil.function(
    calculate_cs_peak_fields_reference_widths,
    "b_cs_peak_flat_top_end",
    "b_cs_peak_pulse_start",
    "b_cs_self_outer_midplane",
    V.pf_coil.b_pf_coil_peak.cs,
    V.pf_coil.bpf2.cs,
)
