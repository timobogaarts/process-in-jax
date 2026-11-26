"""Stellarator heating nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    current_drive,
)
from processax.process.models.stellarator.heating import (
    calculate_beam_current,
    calculate_ecrh_heating,
    calculate_fusion_gain,
    calculate_injected_power_total,
    calculate_lowhyb_heating,
)

EcrhHeating = current_drive.function(
    calculate_ecrh_heating,
    "p_hcd_ecrh_injected_total_mw",
    "p_hcd_injected_ions_mw",
    "p_hcd_injected_electrons_mw",
    "eta_hcd_primary_injector_wall_plug",
    V.heat_transport.p_hcd_electric_total_mw,
)


LowhybHeating = current_drive.function(
    calculate_lowhyb_heating,
    "p_hcd_lowhyb_injected_total_mw",
    "p_hcd_injected_ions_mw",
    "p_hcd_injected_electrons_mw",
    "eta_hcd_primary_injector_wall_plug",
    V.heat_transport.p_hcd_electric_total_mw,
)


InjectedPowerTotal = current_drive.function(
    calculate_injected_power_total, "p_hcd_injected_total_mw"
)


BeamCurrent = current_drive.function(calculate_beam_current, "c_beam_total")


FusionGain = current_drive.function(
    calculate_fusion_gain,
    "big_q_plasma",
)
