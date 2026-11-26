"""Fusion reaction-rate and power nodes."""

from processax.process.graphs.paths import physics
from processax.process.models.physics.fusion_reactions import (
    fusion_rates_from_profiles,
    set_fusion_powers,
)


FusionRates = physics.function(
    fusion_rates_from_profiles,
    "pden_plasma_alpha_mw",
    "pden_non_alpha_charged_mw",
    "pden_plasma_neutron_mw",
    "fusden_plasma",
    "fusden_plasma_alpha",
    "proton_rate_density",
    "sigmav_dt_average",
    "dt_power_density_plasma",
    "dhe3_power_density",
    "dd_power_density",
    "f_dd_branching_trit",
    "fusrat_plasma_dt_profile",
    "fusrat_plasma_dhe3_profile",
    "fusrat_plasma_dd_helion_profile",
    "fusrat_plasma_dd_triton_profile",
)


SetFusionPowers = physics.function(
    set_fusion_powers,
    "pden_neutron_total_mw",
    "p_plasma_alpha_mw",
    "p_alpha_total_mw",
    "p_plasma_neutron_mw",
    "p_neutron_total_mw",
    "p_non_alpha_charged_mw",
    "pden_alpha_total_mw",
    "f_pden_alpha_electron_mw",
    "f_pden_alpha_ions_mw",
    "p_charged_particle_mw",
    "p_fusion_total_mw",
)
