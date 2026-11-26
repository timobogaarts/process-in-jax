"""Energy confinement time and power-loss nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import physics
from processax.process.models.physics.confinement_time import (
    calculate_double_and_triple_product,
    calculate_iter_physics_basis_elongation,
    confinement_from_scaling,
    confinement_scaling_inputs,
    hstar_core_radiation,
    hstar_full_radiation,
    hstar_no_radiation,
    iss04_stellarator_confinement_time,
    iter_ipb98y2_confinement_time,
    plasma_power_loss_mw_core_radiation,
    plasma_power_loss_mw_full_radiation,
    plasma_power_loss_mw_ignited_core_radiation,
    plasma_power_loss_mw_ignited_full_radiation,
    plasma_power_loss_mw_ignited_no_radiation,
    plasma_power_loss_mw_no_radiation,
)


IterPhysicsBasisElongation = physics.function(
    calculate_iter_physics_basis_elongation, "kappa_ipb"
)


# Unit conversions for the scaling laws.
ConfinementScalingInputs = physics.function(
    confinement_scaling_inputs, "nd_plasma_electron_line_19", "cur_plasma_ma"
)


# Power lost from the plasma, by ignition state and radiation model.


PlasmaPowerLossIgnitedFullRadiation    = physics.function(plasma_power_loss_mw_ignited_full_radiation, "p_plasma_loss_mw")
PlasmaPowerLossIgnitedCoreRadiation    = physics.function(plasma_power_loss_mw_ignited_core_radiation, "p_plasma_loss_mw")
PlasmaPowerLossIgnitedNoRadiation      = physics.function(plasma_power_loss_mw_ignited_no_radiation, "p_plasma_loss_mw")
PlasmaPowerLossNonIgnitedFullRadiation = physics.function(plasma_power_loss_mw_full_radiation, "p_plasma_loss_mw")
PlasmaPowerLossNonIgnitedCoreRadiation = physics.function(plasma_power_loss_mw_core_radiation, "p_plasma_loss_mw")
PlasmaPowerLossNonIgnitedNoRadiation   = physics.function(plasma_power_loss_mw_no_radiation, "p_plasma_loss_mw")


# Energy confinement time, one node per scaling law.


Iss04ConfinementTime = physics.function(
    iss04_stellarator_confinement_time,
    "t_electron_confinement",
)


IterIpb98y2ConfinementTime = physics.function(
    iter_ipb98y2_confinement_time,
    "t_electron_confinement",
    reads={
        "afuel": V.physics.m_fuel_amu,
    },
)


# Everything downstream of the chosen confinement law.


ConfinementTail = physics.function(
    confinement_from_scaling,
    "pden_electron_transport_loss_mw",
    "pden_ion_transport_loss_mw",
    "t_electron_energy_confinement",
    "t_ion_energy_confinement",
    "t_energy_confinement",
    "t_energy_confinement_beta",
)

# H-factor radiation correction, by radiation loss model.
HstarFullRadiation = physics.function(hstar_full_radiation, "hstar")
HstarCoreRadiation = physics.function(hstar_core_radiation, "hstar")
HstarNoRadiation   = physics.function(hstar_no_radiation, "hstar")


DoubleAndTripleProduct = physics.function(
    calculate_double_and_triple_product,
    "ntau",
    "nTtau",
    reads={"temp_plasma_electrons_vol_avg_kev": "temp_plasma_electron_vol_avg_kev"},
)
