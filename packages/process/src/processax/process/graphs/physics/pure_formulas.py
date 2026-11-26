"""Pure physics formula nodes: equilibration, auxiliary quantities, heating, energy, beta."""

from processax.process.graphs.paths import physics
from processax.process.models.physics.pure_formulas import (
    calaculate_stored_thermal_energy,
    calculate_total_plasma_heating_power,
    fast_alpha_beta,
    fast_alpha_fraction_iter_physics_rules,
    fast_alpha_fraction_ward,
    phyaux,
    rether,
)


IonElectronEquilibration = physics.function(
    rether,
    "pden_ion_electron_equilibration_mw",
    reads={"te": "temp_plasma_electron_vol_avg_kev"},
)


AuxiliaryPhysicsQuantities = physics.function(
    phyaux,
    "burnup",
    "figmer",
    "fusrat",
    "molflow_plasma_fuelling_required",
    "rndfuel",
    "t_alpha_confinement",
    "f_t_alpha_energy_confinement",
    reads={"sbar": 1.0},
)


TotalPlasmaHeatingPower = physics.function(
    calculate_total_plasma_heating_power,
    "p_plasma_heating_total_mw",
)


ElectronThermalEnergy = physics.function(
    calaculate_stored_thermal_energy,
    "eden_plasma_electrons_thermal_vol_avg",
    "e_plasma_electrons_thermal",
    reads={
        "nd_plasma_vol_avg": "nd_plasma_electrons_vol_avg",
        "temp_plasma_density_weighted_vol_avg_kev": "temp_plasma_electron_density_weighted_kev",
    },
)


IonThermalEnergy = physics.function(
    calaculate_stored_thermal_energy,
    "eden_plasma_ions_thermal_vol_avg",
    "e_plasma_ions_thermal",
    reads={
        "nd_plasma_vol_avg": "nd_plasma_ions_total_vol_avg",
        "temp_plasma_density_weighted_vol_avg_kev": "temp_plasma_ion_density_weighted_kev",
    },
)


# The fast-alpha pressure fraction: ITER physics rules or Ward.
FastAlphaFractionIterPhysicsRules = physics.function(fast_alpha_fraction_iter_physics_rules, "f_beta_fast_alpha_thermal")
FastAlphaFractionWard             = physics.function(fast_alpha_fraction_ward,               "f_beta_fast_alpha_thermal")


FastAlphaBeta = physics.function(
    fast_alpha_beta,
    "beta_fast_alpha",
    reads={"b_plasma_poloidal_average": "b_plasma_surface_poloidal_average"},
)
