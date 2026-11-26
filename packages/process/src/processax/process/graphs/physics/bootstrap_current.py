"""Tokamak bootstrap-current and current-fraction nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import current_drive, physics
from processax.process.models.physics.bootstrap_current import (
    calculate_plasma_current_fractions,
    diamagnetic_fraction_scene,
    ps_fraction_scene,
    sauter_bootstrap_current_fraction,
)


# Bootstrap current fraction: Sauter.
SauterBootstrapCurrentFraction = physics.function(
    sauter_bootstrap_current_fraction,
    V.current_drive.f_c_plasma_bootstrap_sauter,
    "j_plasma_bootstrap_sauter_profile",
    V.current_drive.f_c_plasma_bootstrap,
)


# Diamagnetic current fraction (SCENE fit): a machine without the node states it.
SceneDiamagneticCurrent = current_drive.function(
    diamagnetic_fraction_scene,
    "f_c_plasma_diamagnetic",
    reads={"beta": V.physics.beta_total_vol_avg},
)


# Pfirsch-Schluter current fraction (SCENE fit): a machine without the node states it.
ScenePfirschSchluterCurrent = current_drive.function(
    ps_fraction_scene,
    "f_c_plasma_pfirsch_schluter",
    reads={
        "beta": V.physics.beta_total_vol_avg,
    },
)


PlasmaCurrentFractions = current_drive.function(
    calculate_plasma_current_fractions,
    "f_c_plasma_internal",
    V.physics.f_c_plasma_auxiliary,
    V.physics.f_c_plasma_inductive,
)
