"""Central-solenoid fatigue cycle count node."""

import jax.numpy as jnp

from processax.process.graphs.paths import cs_fatigue
from processax.process.models.cs_fatigue import (
    calculate_n_cycle,
)


def calculate_cs_fatigue_n_cycle_gated(
    f_c_plasma_inductive,
    stress_hoop_cs_inner,
    residual_sig_hoop,
    t_crack_vertical,
    dz_cs_turn_conduit,
    dr_cs_turn_conduit,
    paris_coefficient,
    paris_power_law,
    walker_coefficient,
    sf_vertical_crack,
    sf_radial_crack,
    fracture_toughness,
    sf_fast_fracture,
):
    """Zero cycles without plasma inductive flux, else `calculate_n_cycle`."""
    return jnp.where(
        f_c_plasma_inductive > 0.0,
        calculate_n_cycle(
            stress_hoop_cs_inner,
            residual_sig_hoop,
            t_crack_vertical,
            dz_cs_turn_conduit,
            dr_cs_turn_conduit,
            paris_coefficient,
            paris_power_law,
            walker_coefficient,
            sf_vertical_crack,
            sf_radial_crack,
            fracture_toughness,
            sf_fast_fracture,
        ),
        0.0,
    )


CsFatigue = cs_fatigue.function(
    calculate_cs_fatigue_n_cycle_gated,
    "n_cycle",
)
