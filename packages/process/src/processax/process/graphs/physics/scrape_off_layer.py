"""Scrape-off-layer power decay length and parallel flux nodes."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit, V

from processax.process.graphs.paths import physics
from processax.process.models.physics.scrape_off_layer import (
    calculate_eich2013_sol_power_decay_length,
    calculate_mast2014_sol_power_decay_length_1,
    calculate_mast2014_sol_power_decay_length_2_from_plasma_current,
    calculate_upstream_sol_outboard_parallel_area,
    outboard_sol_eich13_parallel_power_flux,
    outboard_sol_parallel_power_flux,
    outboard_sol_power_decay_length,
)

Eich2013SOLPowerDecayLength = physics.function(
    calculate_eich2013_sol_power_decay_length,
    "len_plasma_sol_eich13_power_decay",
    reads={"p_plasma_separatrix_mw": V.physics.p_plasma_separatrix_mw_raw},
)

Mast2014SOLPowerDecayLength1 = physics.function(
    calculate_mast2014_sol_power_decay_length_1,
    "len_plasma_sol_mast14_power_decay_1",
    reads={"p_plasma_separatrix_mw": V.physics.p_plasma_separatrix_mw_raw},
)

Mast2014SOLPowerDecayLength2 = physics.function(
    calculate_mast2014_sol_power_decay_length_2_from_plasma_current,
    "len_plasma_sol_mast14_power_decay_2",
)

OutboardSOLPowerDecayLengthEich2013 = physics.function(
    outboard_sol_power_decay_length,
    "len_sol_outboard_power_decay",
    reads={"len_plasma_sol_power_decay": V.physics.len_plasma_sol_eich13_power_decay},
)

OutboardSOLPowerDecayLengthMast2014_1 = physics.function(
    outboard_sol_power_decay_length,
    "len_sol_outboard_power_decay",
    reads={"len_plasma_sol_power_decay": V.physics.len_plasma_sol_mast14_power_decay_1},
)

OutboardSOLPowerDecayLengthMast2014_2 = physics.function(
    outboard_sol_power_decay_length,
    "len_sol_outboard_power_decay",
    reads={"len_plasma_sol_power_decay": V.physics.len_plasma_sol_mast14_power_decay_2},
)

UpstreamSOLOutboardParallelArea = physics.function(
    calculate_upstream_sol_outboard_parallel_area,
    "a_plasma_outboard_sol_parallel",
    reads={"len_plasma_sol_power_decay": V.physics.len_sol_outboard_power_decay},
)

UpstreamSOLOutboardEich13ParallelArea = physics.function(
    calculate_upstream_sol_outboard_parallel_area,
    "a_plasma_outboard_sol_eich13_parallel",
    reads={"len_plasma_sol_power_decay": V.physics.len_plasma_sol_eich13_power_decay},
)

OutboardSOLParallelPowerFlux = physics.function(
    outboard_sol_parallel_power_flux, "pflux_plasma_outboard_sol_parallel_mw"
)

OutboardSOLEich13ParallelPowerFlux = physics.function(
    outboard_sol_eich13_parallel_power_flux, "pflux_plasma_outboard_sol_eich13_parallel_mw"
)


class TokamakScrapeOffLayer(eqx.Module):
    """Tokamak scrape-off-layer slots."""

    eich2013_sol_power_decay_length:            Explicit        = dataclasses.field( kw_only=True)
    mast2014_sol_power_decay_length_1:          Explicit        = dataclasses.field( kw_only=True)
    mast2014_sol_power_decay_length_2:          Explicit        = dataclasses.field( kw_only=True)
    outboard_power_decay_length:                Explicit | None = dataclasses.field( kw_only=True)  # one of the `OutboardSOLPowerDecayLength*` nodes; `None` when input
    upstream_sol_outboard_parallel_area:        Explicit        = dataclasses.field( kw_only=True)
    upstream_sol_outboard_eich13_parallel_area: Explicit        = dataclasses.field( kw_only=True)
    outboard_sol_parallel_power_flux:           Explicit        = dataclasses.field( kw_only=True)
    outboard_sol_eich13_parallel_power_flux:    Explicit        = dataclasses.field( kw_only=True)
