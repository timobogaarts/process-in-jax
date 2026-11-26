"""Plasma internal-inductance and volt-second nodes."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit

from processax.process.graphs.paths import physics
from processax.process.models.physics.plasma_inductance import (
    calculate_volt_second_requirements,
    internal_inductance_norm_scalings,
    internal_inductance_norm_wesson,
)


PlasmaInternalInductanceScalings = physics.function(
    internal_inductance_norm_scalings,
    "ind_plasma_internal_norm_wesson",
    "ind_plasma_internal_norm_menard",
    "ind_plasma_internal_norm_iter_3",
)


PlasmaInternalInductanceNormWesson = physics.function(
    internal_inductance_norm_wesson, "ind_plasma_internal_norm"
)


PlasmaVoltSecondRequirements = physics.function(
    calculate_volt_second_requirements,
    "vs_plasma_internal",
    "ind_plasma",
    "vs_plasma_burn_required",
    "vs_plasma_ramp_required",
    "vs_plasma_ind_ramp",
    "vs_plasma_res_ramp",
    "vs_plasma_total_required",
    "v_plasma_loop_burn",
)


class TokamakPlasmaInductance(eqx.Module):
    """Tokamak plasma inductance slots."""

    scalings:                 Explicit        = dataclasses.field( kw_only=True)
    internal_inductance_norm: Explicit | None = dataclasses.field( kw_only=True)  # `None` when the machine states `ind_plasma_internal_norm`
    volt_seconds:             Explicit        = dataclasses.field( kw_only=True)
