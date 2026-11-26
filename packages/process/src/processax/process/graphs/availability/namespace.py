"""The availability subsystem's namespace."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit


class Availability(eqx.Module):
    """Plant availability and component lifetimes."""

    electric_production: Explicit = dataclasses.field(kw_only=True)  # net electric power over the pulse cycle

    avail:            Explicit        = dataclasses.field( kw_only=True)  # component lifetimes and pulse-cycle factors
    blanket_lifetime: Explicit | None = dataclasses.field( kw_only=True)  # the unadjusted blanket lifetime `avail_2` and `avail_st` read
    cp_lifetime:      Explicit | None = dataclasses.field( kw_only=True)  # the unadjusted centrepost lifetime, by TF conductor
    cplife_avail:     Explicit | None = dataclasses.field( kw_only=True)  # the availability-adjusted centrepost lifetime, or None
