"""The vacuum subsystem's namespace."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit, Implicit


class Vacuum(eqx.Module):
    """Vacuum pumping and the duct sizing problem; the simple branch is unregistered."""

    # One occupant per dwell arm, and one per pump type.
    pumping_time:  Explicit = dataclasses.field( kw_only=True)
    duct_target:   Explicit = dataclasses.field( kw_only=True)
    duct_lengths:  Explicit = dataclasses.field( kw_only=True)
    duct_diameter: Implicit = dataclasses.field( kw_only=True)
    duct_shield:   Explicit = dataclasses.field( kw_only=True)
