"""The devices: `StellaratorProcess` and `TokamakProcess`, one slot per subsystem."""

import dataclasses
import functools

import equinox as eqx

from processax.process.graphs.availability.namespace import Availability
from processax.process.graphs.buildings.namespace import Buildings
from processax.process.graphs.costs.namespace import Costs
from processax.process.graphs.initialisation import Initialisation
from processax.process.graphs.physics.namespace import Physics
from processax.process.graphs.power.namespace import Power
from processax.process.graphs.stellarator.namespace import Stellarator
from processax.process.graphs.tokamak.namespace import Tokamak
from processax.process.graphs.vacuum.namespace import Vacuum


class StellaratorProcess(eqx.Module):
    """One device, configured whole: every slot, and what fills it."""

    initialisation: Initialisation = dataclasses.field( kw_only=True)  # seed-written initial values
    costs:          Costs          = dataclasses.field( kw_only=True)  # cost model
    stellarator:    Stellarator    = dataclasses.field( kw_only=True)
    physics:        Physics        = dataclasses.field( kw_only=True)
    power:          Power          = dataclasses.field( kw_only=True)
    buildings:      Buildings      = dataclasses.field( kw_only=True)
    vacuum:         Vacuum         = dataclasses.field( kw_only=True)  # pumping model
    availability:   Availability   = dataclasses.field( kw_only=True)


class TokamakProcess(eqx.Module):
    """A conventional tokamak: the shared subsystems, and one empty device slot."""

    initialisation: Initialisation = dataclasses.field( kw_only=True)  # seed-written initial values
    costs:          Costs          = dataclasses.field( kw_only=True)  # cost model
    tokamak:        Tokamak        = dataclasses.field( kw_only=True)  # device-specific model
    physics:        Physics        = dataclasses.field( kw_only=True)  # shared plasma-physics core
    power:          Power          = dataclasses.field( kw_only=True)  # thermal and electric power flows
    buildings:      Buildings      = dataclasses.field( kw_only=True)
    vacuum:         Vacuum         = dataclasses.field( kw_only=True)
    availability:   Availability   = dataclasses.field( kw_only=True)  # plant availability


def override(machine, changes: dict):
    """`machine` with the slots at dotted paths (`"tokamak.build.tf_inner_bore"`) replaced; a `None` empties a slot."""
    paths = [path.split(".") for path in changes]
    where = lambda m: tuple(functools.reduce(getattr, path, m) for path in paths)  # noqa: E731
    return eqx.tree_at(where, machine, tuple(changes.values()), is_leaf=lambda x: x is None)
