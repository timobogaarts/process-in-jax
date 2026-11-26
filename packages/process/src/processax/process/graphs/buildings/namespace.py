"""The buildings subsystem's namespace."""

import dataclasses

import equinox as eqx
from cottax.assemblies.jax import Explicit

from processax.process.graphs.buildings.buildings import BldgsSizes


class Buildings(eqx.Module):
    """Plant buildings."""

    sizing:           Explicit | BldgsSizes = dataclasses.field( kw_only=True)  # `Bldgs`, or `BldgsSizes` by the HCD method
    tf_inboard:       Explicit              = dataclasses.field( kw_only=True)  # the TF inboard part the hot cell stores: per TF conductor
    tf_coil_envelope: Explicit              = dataclasses.field( kw_only=True)  # feeds both sizing nodes
