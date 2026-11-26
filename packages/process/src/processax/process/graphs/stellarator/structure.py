"""Stellarator structure nodes."""

from processax.process.graphs.paths import (
    structure,
)
from processax.process.models.stellarator.structure import (
    calculate_structure_masses,
)

StructureMasses = structure.function(
    calculate_structure_masses,
    "aintmass",
    "clgsmass",
    "coldmass",
)
