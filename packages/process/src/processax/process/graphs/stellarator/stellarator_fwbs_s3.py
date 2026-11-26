"""Stellarator first-wall and blanket S3 nodes: divertor plate mass."""

from processax.process.graphs.paths import (
    divertor,
)
from processax.process.models.stellarator.stellarator_fwbs_s3 import (
    calculate_divertor_plate_mass,
)

DivertorPlateMass = divertor.function(calculate_divertor_plate_mass, "m_div_plate")
