"""The superconductors, each the value a coil states at `.tfcoil.superconductor`, `.pf_coil.superconductor` or
`.pf_coil.cs_superconductor`: one per critical-surface model, named as `SuperconductorModel` names it. The density and unit cost
are PROCESS's (`dcond`, `ucsc`); the axial modulus is the material's."""

import numpy as np

from processax.process.models.stellarator.coils.superconductors import SuperconductorMaterial, SuperconductorModel
from processax.schema import Superconductor

YOUNGS_MODULUS_AXIAL = {  # Pa, by material
    SuperconductorMaterial.NB3SN:  32e9,
    SuperconductorMaterial.BI2212: 80e9,
    SuperconductorMaterial.NBTI:   6.8e9,
    SuperconductorMaterial.REBCO:  145e9,
}

DENSITY   = (6080.0, 6080.0, 6070.0, 6080.0, 6080.0, 8500.0, 6070.0, 8500.0, 8500.0)  # kg/m^3, by model (`dcond`)
UNIT_COST = (600.0, 600.0, 300.0, 600.0, 600.0, 600.0, 300.0, 1200.0, 1200.0)         # USD/kg, by model (`ucsc`)


def _superconductor(model: SuperconductorModel) -> Superconductor:
    return Superconductor(
        den_superconductor=np.asarray(DENSITY[model - 1]),
        ucsc_superconductor=np.asarray(UNIT_COST[model - 1]),
        eyoung_superconductor_axial=np.asarray(YOUNGS_MODULUS_AXIAL[model.material]),
    )


ITER_NB3SN          = _superconductor(SuperconductorModel.ITER_NB3SN)
BI2212              = _superconductor(SuperconductorModel.BI2212)
OLD_LUBELL_NBTI     = _superconductor(SuperconductorModel.OLD_LUBELL_NBTI)
USER_DEFINED_NB3SN  = _superconductor(SuperconductorModel.USER_DEFINED_NB3SN)
WST_NB3SN           = _superconductor(SuperconductorModel.WST_NB3SN)
CROCO_REBCO         = _superconductor(SuperconductorModel.CROCO_REBCO)
DURHAM_NBTI         = _superconductor(SuperconductorModel.DURHAM_NBTI)
DURHAM_REBCO        = _superconductor(SuperconductorModel.DURHAM_REBCO)
HAZELTON_ZHAI_REBCO = _superconductor(SuperconductorModel.HAZELTON_ZHAI_REBCO)

__all__ = [model.name for model in SuperconductorModel]
