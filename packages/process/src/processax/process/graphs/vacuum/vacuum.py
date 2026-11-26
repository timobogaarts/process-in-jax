"""Vacuum pumping and duct sizing nodes."""

import cottax.assemblies.jax as cx
import numpy as np
from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    blanket,
    vacuum,
)
from processax.process.models.vacuum.vacuum import (
    PUMPS_PER_UNIT_CRYOPUMP,
    PUMPS_PER_UNIT_TURBOMOLECULAR,
    SP_COMPOUND_CRYOPUMP,
    SP_TURBOMOLECULAR,
    calculate_duct_lengths,
    calculate_duct_shield,
    calculate_duct_target,
    calculate_vacuum_pumping_simple,
    calculate_vacuum_vessel_outputs,
    calculate_vacuum_vessel_outputs_double_null,
    calculate_vacuum_vessel_outputs_dshaped_double_null,
    duct_diameter_residual,
    pumping_time_dwell,
    pumping_time_dwell_and_precharge,
    pumping_time_precharge,
)


VacuumPumpingSimple = vacuum.function(
    calculate_vacuum_pumping_simple,
    "n_iter_vacuum_pumps",
)


# When the pumps pump.


PumpingTimeDwell = vacuum.function(pumping_time_dwell, "tpump")


PumpingTimePrecharge = vacuum.function(pumping_time_precharge, "tpump")


PumpingTimeDwellAndPrecharge = vacuum.function(pumping_time_dwell_and_precharge, "tpump")


# The duct's sizing: what it must conduct is computed, its diameter is solved, and its shield follows from that.


DuctLengths = vacuum.function(calculate_duct_lengths, "l1", "l2", "l3")


_DUCT_TARGET_OUTPUTS = ("n_vac_pumps_high", "n_vv_vacuum_ducts", "xmult_i", "ceff_i", cx.start(V.vacuum.dia_vv_vacuum_ducts))


DuctTargetTurbomolecular = vacuum.function(calculate_duct_target, *_DUCT_TARGET_OUTPUTS, reads={"sp": np.asarray(SP_TURBOMOLECULAR), "pumps_per_unit": PUMPS_PER_UNIT_TURBOMOLECULAR})


DuctTargetCryopump = vacuum.function(calculate_duct_target, *_DUCT_TARGET_OUTPUTS, reads={"sp": np.asarray(SP_COMPOUND_CRYOPUMP), "pumps_per_unit": PUMPS_PER_UNIT_CRYOPUMP})


DuctDiameterRootFind = vacuum.residual(
    duct_diameter_residual, "dia_vv_vacuum_ducts", reads={"diameter": "dia_vv_vacuum_ducts"}
)


DuctShield = vacuum.function(calculate_duct_shield, "dlscal", "m_vv_vacuum_duct_shield")


# Vacuum vessel shape, by divertor count and the D-shaped arm.


VacuumVesselEllipticalSingleNull = blanket.function(
    calculate_vacuum_vessel_outputs,
    "dz_vv_half",
    "vol_vv_inboard",
    "vol_vv_outboard",
    V.fwbs.vol_vv,
    V.fwbs.m_vv,
)


VacuumVesselEllipticalDoubleNull = blanket.function(
    calculate_vacuum_vessel_outputs_double_null,
    "dz_vv_half",
    "vol_vv_inboard",
    "vol_vv_outboard",
    V.fwbs.vol_vv,
    V.fwbs.m_vv,
)


VacuumVesselDShapedDoubleNull = blanket.function(
    calculate_vacuum_vessel_outputs_dshaped_double_null,
    "dz_vv_half",
    "vol_vv_inboard",
    "vol_vv_outboard",
    V.fwbs.vol_vv,
    V.fwbs.m_vv,
)
