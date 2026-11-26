"""`large_tokamak_eval`: the machine and the problem; its values are in `large_tokamak_eval.json`."""

from pathlib import Path

from cottax.assemblies.jax import V, absolute
from processax.process import values
from processax.process.models import superconductors_data as superconductors
from processax.process.models.costs import blanket_coolant, safety_assurance
from processax.process.models.tfcoil import quench_helium
from processax.process.models.pfcoil import REFERENCE_TOPOLOGY
from processax.process.graphs.total_process import override
from processax.process.graphs.machines.tokamak import TOKAMAK
from processax.process.graphs import build, physics
from processax.process.graphs.constraints import (
    Constraint1,
    Constraint13,
    Constraint15,
    Constraint16,
    Constraint24ThermalBeta,
    Constraint25,
    Constraint26,
    Constraint27,
    Constraint2HeatedCoreRadiation,
    Constraint30,
    Constraint31,
    Constraint32,
    Constraint33,
    Constraint34,
    Constraint35,
    Constraint36,
    Constraint5Greenwald,
    Constraint60,
    Constraint62,
    Constraint65,
    Constraint68ComputedQ95,
    Constraint72Free,
    Constraint8,
    Constraint81,
    Constraint9,
    requirements,
)


inputs = {  # the values the machine states as Python values, beside those of its `.json`
    V.pf_coil.topology:          REFERENCE_TOPOLOGY,  # the PF coil layout
    V.costs.safety_assurance:    safety_assurance.LEVEL_4,
    V.costs.blanket_coolant:     blanket_coolant.HELIUM,
    V.tfcoil.quench_helium:      quench_helium.AT_4P75K_150K,
    V.tfcoil.superconductor:     superconductors.ITER_NB3SN,
    V.pf_coil.superconductor:    superconductors.OLD_LUBELL_NBTI,
    V.pf_coil.cs_superconductor: superconductors.ITER_NB3SN,
}

state = values.stated(values.defaults(), Path(__file__).with_suffix(".json"), inputs)

machine = override(
    TOKAMAK,
    {
        "tokamak.plasma_inductance.internal_inductance_norm": physics.plasma_inductance.PlasmaInternalInductanceNormWesson,
        "tokamak.plasma_current.current_profile_index": physics.plasma_current.WessonCurrentProfileIndex,
        "tokamak.build.dr_tf_inboard_winding_pack": build.DrTfWpWithInsulationFromInboardBuild,
    },
)

equalities   = (Constraint1, Constraint2HeatedCoreRadiation)
inequalities = (Constraint5Greenwald, Constraint8, Constraint9, Constraint13, Constraint15, Constraint30, Constraint16, Constraint24ThermalBeta, Constraint25, Constraint26, Constraint27, Constraint33, Constraint34, Constraint35, Constraint36, Constraint60, Constraint62, Constraint65, Constraint72Free, Constraint81, Constraint68ComputedQ95, Constraint31, Constraint32)  # evaluated at the answer, not held

problem = absolute.satisfy(
    design=(V.physics.temp_plasma_electron_vol_avg_kev, V.physics.nd_plasma_electrons_vol_avg),
    subject_to=requirements(equalities),
)
