"""`spherical_tokamak_eval`: the machine and the problem; its values are in `spherical_tokamak_eval.json`."""

from pathlib import Path

from cottax.assemblies.jax import V, absolute
from processax.process import values
from processax.process.models import superconductors_data as superconductors
from processax.process.models.costs import blanket_coolant, safety_assurance
from processax.process.models.tfcoil import quench_helium
from processax.process.models.pfcoil import SPHERICAL_TOKAMAK_TOPOLOGY
from processax.process.graphs.machines.tokamak import SPHERICAL
from processax.process.graphs.constraints import (
    Constraint1,
    Constraint11,
    Constraint15,
    Constraint16,
    Constraint17Tokamak,
    Constraint24ToroidalBeta,
    Constraint2HeatedCoreRadiation,
    Constraint30,
    Constraint31,
    Constraint32,
    Constraint33,
    Constraint46,
    Constraint56,
    Constraint5Greenwald,
    Constraint62,
    Constraint67,
    Constraint81,
    Constraint9,
    requirements,
)


inputs = {  # the values the machine states as Python values, beside those of its `.json`
    V.pf_coil.topology:          SPHERICAL_TOKAMAK_TOPOLOGY,  # the PF coil layout
    V.costs.safety_assurance:    safety_assurance.LEVEL_2,
    V.costs.blanket_coolant:     blanket_coolant.HELIUM,
    V.tfcoil.quench_helium:      quench_helium.AT_20K_150K,
    V.tfcoil.superconductor:     superconductors.HAZELTON_ZHAI_REBCO,
    V.pf_coil.superconductor:    superconductors.HAZELTON_ZHAI_REBCO,
}

state = values.stated(values.defaults(), Path(__file__).with_suffix(".json"), inputs)

machine = SPHERICAL

equalities   = (Constraint1, Constraint2HeatedCoreRadiation, Constraint11)
inequalities = (Constraint9, Constraint5Greenwald, Constraint24ToroidalBeta, Constraint15, Constraint62, Constraint81, Constraint17Tokamak, Constraint56, Constraint33, Constraint31, Constraint32, Constraint67, Constraint30, Constraint46, Constraint16)  # evaluated at the answer, not held

problem = absolute.satisfy(
    design=(V.physics.temp_plasma_electron_vol_avg_kev, V.physics.nd_plasma_electrons_vol_avg, V.build.dr_bore),
    subject_to=requirements(equalities),
)
