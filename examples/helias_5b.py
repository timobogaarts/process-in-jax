"""`helias_5b`: the machine and the problem; its values are in `helias_5b.json`."""

from pathlib import Path

from cottax.assemblies.jax import V, absolute
from processax.process import values
from processax.process.models import superconductors_data as superconductors
from processax.process.models.costs import blanket_coolant, safety_assurance
from processax.process.graphs.machines.stellarator import STELLARATOR
from processax.process.graphs.constraints import (
    CapitalCostReactor,
    Constraint16,
    Constraint24TotalBeta,
    Constraint2IgnitedCoreRadiation,
    Constraint84,
    requirements,
)


inputs = {  # the values the machine states as Python values, beside those of its `.json`
    V.costs.safety_assurance: safety_assurance.LEVEL_2,
    V.costs.blanket_coolant:  blanket_coolant.HELIUM,
    V.tfcoil.superconductor:  superconductors.ITER_NB3SN,
}

state = values.stated(values.defaults(), Path(__file__).with_suffix(".json"), inputs)
scales = values.scales(Path(__file__).with_suffix(".scales.json"))

machine = STELLARATOR

equalities   = (Constraint2IgnitedCoreRadiation, Constraint16)
inequalities = (Constraint84, Constraint24TotalBeta)
merit        = CapitalCostReactor  # the figure of merit, minimised

problem = absolute.optimise(
    design={
        V.physics.temp_plasma_electron_vol_avg_kev: (4.0, 25.0),
        V.physics.nd_plasma_electrons_vol_avg: (3.005e+19, 5.005e+20),
        V.physics.hfact: (0.1, 2.0),
    },
    minimise=merit,
    subject_to=requirements(equalities, inequalities),
)
