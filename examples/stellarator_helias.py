"""`stellarator_helias`: the machine and the problem; its values are in `stellarator_helias.json`."""

from pathlib import Path

from cottax.assemblies.jax import V, absolute
from processax.process import values
from processax.process.models import superconductors_data as superconductors
from processax.process.models.costs import blanket_coolant, safety_assurance
from processax.process.graphs.total_process import override
from processax.process.graphs.machines.stellarator import STELLARATOR
from processax.process.graphs.constraints import (
    Constraint16,
    Constraint17Stellarator,
    Constraint18,
    Constraint24TotalBeta,
    Constraint2IgnitedCoreRadiation,
    Constraint32,
    Constraint34,
    Constraint35,
    Constraint62,
    Constraint65,
    Constraint67,
    Constraint8,
    Constraint82,
    Constraint83,
    CostOfElectricity,
    requirements,
)
from processax.process.graphs import stellarator


inputs = {  # the values the machine states as Python values, beside those of its `.json`
    V.costs.safety_assurance: safety_assurance.LEVEL_2,
    V.costs.blanket_coolant:  blanket_coolant.HELIUM,
    V.tfcoil.superconductor:  superconductors.ITER_NB3SN,
}

state = values.stated(values.defaults(), Path(__file__).with_suffix(".json"), inputs)
scales = values.scales(Path(__file__).with_suffix(".scales.json"))

machine = override(
    STELLARATOR,
    {
        "stellarator.fwbs.blanket_shield_power": stellarator.stellarator_fwbs_s2.DetailedPowerflowBlanketShieldPower,
    },
)

equalities   = (Constraint2IgnitedCoreRadiation, Constraint16)
inequalities = (Constraint24TotalBeta, Constraint8, Constraint17Stellarator, Constraint18, Constraint67, Constraint82, Constraint83, Constraint62, Constraint32, Constraint34, Constraint35, Constraint65)
merit        = CostOfElectricity  # the figure of merit, minimised

problem = absolute.optimise(
    design={
        V.physics.b_plasma_toroidal_on_axis: (4.0, 10.0),
        V.physics.rmajor: (10.0, 30.0),
        V.physics.temp_plasma_electron_vol_avg_kev: (3.0, 15.0),
        V.physics.nd_plasma_electrons_vol_avg: (3e+19, 3e+20),
        V.physics.hfact: (0.1, 1.2),
        V.tfcoil.t_tf_superconductor_quench: (1.0, 50.0),
        V.tfcoil.f_a_tf_turn_cable_copper: (0.3, 0.9),
        V.physics.f_nd_alpha_thermal_electron: (0.0001, 0.4),
    },
    minimise=merit,
    subject_to=requirements(equalities, inequalities),
)
