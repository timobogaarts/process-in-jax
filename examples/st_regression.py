"""`st_regression`: the machine and the problem; its values are in `st_regression.json`."""

from pathlib import Path

from cottax.assemblies.jax import V, absolute
from processax.process import values
from processax.process.models import superconductors_data as superconductors
from processax.process.models.costs import blanket_coolant, safety_assurance
from processax.process.models.tfcoil import quench_helium
from processax.process.models.pfcoil import SPHERICAL_TOKAMAK_TOPOLOGY
from processax.process.graphs.total_process import override
from processax.process.graphs.machines.tokamak import SPHERICAL
from processax.process.graphs import build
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
    FusionGainQ,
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
scales = values.scales(Path(__file__).with_suffix(".scales.json"))

machine = override(
    SPHERICAL,
    {
        "tokamak.build.dr_tf_inboard_winding_pack": build.DrTfInboardFromWindingPack,
    },
)

equalities   = (Constraint1, Constraint2HeatedCoreRadiation, Constraint11)
inequalities = (Constraint9, Constraint16, Constraint5Greenwald, Constraint24ToroidalBeta, Constraint15, Constraint62, Constraint81, Constraint17Tokamak, Constraint56, Constraint33, Constraint31, Constraint32, Constraint67, Constraint30, Constraint46)
merit        = FusionGainQ  # the figure of merit, maximised

problem = absolute.optimise(
    design={
        V.physics.temp_plasma_electron_vol_avg_kev: (5.0, 25.0),
        V.physics.beta_total_vol_avg: (0.01, 1.0),
        V.physics.nd_plasma_electrons_vol_avg: (5e+19, 5e+20),
        V.physics.hfact: (0.8, 1.2),
        V.build.dr_cs: (0.03, 0.5),
        V.physics.q95: (3.0, 20.0),
        V.build.dr_bore: (0.1, 0.8),
        V.tfcoil.dr_tf_nose_case: (0.01, 0.5),
        V.build.dr_shld_inboard: (0.01, 1.0),
        V.physics.f_nd_alpha_thermal_electron: (0.001, 1.0),
        V.impurity_radiation.f_nd_impurity_electron_array[12]: (1e-08, 0.01),
        V.tfcoil.dr_tf_wp_with_insulation: (0.4, 0.8),
        V.physics.f_nd_plasma_pedestal_greenwald: (0.1, 1.0),
        V.physics.f_nd_plasma_separatrix_greenwald: (0.001, 0.1),
    },
    maximise=merit,
    subject_to=requirements(equalities, inequalities),
)
