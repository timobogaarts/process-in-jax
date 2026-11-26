"""`low_aspect_ratio_DEMO`: the machine and the problem; its values are in `low_aspect_ratio_DEMO.json`."""

from pathlib import Path

from cottax.assemblies.jax import V, absolute
from processax.process import values
from processax.process.models import superconductors_data as superconductors
from processax.process.models.costs import blanket_coolant, safety_assurance
from processax.process.models.tfcoil import quench_helium
from processax.process.models.pfcoil import REFERENCE_TOPOLOGY
from processax.process.graphs.total_process import override
from processax.process.graphs.machines.tokamak import TOKAMAK
from processax.process.graphs import availability, build, costs, pfcoil, physics, tfcoil
from processax.process.graphs.constraints import (
    Constraint1,
    Constraint11,
    Constraint13,
    Constraint15,
    Constraint16,
    Constraint24ThermalBeta,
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
    Constraint68FixedQ95,
    Constraint72Free,
    Constraint8,
    Constraint81,
    Constraint90BlanketCycles,
    PulseLength,
    requirements,
)


inputs = {  # the values the machine states as Python values, beside those of its `.json`
    V.pf_coil.topology:          REFERENCE_TOPOLOGY,  # the PF coil layout
    V.costs.safety_assurance:    safety_assurance.LEVEL_2,
    V.costs.blanket_coolant:     blanket_coolant.HELIUM,
    V.tfcoil.quench_helium:      quench_helium.AT_4P75K_150K,
    V.tfcoil.superconductor:     superconductors.WST_NB3SN,
    V.pf_coil.superconductor:    superconductors.OLD_LUBELL_NBTI,
    V.pf_coil.cs_superconductor: superconductors.WST_NB3SN,
}

state = values.stated(values.defaults(), Path(__file__).with_suffix(".json"), inputs)
scales = values.scales(Path(__file__).with_suffix(".scales.json"))

machine = override(
    TOKAMAK,
    {
        "costs.first_wall_cost": costs.costs.FirstWallCostFuel,
        "costs.blanket_cost": costs.costs.BlanketCostFuel,
        "costs.divertor_cost": costs.costs.DivertorCostFuel,
        "costs.power_injection_cost": costs.costs.PowerInjectionCostFuelLowerHybrid,
        "costs.cost_of_electricity": costs.costs.CostOfElectricityConventionalAspectRatioFuel,
        "tokamak.plasma_geom.shape": physics.plasma_geometry.CreateDataEuDemoXPointPlasmaShape,
        "tokamak.build.dr_tf_inboard_winding_pack": build.DrTfWpWithInsulationFromInboardBuild,
        "tokamak.cicc_superconducting_tf_coil.superconducting_tf_wp_geometry": tfcoil.superconducting.SuperconductingTfWpGeometryRectangular,
        "tokamak.cicc_superconducting_tf_coil.dx_tf_side_case": tfcoil.superconducting.DxTfSideCaseRectangular,
        "tokamak.cicc_superconducting_tf_coil.tf_stress": tfcoil.stress.TfStressPlaneStressBuckedCaseIntegerTurn,
        "tokamak.cicc_superconducting_tf_coil.tf_superconductor_temperature_margin": tfcoil.superconducting.WstNb3snTfSuperconductorTemperatureMargin,
        "tokamak.cicc_superconducting_tf_coil.cicc_turn_geometry": tfcoil.superconducting.CiccIntegerTurnGeometry,
        "tokamak.cicc_superconducting_tf_coil.cicc_superconductor_properties": tfcoil.superconducting.WstNb3snCiccSuperconductorProperties,
        "tokamak.cs_coil.critical_current": pfcoil.superconductor.CSCriticalCurrentDensitiesWstNb3Sn,
        "tokamak.cs_coil.temperature_margin": pfcoil.superconductor.CSTemperatureMarginWstNb3Sn,
        "availability.avail": availability.availability.AvailDisplacementsPerAtom,
    },
)

equalities   = (Constraint1, Constraint2HeatedCoreRadiation, Constraint11, Constraint30)
inequalities = (Constraint5Greenwald, Constraint8, Constraint13, Constraint15, Constraint16, Constraint24ThermalBeta, Constraint26, Constraint27, Constraint31, Constraint32, Constraint33, Constraint34, Constraint35, Constraint36, Constraint60, Constraint62, Constraint65, Constraint68FixedQ95, Constraint72Free, Constraint81, Constraint90BlanketCycles)
merit        = PulseLength  # the figure of merit, maximised

problem = absolute.optimise(
    design={
        V.physics.b_plasma_toroidal_on_axis: (0.01, 20.0),
        V.physics.rmajor: (8.0, 8.6),
        V.physics.temp_plasma_electron_vol_avg_kev: (5.0, 150.0),
        V.physics.beta_total_vol_avg: (0.001, 1.0),
        V.physics.nd_plasma_electrons_vol_avg: (2e+19, 1e+21),
        V.build.dr_tf_inboard: (0.3, 5.0),
        V.build.dr_cs: (0.1, 10.0),
        V.physics.q95: (3.6, 50.0),
        V.build.dr_bore: (0.1, 10.0),
        V.pf_coil.j_cs_flat_top_end: (100000.0, 100000000.0),
        V.pf_coil.f_j_cs_start_pulse_end_flat_top: (0.001, 1.0),
        V.physics.f_c_plasma_non_inductive: (0.001, 1.0),
        V.tfcoil.t_tf_superconductor_quench: (0.1, 100.0),
        V.tfcoil.dr_tf_nose_case: (0.05, 1.0),
        V.tfcoil.dx_tf_turn_steel: (0.008, 0.1),
        V.tfcoil.f_a_tf_turn_cable_copper: (0.5, 0.94),
        V.physics.f_nd_alpha_thermal_electron: (0.05, 0.15),
        V.pf_coil.f_a_cs_turn_steel: (0.001, 0.95),
        V.impurity_radiation.f_nd_impurity_electron_array[12]: (1e-08, 0.01),
    },
    maximise=merit,
    subject_to=requirements(equalities, inequalities),
)
