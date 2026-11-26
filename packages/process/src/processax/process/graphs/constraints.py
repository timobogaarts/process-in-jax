"""Constraint and figure-of-merit declarations: each parameter is read where `graphs/paths.py` resolves its name."""

from cottax.assemblies.jax import Eq, Le, absolute

from processax.process.models import constraints as C
from processax.process.models import objectives as O
from processax.process.graphs.paths import constraints as CONSTRAINTS
from processax.process.graphs.paths import numerics as NUMERICS
from processax.process.graphs.paths import place_of

MERIT = NUMERICS.place("merit")


def constraint_places(cid: int) -> tuple:
    """Constraint `cid`'s four values, in the function's order: the residual,
        the normalised residual (the one held), the value and the bound. Placed, not resolved: `c24` is also a cost of `.costs`."""
    return tuple(
        place_of(("constraints",), f"c{cid}{suffix}")
        for suffix in ("_residual", "", "_value", "_bound")
    )


def held(constraint):
    """The value a constraint declaration's requirement holds: its normalised
    residual."""
    return constraint.function_outputs[1]


def requirements(equalities, inequalities=()):
    """The constraints as the requirements of a problem: each equality's normalised residual held `= 0`, each inequality's `<= 0`."""
    return [absolute.requirement(held(c), Eq) for c in equalities] + [absolute.requirement(held(c), Le) for c in inequalities]


def _constraint(cid: int, fn, **chosen):
    return CONSTRAINTS.function(fn, *constraint_places(cid), reads=chosen)


def _merit(fn):
    return NUMERICS.function(fn, MERIT)


# ---------------------------------------------------------------- the constraints

Constraint1  = _constraint(1, C.constraint_1)
Constraint6  = _constraint(6, C.constraint_6)
Constraint8  = _constraint(8, C.constraint_8)
Constraint9  = _constraint(9, C.constraint_9)
Constraint11 = _constraint(11, C.constraint_11)
Constraint12 = _constraint(12, C.constraint_12)
Constraint13 = _constraint(13, C.constraint_13)
Constraint14 = _constraint(14, C.constraint_14)
Constraint15 = _constraint(15, C.constraint_15)
Constraint16 = _constraint(16, C.constraint_16)
Constraint18 = _constraint(18, C.constraint_18)
Constraint19 = _constraint(19, C.constraint_19)
Constraint20 = _constraint(20, C.constraint_20)
Constraint21 = _constraint(21, C.constraint_21)
Constraint22 = _constraint(22, C.constraint_22)
Constraint23 = _constraint(23, C.constraint_23)
Constraint25 = _constraint(25, C.constraint_25)
Constraint26 = _constraint(26, C.constraint_26)
Constraint27 = _constraint(27, C.constraint_27)
Constraint29 = _constraint(29, C.constraint_29)
Constraint30 = _constraint(30, C.constraint_30)
Constraint31 = _constraint(31, C.constraint_31)
Constraint32 = _constraint(32, C.constraint_32)
Constraint33 = _constraint(33, C.constraint_33)
Constraint34 = _constraint(34, C.constraint_34)
Constraint35 = _constraint(35, C.constraint_35)
Constraint36 = _constraint(36, C.constraint_36)
Constraint37 = _constraint(37, C.constraint_37)
Constraint39 = _constraint(39, C.constraint_39)
Constraint40 = _constraint(40, C.constraint_40)
Constraint41 = _constraint(41, C.constraint_41)
Constraint42 = _constraint(42, C.constraint_42)
Constraint48 = _constraint(48, C.constraint_48)
Constraint51 = _constraint(51, C.constraint_51)
Constraint53 = _constraint(53, C.constraint_53)
Constraint54 = _constraint(54, C.constraint_54)
Constraint56 = _constraint(56, C.constraint_56)
Constraint59 = _constraint(59, C.constraint_59)
Constraint60 = _constraint(60, C.constraint_60)
Constraint61 = _constraint(61, C.constraint_61)
Constraint62 = _constraint(62, C.constraint_62)
Constraint63 = _constraint(63, C.constraint_63)
Constraint64 = _constraint(64, C.constraint_64)
Constraint65 = _constraint(65, C.constraint_65)
Constraint66 = _constraint(66, C.constraint_66)
Constraint67 = _constraint(67, C.constraint_67)
Constraint73 = _constraint(73, C.constraint_73)
Constraint74 = _constraint(74, C.constraint_74)
Constraint75 = _constraint(75, C.constraint_75)
Constraint77 = _constraint(77, C.constraint_77)
Constraint78 = _constraint(78, C.constraint_78)
Constraint79 = _constraint(79, C.constraint_79)
Constraint80 = _constraint(80, C.constraint_80)
Constraint81 = _constraint(81, C.constraint_81)
Constraint82 = _constraint(82, C.constraint_82)
Constraint83 = _constraint(83, C.constraint_83)
Constraint84 = _constraint(84, C.constraint_84)
Constraint86 = _constraint(86, C.constraint_86)
Constraint87 = _constraint(87, C.constraint_87)
Constraint88 = _constraint(88, C.constraint_88)
Constraint89 = _constraint(89, C.constraint_89)
Constraint92 = _constraint(92, C.constraint_92)

Constraint2HeatedTotalRadiation = _constraint(
    2, C.constraint_2_non_ignited, pden_plasma_radiated_mw="pden_plasma_rad_mw"
)
Constraint2HeatedCoreRadiation = _constraint(
    2, C.constraint_2_non_ignited, pden_plasma_radiated_mw="pden_plasma_core_rad_mw"
)
Constraint2IgnitedTotalRadiation = _constraint(
    2, C.constraint_2_ignited, pden_plasma_radiated_mw="pden_plasma_rad_mw"
)
Constraint2IgnitedCoreRadiation = _constraint(
    2, C.constraint_2_ignited, pden_plasma_radiated_mw="pden_plasma_core_rad_mw"
)
Constraint3Heated  = _constraint(3, C.constraint_3_non_ignited)
Constraint3Ignited = _constraint(3, C.constraint_3_ignited)
Constraint4HeatedTotalRadiation = _constraint(
    4, C.constraint_4_non_ignited, pden_plasma_radiated_mw="pden_plasma_rad_mw"
)
Constraint4HeatedCoreRadiation = _constraint(
    4, C.constraint_4_non_ignited, pden_plasma_radiated_mw="pden_plasma_core_rad_mw"
)
Constraint4IgnitedTotalRadiation = _constraint(
    4, C.constraint_4_ignited, pden_plasma_radiated_mw="pden_plasma_rad_mw"
)
Constraint4IgnitedCoreRadiation = _constraint(
    4, C.constraint_4_ignited, pden_plasma_radiated_mw="pden_plasma_core_rad_mw"
)
Constraint5Greenwald = _constraint(
    5, C.constraint_5_density_limit, nd_plasma_electron_limited="nd_plasma_electron_line"
)
Constraint5VolumeAverage = _constraint(
    5,
    C.constraint_5_density_limit,
    nd_plasma_electron_limited="nd_plasma_electrons_vol_avg",
)
Constraint7             = _constraint(7, C.constraint_7_non_ignited)
Constraint17Tokamak     = _constraint(17, C.constraint_17_tokamak)
Constraint17Stellarator = _constraint(17, C.constraint_17_stellarator)
Constraint24TotalBeta = _constraint(
    24, C.constraint_24_beta_limit, beta_limited="beta_total_vol_avg"
)
Constraint24ThermalBeta = _constraint(
    24, C.constraint_24_beta_limit, beta_limited="beta_thermal_vol_avg"
)
Constraint24ToroidalBeta = _constraint(
    24, C.constraint_24_beta_limit, beta_limited="beta_toroidal_vol_avg"
)
Constraint24ThermalAndBeamBeta = _constraint(24, C.constraint_24_thermal_and_beam)
Constraint28                   = _constraint(28, C.constraint_28_non_ignited)
Constraint43Copper             = _constraint(43, C.constraint_43_copper)
Constraint43Other              = _constraint(43, C.constraint_43_other)
Constraint44Copper             = _constraint(44, C.constraint_44_copper)
Constraint44Other              = _constraint(44, C.constraint_44_other)
Constraint45                   = _constraint(45, C.constraint_45_tart)
Constraint46                   = _constraint(46, C.constraint_46_tart)
Constraint68FixedQ95           = _constraint(68, C.constraint_68_fixed_q95)
Constraint68ComputedQ95        = _constraint(68, C.constraint_68_computed_q95)
Constraint72Bucked             = _constraint(72, C.constraint_72_bucked)
Constraint72Free               = _constraint(72, C.constraint_72_free)
Constraint85InputLifetime = _constraint(
    85, C.constraint_85_lifetime, cplife_bound="cplife_input"
)
Constraint85DivertorLifetime = _constraint(
    85, C.constraint_85_lifetime, cplife_bound="life_div_fpy"
)
Constraint85BlanketLifetime = _constraint(
    85, C.constraint_85_lifetime, cplife_bound="life_blkt_fpy"
)
Constraint85PlantLifetime = _constraint(
    85, C.constraint_85_lifetime, cplife_bound="life_plant"
)
Constraint90BlanketCycles = _constraint(
    90, C.constraint_90_cycles, n_cycle_bound="bktcycles"
)
Constraint90MinimumCycles = _constraint(
    90, C.constraint_90_cycles, n_cycle_bound="n_cycle_min"
)
Constraint91Heated  = _constraint(91, C.constraint_91_non_ignited)
Constraint91Ignited = _constraint(91, C.constraint_91_ignited)


# ---------------------------------------------------------------- the figures of merit

MajorRadius             = _merit(O.objective_metric_1)
NeutronWallLoad         = _merit(O.objective_metric_3)
PTfPlusPPf              = _merit(O.objective_metric_4)
FusionGainQ             = _merit(O.objective_metric_5)
CostOfElectricity       = _merit(O.objective_metric_6)
CapitalCostDirect       = _merit(O.objective_metric_7_direct)
CapitalCostReactor      = _merit(O.objective_metric_7_reactor)
AspectRatio             = _merit(O.objective_metric_8)
DivertorHeatLoad        = _merit(O.objective_metric_9)
ToroidalField           = _merit(O.objective_metric_10)
TotalInjectedPower      = _merit(O.objective_metric_11)
PulseLength             = _merit(O.objective_metric_14)
PlantAvailabilityFactor = _merit(O.objective_metric_15_modelled)
MinR0MaxTauBurn         = _merit(O.objective_metric_16)
NetElectricalOutput     = _merit(O.objective_metric_17)
NullFigureOfMerit       = _merit(O.objective_metric_18)
MaxQMaxTPlantPulseBurn  = _merit(O.objective_metric_19)
