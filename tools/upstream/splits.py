"""How each upstream-shaped reference contract splits into contracts of processax's own functions (see `convert.py`).

Per contract: the names of its outputs, values derived from inputs and outputs, and the calls it is evidence for. A call
argument is read at its own name unless `args` maps it: to another name, a callable of the sample's names, or a constant.
`when` holds the upstream switch values the call applies under.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

from processax.process.models.build import calculate_dx_tf_wp_conductor_max_superconducting
from processax.process.models.costs.costs import (
    ELECTRICAL_PLANT_SAFETY, FIRST_WALL_BLANKET_SHIELD_SAFETY, HEAT_REJECTION_SAFETY, HEAT_TRANSPORT_SAFETY,
    MAGNETS_SAFETY, MISC_PLANT_SAFETY, REACTOR_STRUCTURE_SAFETY, STRUCTURES_SAFETY)
from processax.process.models.physics.pure_formulas import fast_alpha_fraction_iter_physics_rules, fast_alpha_fraction_ward

M = "processax.process.models."


@dataclasses.dataclass(frozen=True)
class Call:
    fn:   str              # `module:function`
    out:  tuple[str, ...]  # the named outputs it returns, in order
    args: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    when: Mapping[str, Any] = dataclasses.field(default_factory=dict)  # a value, or a container (tuple, `Above`): any of these
    residual: str | None = None  # `module:function`: an iterative contract, the call a solve and this its defining equation


@dataclasses.dataclass(frozen=True)
class Above:
    """A `when` value: any sample value above `bound`."""
    bound: float

    def __contains__(self, value):
        return value > self.bound

    def __str__(self):
        return f">{self.bound}"


@dataclasses.dataclass(frozen=True)
class Split:
    outputs: tuple[str, ...]                              # the old contract's top-level outputs, in order
    calls:   tuple[Call, ...]
    derived: Mapping[str, Callable[[dict], Any]] = dataclasses.field(default_factory=dict)
    keep:    bool                                = False  # a partial split: the old contract stays next to the new ones


SOL = M + "physics.scrape_off_layer:"
CT  = M + "physics.confinement_time:"

CONFINEMENT_LAWS = (  # upstream `i_confinement_time` -> the law, and where its arguments come from
    ( 1, "neo_alcator_confinement_time", {'dene20': 'n20'}),
    ( 2, "mirnov_confinement_time", {}),
    ( 3, "merezhkin_muhkovatov_confinement_time", {'afuel': 'm_fuel_amu', 'ten': 'temp_plasma_electron_density_weighted_kev'}),
    ( 4, "shimomura_confinement_time", {'afuel': 'm_fuel_amu'}),
    ( 5, "kaye_goldston_confinement_time", {'kappa95': 'cur_plasma_ma', 'cur_plasma_ma': 'rmajor', 'n20': 'rminor', 'rmajor': 'kappa', 'afuel': 'nd_plasma_electron_line_20', 'rminor': 'm_fuel_amu'}),
    ( 6, "iter_89p_confinement_time", {'afuel': 'm_fuel_amu'}),
    ( 7, "iter_89_0_confinement_time", {'afuel': 'm_fuel_amu'}),
    ( 8, "rebut_lallia_confinement_time", {'afuel': 'm_fuel_amu'}),
    ( 9, "goldston_confinement_time", {'afuel': 'm_fuel_amu'}),
    (10, "t10_confinement_time", {}),
    (11, "jaeri_confinement_time", {'afuel': 'm_fuel_amu'}),
    (12, "kaye_big_confinement_time", {'afuel': 'm_fuel_amu'}),
    (13, "iter_h90_p_confinement_time", {'afuel': 'm_fuel_amu'}),
    (14, "iter_89_minimum_confinement_time", {'afuel': 'm_fuel_amu'}),
    (15, "riedel_l_confinement_time", {}),
    (16, "christiansen_confinement_time", {'afuel': 'm_fuel_amu'}),
    (17, "lackner_gottardi_confinement_time", {}),
    (18, "neo_kaye_confinement_time", {}),
    (19, "riedel_h_confinement_time", {'afuel': 'm_fuel_amu'}),
    (20, "iter_h90_p_amended_confinement_time", {'afuel': 'm_fuel_amu'}),
    (21, "sudo_et_al_confinement_time", {}),
    (22, "gyro_reduced_bohm_confinement_time", {}),
    (23, "lackner_gottardi_stellarator_confinement_time", {'q': 'q95'}),
    (24, "iter_93h_confinement_time", {'afuel': 'm_fuel_amu'}),
    (26, "iter_h97p_confinement_time", {'afuel': 'm_fuel_amu'}),
    (27, "iter_h97p_elmy_confinement_time", {'afuel': 'm_fuel_amu'}),
    (28, "iter_96p_confinement_time", {'afuel': 'm_fuel_amu'}),
    (29, "valovic_elmy_confinement_time", {'afuel': 'm_fuel_amu'}),
    (30, "kaye_confinement_time", {'afuel': 'm_fuel_amu'}),
    (31, "iter_pb98py_confinement_time", {'kappa': 'kappa_ipb', 'afuel': 'm_fuel_amu'}),
    (32, "iter_ipb98y_confinement_time", {'afuel': 'm_fuel_amu'}),
    (33, "iter_ipb98y1_confinement_time", {'afuel': 'm_fuel_amu'}),
    (34, "iter_ipb98y2_confinement_time", {'afuel': 'm_fuel_amu'}),
    (35, "iter_ipb98y3_confinement_time", {'afuel': 'm_fuel_amu'}),
    (36, "iter_ipb98y4_confinement_time", {'afuel': 'm_fuel_amu'}),
    (37, "iss95_stellarator_confinement_time", {'iotabar': 'q95'}),
    (38, "iss04_stellarator_confinement_time", {'iotabar': 'q95'}),
    (39, "ds03_confinement_time", {'afuel': 'm_fuel_amu'}),
    (40, "murari_confinement_time", {}),
    (41, "petty08_confinement_time", {}),
    (42, "lang_high_density_confinement_time", {'q': 'q95', 'afuel': 'm_fuel_amu'}),
    (43, "hubbard_nominal_confinement_time", {}),
    (44, "hubbard_lower_confinement_time", {}),
    (45, "hubbard_upper_confinement_time", {}),
    (46, "menard_nstx_confinement_time", {'afuel': 'm_fuel_amu'}),
    (47, "menard_nstx_petty08_hybrid_confinement_time", {'afuel': 'm_fuel_amu'}),
    (48, "nstx_gyro_bohm_confinement_time", {}),
    (49, "itpa20_confinement_time", {'aion': 'm_ions_total_amu'}),
    (50, "itpa20_il_confinement_time", {'aion': 'm_ions_total_amu'}),
    (51, "ncst_confinement_time", {}),
)

PC   = M + "physics.composition:"
CDR  = M + "physics.current_drive:"
PF   = M + "physics.pure_formulas:"
PHY  = M + "physics.physics:"
HCPB = M + "blankets.hcpb:"
EP   = M + "power.electric_production:"
TC   = M + "power.thermal_cryo:"

# An output whose name is also an input that a call consumes is renamed `<name>_out`: the call then reads the input.
COMPOSITION_OUT = ("nd_plasma_alphas_thermal_vol_avg", "nd_plasma_protons_vol_avg", "nd_beam_ions",
                   "nd_plasma_fuel_ions_vol_avg", "f_nd_impurity_electron_array_out", "nd_plasma_impurities_vol_avg",
                   "nd_plasma_ions_total_vol_avg", "f_nd_plasma_carbon_electron", "f_nd_plasma_oxygen_electron",
                   "f_nd_plasma_iron_argon_electron", "n_charge_plasma_effective_vol_avg", "f_alpha_electron",
                   "f_alpha_ion", "m_fuel_amu", "m_beam_amu", "m_ions_total_amu",
                   "n_charge_plasma_effective_mass_weighted_vol_avg")
HCD_OUT = ("eta_cd_hcd_primary", "c_hcd_secondary_driven", "f_c_plasma_hcd_secondary", "p_hcd_primary_injected_mw",
           "p_hcd_ecrh_injected_total_mw", "p_hcd_ecrh_electric_mw", "eta_hcd_primary_injector_wall_plug",
           "p_hcd_primary_electric_mw", "p_hcd_injected_total_mw", "p_hcd_electric_total_mw")
PLANT_PROFILES = ("energy_made_kwh", "energy_made_mj", "p_plant_electric_base_total_profile_mw",
                  "p_plant_electric_gross_profile_mw", "p_plant_electric_net_profile_mw",
                  "p_hcd_electric_total_profile_mw", "p_coolant_pump_elec_total_profile_mw",
                  "p_tf_electric_supplies_profile_mw", "p_pf_electric_supplies_profile_mw", "vachtmw_profile_mw",
                  "p_tritium_plant_electric_profile_mw", "p_cryo_plant_electric_profile_mw",
                  "p_fusion_total_profile_mw")
PLANT_OUT = ("p_cp_coolant_pump_elec_mw", "p_plant_electric_base_total_mw", "fachtmw", "p_plant_core_systems_elec_mw",
             "p_plant_secondary_heat_mw", "p_plant_electric_gross_mw_out", "p_turbine_loss_mw",
             "p_plant_electric_recirc_mw", "p_plant_electric_net_mw_out", "f_p_plant_electric_recirc") + PLANT_PROFILES
OWNED_OUT = ("p_fw_blkt_coolant_pump_elec_mw", "p_shld_coolant_pump_elec_mw", "p_div_coolant_pump_elec_mw",
             "p_blkt_breeder_pump_elec_mw", "p_coolant_pump_total_mw", "p_coolant_pump_elec_total_mw",
             "p_coolant_pump_loss_total_mw", "p_hcd_electric_loss_mw", "p_blkt_liquid_breeder_heat_deposited_mw",
             "p_fw_blkt_heat_deposited_mw", "p_fw_heat_deposited_mw", "p_blkt_heat_deposited_mw",
             "p_shld_heat_deposited_mw", "p_div_heat_deposited_mw", "p_plant_primary_heat_mw", "p_div_secondary_heat_mw",
             "i_div_primary_heat", "f_p_div_primary_heat", "p_shld_secondary_heat_mw", "p_hcd_secondary_heat_mw",
             "n_primary_heat_exchangers")
COMPONENT_OUT = ("p_fw_blkt_coolant_pump_mw_out", "p_fw_blkt_coolant_pump_elec_mw", "p_shld_coolant_pump_elec_mw",
                 "p_div_coolant_pump_elec_mw", "p_blkt_breeder_pump_elec_mw", "p_coolant_pump_total_mw",
                 "p_coolant_pump_elec_total_mw", "p_coolant_pump_loss_total_mw", "p_hcd_electric_loss_mw",
                 "p_blkt_liquid_breeder_heat_deposited_mw", "p_fw_blkt_heat_deposited_mw", "p_fw_heat_deposited_mw",
                 "p_blkt_heat_deposited_mw", "p_shld_heat_deposited_mw", "p_div_heat_deposited_mw",
                 "p_fw_div_heat_deposited_mw_out", "eta_turbine", "etath_liq", "temp_turbine_coolant_in",
                 "p_plant_primary_heat_mw", "p_div_secondary_heat_mw", "i_div_primary_heat", "f_p_div_primary_heat",
                 "delta_eta_out", "p_shld_secondary_heat_mw", "p_hcd_secondary_heat_mw", "n_primary_heat_exchangers")

CO = M + "costs.costs:"


def _at(table, index):
    """`table[index - 1]`: the entry at the sample's one-based upstream index (PROCESS's `at_index`).
    `table` is a constant or an input's name."""
    return lambda env: (env[table] if isinstance(table, str) else table)[int(env[index]) - 1]


def _lsa(table):
    """The entry of a safety-assurance table at the sample's `lsa`."""
    return _at(table, "lsa")


def _fuel_arms(name, outs, args=None, when=None):
    """The three `ifueltyp` arms of an account, `<name>_capital`, `<name>_fuel` and `<name>_capital_then_fuel`."""
    return tuple(Call(CO + f"{name}_{arm}", outs, args=args or {}, when={**(when or {}), "ifueltyp": k})
                 for k, arm in ((0, "capital"), (1, "fuel"), (2, "capital_then_fuel")))


def _switch(fns, switch, outs, args=None):
    """One Call per `(function, value)` arm, applying when the upstream `switch` takes that value."""
    return tuple(Call(CO + fn, outs, args=args or {}, when={switch: v}) for fn, v in fns)


LSA_STRUCTURES        = _lsa(STRUCTURES_SAFETY)
LSA_FIRST_WALL        = _lsa(FIRST_WALL_BLANKET_SHIELD_SAFETY)
LSA_MAGNETS           = _lsa(MAGNETS_SAFETY)
LSA_HEAT_TRANSPORT    = _lsa(HEAT_TRANSPORT_SAFETY)
LSA_ELECTRICAL        = _lsa(ELECTRICAL_PLANT_SAFETY)
LSA_MISC              = _lsa(MISC_PLANT_SAFETY)
LSA_HEAT_REJECTION    = _lsa(HEAT_REJECTION_SAFETY)
LSA_REACTOR_STRUCTURE = _lsa(REACTOR_STRUCTURE_SAFETY)
BLANKET_OUT           = ("c22121", "c22122", "c22123", "c22124", "c22125", "c22126", "c22127", "c2212", "blkcst")
FIRST_WALL_OUT        = ("c2211", "fwallcst")
DIVERTOR_OUT          = ("c2215", "divcst")
COE_OUT               = ("moneyint", "capcost", "coecap", "coeoam", "coefuelt", "coe")
COE_LSA               = {"cfind_lsa": _lsa("cfind"), "ucoam_lsa": _lsa("ucoam"), "ucwst_lsa": _lsa("ucwst")}
PF_OUT                = ("c22221", "c22222", "c22223", "c22224", "c2222")
PF_LSA = {"cmlsa_magnets": LSA_MAGNETS, "ucsc_pf": _at("ucsc", "i_pf_superconductor"),
          "den_pf_conductor": _at("dcond", "i_pf_superconductor"),
          "sc_mat_cost_0_pf": _at("sc_mat_cost_0", "i_pf_superconductor"),
          "j_crit_str_0_pf": _at("j_crit_str_0", "i_pf_superconductor")}
PF_CS = {"ucsc_cs": _at("ucsc", "i_cs_superconductor"), "den_cs_conductor": _at("dcond", "i_cs_superconductor"),
         "sc_mat_cost_0_cs": _at("sc_mat_cost_0", "i_cs_superconductor"),
         "j_crit_str_0_cs": _at("j_crit_str_0", "i_cs_superconductor")}
PI_OUT = ("c2231", "c2232", "c2233", "c223", "cdcost")
STRUCTURES_OUT = ("c211", "c212", "c213", "c2141", "c2142", "c214", "c215", "c216", "c2171", "c2172", "c2173", "c2174",
                  "c217", "c21")
TF_PC_OUT       = ("c22511", "c22512", "c22513", "c22514", "c22515", "c2251")
VAC_OUT         = ("c2241", "c2242", "c2243", "c2244", "c2245", "c2246", "c224")
TF_SC_OUT       = ("c22211", "c22212", "c22213", "c22214", "c22215", "c2221")
TF_R_OUT        = ("c22211", "c22212", "c2221", "cpstcst")
SHIELD_OUT      = ("c22131", "c22132", "c2213")
AUX_COOLING_OUT = ("cppa", "c2262")
RCS_OUT         = ("cpp", "chx", "c2261")
ITER_OUT        = ("cindrt", "ccont")


CN    = M + "constraints:"
OBJ   = M + "objectives:"
BUILD = M + "build:"


def _radiated_power(env):
    """Upstream's `_radiated`: the switch `i_rad_loss` picks the radiated power."""
    i = int(env["i_rad_loss"])
    return env["pden_plasma_rad_mw"] if i == 0 else env["pden_plasma_core_rad_mw"] if i == 1 else 0.0


def _dx_tf_wp_conductor_max(env):
    return calculate_dx_tf_wp_conductor_max_superconducting(
        env["dx_tf_wp_primary_toroidal"], env["dx_tf_wp_insulation"], env["dx_tf_wp_insertion_gap"])


CON_OUT = ("residual", "normalised_residual", "value", "bound")  # the `leq`/`eq`/`geq` 4-tuple every constraint returns


def _constraint(n, *arms):
    """Each arm `(function, args, when)` of a constraint: the call returns `CON_OUT`."""
    return tuple(Call(CN + fn, CON_OUT, args=args_, when=when) for fn, when, args_ in arms)

def _fast_alpha_fraction(env):
    """The fast-alpha pressure fraction of the arm the sample's `i_beta_fast_alpha` picks: upstream records only the beta."""
    fit = (fast_alpha_fraction_iter_physics_rules, fast_alpha_fraction_ward)[int(env["i_beta_fast_alpha"])]
    return float(fit(env["nd_plasma_electrons_vol_avg"], env["nd_plasma_fuel_ions_vol_avg"],
                     env["temp_plasma_electron_density_weighted_kev"], env["temp_plasma_ion_density_weighted_kev"]))


FAST_ALPHA_FRACTION = {"f_beta_fast_alpha_thermal": _fast_alpha_fraction}

SPLITS: dict[str, Split] = {
    "physics/test_composition::TestPlasmaComposition": Split(
        outputs=COMPOSITION_OUT,
        calls=(
            Call(PC + "nd_beam_ions_ignited", ("nd_beam_ions",), when={"i_plasma_ignited": 1}),
            Call(PC + "nd_beam_ions_from_fraction", ("nd_beam_ions",), when={"i_plasma_ignited": 0}),
            Call(PC + "plasma_composition", tuple(o for o in COMPOSITION_OUT if o != "nd_beam_ions")),
        ),
    ),
    "physics/test_current_drive::TestCurrentDriveEcrhPrimaryNoSecondary": Split(
        outputs=HCD_OUT,
        calls=(
        Call(CDR + "user_input_electron_cyclotron_efficiency", ("eta_cd_hcd_primary",)),
        Call(CDR + "hcd_secondary_driven_current", ("c_hcd_secondary_driven", "f_c_plasma_hcd_secondary"),
             args={"eta_cd_hcd_secondary": 0.0}),
        Call(CDR + "hcd_primary_injected_power_mw", ("p_hcd_primary_injected_mw",)),
        Call(CDR + "electron_cyclotron_primary_powers", ("p_hcd_ecrh_injected_total_mw", "p_hcd_ecrh_electric_mw",
                                                          "eta_hcd_primary_injector_wall_plug", "p_hcd_primary_electric_mw"),
             args={"p_hcd_ecrh_injected_secondary_mw": 0.0}),
        Call(CDR + "hcd_injected_power_total_mw", ("p_hcd_injected_total_mw",),
             args={"p_hcd_secondary_extra_heat_mw": 0.0}),
        Call(CDR + "hcd_electric_total_mw_ignited", ("p_hcd_electric_total_mw",), when={"i_plasma_ignited": 1}),
        Call(CDR + "hcd_electric_total_mw", ("p_hcd_electric_total_mw",), args={"p_hcd_secondary_electric_mw": 0.0},
             when={"i_plasma_ignited": 0}),
        ),
    ),
    "physics/test_current_drive::TestCurrentDriveFreethyEcrhPrimaryNoSecondary": Split(
        outputs=HCD_OUT,
        calls=(
            Call(CDR + "freethy_electron_cyclotron_efficiency_o_mode", ("eta_cd_hcd_primary",),
                 when={"i_ecrh_wave_mode": 0}),
            Call(CDR + "freethy_electron_cyclotron_efficiency_x_mode", ("eta_cd_hcd_primary",),
                 when={"i_ecrh_wave_mode": 1}),
        Call(CDR + "hcd_secondary_driven_current", ("c_hcd_secondary_driven", "f_c_plasma_hcd_secondary"),
             args={"eta_cd_hcd_secondary": 0.0}),
        Call(CDR + "hcd_primary_injected_power_mw", ("p_hcd_primary_injected_mw",)),
        Call(CDR + "electron_cyclotron_primary_powers", ("p_hcd_ecrh_injected_total_mw", "p_hcd_ecrh_electric_mw",
                                                          "eta_hcd_primary_injector_wall_plug", "p_hcd_primary_electric_mw"),
             args={"p_hcd_ecrh_injected_secondary_mw": 0.0}),
        Call(CDR + "hcd_injected_power_total_mw", ("p_hcd_injected_total_mw",),
             args={"p_hcd_secondary_extra_heat_mw": 0.0}),
        Call(CDR + "hcd_electric_total_mw_ignited", ("p_hcd_electric_total_mw",), when={"i_plasma_ignited": 1}),
        Call(CDR + "hcd_electric_total_mw", ("p_hcd_electric_total_mw",), args={"p_hcd_secondary_electric_mw": 0.0},
             when={"i_plasma_ignited": 0}),
        ),
    ),
    "physics/test_physics::TestPlasmaOhmicHeating": Split(
        outputs=("pden_plasma_ohmic_mw", "p_plasma_ohmic_mw", "f_res_plasma_neo", "res_plasma"),
        calls=(
            Call(PHY + "plasma_ohmic_heating", ("pden_plasma_ohmic_mw", "p_plasma_ohmic_mw", "f_res_plasma_neo", "res_plasma"),
                 args={"zeff": "n_charge_plasma_effective_vol_avg"}),
        ),
    ),
    "physics/test_pure_formulas::TestFastAlphaBetaIpdg89": Split(
        outputs=("beta_fast_alpha",),
        derived=FAST_ALPHA_FRACTION,
        calls=(Call(PF + "fast_alpha_beta", ("beta_fast_alpha",)),),
    ),
    "physics/test_pure_formulas::TestFastAlphaBetaWard": Split(
        outputs=("beta_fast_alpha",),
        derived=FAST_ALPHA_FRACTION,
        calls=(Call(PF + "fast_alpha_beta", ("beta_fast_alpha",)),),
    ),
    "blankets/test_hcpb::TestPowerflowCalcMechanicalWithPressureDrop": Split(
        outputs=("p_fw_hcd_rad_total_mw", "p_fw_rad_total_mw", "psurffwo", "psurffwi", "p_fw_blkt_coolant_pump_mw",
                 "p_shld_coolant_pump_mw", "p_div_coolant_pump_mw"),
        calls=(
            Call(HCPB + "calculate_first_wall_radiation_powers",
                 ("p_fw_hcd_rad_total_mw", "p_fw_rad_total_mw", "psurffwo", "psurffwi")),
            Call(HCPB + "calculate_pumping_power_mechanical_with_pressure_drop",
                 ("p_fw_blkt_coolant_pump_mw", "p_shld_coolant_pump_mw", "p_div_coolant_pump_mw")),
        ),
    ),
    "power/test_electric_production::TestAcpow": Split(
        outputs=("pacpmw", "tlvpmw"),
        calls=(
            Call(EP + "calculate_acpow_line", ("pacpmw", "tlvpmw"), when={"i_pf_energy_storage_source": 2}),
            Call(EP + "calculate_acpow_motor_generator_flywheel", ("pacpmw", "tlvpmw"),
                 when={"i_pf_energy_storage_source": 1}),
            Call(EP + "calculate_acpow_motor_generator_flywheel", ("pacpmw", "tlvpmw"),
                 when={"i_pf_energy_storage_source": 0}),
        ),
    ),
    "power/test_electric_production::TestPlantElectricProduction": Split(
        outputs=PLANT_OUT,
        calls=(
            Call(EP + "centrepost_coolant_pump_power_resistive", ("p_cp_coolant_pump_elec_mw",),
                 when={"itart": 1, "i_tf_sup": 0}),
            Call(EP + "centrepost_coolant_pump_power_absent", ("p_cp_coolant_pump_elec_mw",), when={"itart": 0}),
            Call(EP + "centrepost_coolant_pump_power_absent", ("p_cp_coolant_pump_elec_mw",),
                 when={"itart": 1, "i_tf_sup": 1}),
            Call(EP + "gross_electric_power_liquid_breeder", ("p_plant_electric_gross_mw_out",),
                 when={"ireactor": 1, "i_blkt_dual_coolant": 1, "i_p_coolant_pumping": 2}),
            Call(EP + "gross_electric_power_single_coolant", ("p_plant_electric_gross_mw_out",),
                 when={"ireactor": 1, "i_blkt_dual_coolant": 0}),
            Call(EP + "gross_electric_power_single_coolant", ("p_plant_electric_gross_mw_out",),
                 when={"ireactor": 1, "i_blkt_dual_coolant": 1, "i_p_coolant_pumping": 1}),
            Call(EP + "gross_electric_power_single_coolant", ("p_plant_electric_gross_mw_out",),
                 when={"ireactor": 1, "i_blkt_dual_coolant": 1, "i_p_coolant_pumping": 3}),
            Call(EP + "calculate_plant_electric_production",
                 tuple(o for o in PLANT_OUT if o not in ("p_cp_coolant_pump_elec_mw", "p_plant_electric_gross_mw_out")),
                 args={"p_plant_electric_gross_mw": "p_plant_electric_gross_mw_out"}, when={"ireactor": 1}),
            Call(EP + "_plant_core_and_secondary",
                 ("p_plant_electric_base_total_mw", "fachtmw", "p_plant_core_systems_elec_mw",
                  "p_plant_secondary_heat_mw"), when={"ireactor": 0}),
            Call(EP + "_plant_electric_profiles", PLANT_PROFILES,
                 args={"p_plant_electric_gross_mw": "p_plant_electric_gross_mw_out",
                       "p_plant_electric_net_mw": "p_plant_electric_net_mw_out"}, when={"ireactor": 0}),
        ),
    ),
    "power/test_thermal_cryo::TestPlantThermalEfficiency": Split(
        outputs=("eta_turbine", "temp_turbine_coolant_in"),
        calls=(
            Call(TC + "eta_turbine_ccfe_hcpb_value", ("eta_turbine",),
                 when={"i_thermal_electric_conversion": 0, "i_blanket_type": 1}),
            Call(TC + "eta_turbine_ccfe_hcpb_value_with_divertor", ("eta_turbine",),
                 when={"i_thermal_electric_conversion": 1, "i_blanket_type": 1}),
            Call(TC + "temp_turbine_coolant_in_from_blanket_coolant", ("temp_turbine_coolant_in",),
                 when={"i_thermal_electric_conversion": 3, "i_blanket_type": 1}),
            Call(TC + "eta_turbine_steam_rankine_cycle", ("eta_turbine",),
                 when={"i_thermal_electric_conversion": 3, "i_blanket_type": 1}),
            Call(TC + "temp_turbine_coolant_in_from_blanket_coolant", ("temp_turbine_coolant_in",),
                 when={"i_thermal_electric_conversion": 4}),
            Call(TC + "eta_turbine_supercritical_co2", ("eta_turbine",),
                 when={"i_thermal_electric_conversion": 4}),
        ),
    ),
    "power/test_thermal_cryo::TestComponentThermalPowers": Split(
        outputs=COMPONENT_OUT,
        calls=(
            Call(TC + "calculate_component_thermal_powers_owned", OWNED_OUT),
            Call(TC + "calculate_p_fw_blkt_coolant_pump_mw", ("p_fw_blkt_coolant_pump_mw_out",)),
            Call(TC + "calculate_p_fw_div_heat_deposited_mw", ("p_fw_div_heat_deposited_mw_out",)),
            Call(TC + "eta_turbine_ccfe_hcpb_value", ("eta_turbine",),
                 when={"i_thermal_electric_conversion": 0, "i_blanket_type": 1}),
            Call(TC + "eta_turbine_ccfe_hcpb_value_with_divertor", ("eta_turbine",),
                 when={"i_thermal_electric_conversion": 1, "i_blanket_type": 1}),
            Call(TC + "eta_turbine_steam_rankine_cycle", ("eta_turbine",),
                 when={"i_thermal_electric_conversion": 3, "i_blanket_type": 1}),
            Call(TC + "eta_turbine_supercritical_co2", ("eta_turbine",),
                 when={"i_thermal_electric_conversion": 4}),
            Call(TC + "temp_turbine_coolant_in_from_blanket_coolant", ("temp_turbine_coolant_in",),
                 when={"i_thermal_electric_conversion": 3, "i_blanket_type": 1, "secondary_cycle_liq": 2}),
            Call(TC + "temp_turbine_coolant_in_from_blanket_coolant", ("temp_turbine_coolant_in",),
                 when={"i_thermal_electric_conversion": 4, "secondary_cycle_liq": 2}),
            Call(TC + "temp_turbine_coolant_in_from_liquid_breeder", ("temp_turbine_coolant_in",),
                 when={"secondary_cycle_liq": 4}),
            Call(TC + "etath_liq_supercritical_co2", ("etath_liq",), when={"secondary_cycle_liq": 4}),
        ),
    ),
    "power/test_thermal_cryo::TestCryo": Split(
        outputs=("helpow", "qss", "qac", "qcl", "qmisc", "qnuc_out"),
        calls=(
            Call(TC + "calculate_cryo_qnuc_when_computed", ("qnuc_out",), when={"inuclear": 0, "i_tf_sup": 1}),
            Call(TC + "calculate_cryo_q_loads_superconducting_tf", ("qss", "qac", "qcl", "qmisc"),
                 args={"qnuc": "qnuc_out"}, when={"i_tf_sup": 1}),
            Call(TC + "calculate_cryo_q_loads_resistive_tf", ("qss", "qac", "qcl", "qmisc"),
                 args={"qnuc": "qnuc_out"}, when={"i_tf_sup": 0}),
            Call(TC + "calculate_helpow", ("helpow",), args={"qnuc": "qnuc_out"}),
        ),
    ),
    "costs/test_costs::TestAuxiliaryComponentCoolingCost": Split(
        outputs=AUX_COOLING_OUT,
        calls=(
            Call(CO + "calculate_auxiliary_component_cooling_cost_magnetic_confinement", AUX_COOLING_OUT,
                 args={"cmlsa_heat_transport": LSA_HEAT_TRANSPORT}),
        ),
    ),
    "costs/test_costs::TestAuxiliaryFacilityPowerCost": Split(
        outputs=("c245",),
        calls=(Call(CO + "calculate_auxiliary_facility_power_cost_formula", ("c245",),
                    args={"cmlsa_electrical_plant": LSA_ELECTRICAL}),),
    ),
    "costs/test_costs::TestBlanketCost": Split(
        outputs=BLANKET_OUT,
        calls=_fuel_arms("calculate_blanket_cost", BLANKET_OUT, {"cmlsa_first_wall_blanket_shield": LSA_FIRST_WALL}),
    ),
    "costs/test_costs::TestCostOfElectricity": Split(
        outputs=COE_OUT,
        calls=tuple(
            Call(CO + f"calculate_cost_of_electricity_{shape}_{arm}", COE_OUT, args=COE_LSA, when={"itart": it, "ifueltyp": k})
            for it, shape in ((0, "conventional_aspect_ratio"), (1, "spherical_tokamak"))
            for k, arm in ((0, "capital"), (1, "fuel"), (2, "capital_then_fuel"))
        ),
    ),
    "costs/test_costs::TestCryogenicSystemCost": Split(
        outputs=("c2263",),
        calls=(Call(CO + "calculate_cryogenic_system_cost_formula", ("c2263",),
                    args={"cmlsa_heat_transport": LSA_HEAT_TRANSPORT}),),
    ),
    "costs/test_costs::TestDieselGeneratorsCost": Split(
        outputs=("c244",),
        calls=(Call(CO + "calculate_diesel_generators_cost_formula", ("c244",),
                    args={"cmlsa_electrical_plant": LSA_ELECTRICAL}),),
    ),
    "costs/test_costs::TestDivertorCost": Split(
        outputs=DIVERTOR_OUT,
        calls=_fuel_arms("calculate_divertor_cost", DIVERTOR_OUT, when={"ife": 0}),  # ife == 1: constants, no model function
    ),
    "costs/test_costs::TestEnergyStorageCost": Split(
        outputs=("c2253",),
        calls=(
            Call(CO + "_energy_storage_cost_scaled", ("c2253",), args={"c2253_1992_pounds": 0.0},
                 when={"i_pulsed_plant": 0}),
            Call(CO + "calculate_energy_storage_cost_electrowatt_option_1", ("c2253",),
                 when={"i_pulsed_plant": 1, "istore": 1}),
            Call(CO + "calculate_energy_storage_cost_electrowatt_option_2", ("c2253",),
                 when={"i_pulsed_plant": 1, "istore": 2}),
        ),
    ),
    "costs/test_costs::TestFirstWallCost": Split(
        outputs=FIRST_WALL_OUT,
        calls=_fuel_arms("calculate_first_wall_cost", FIRST_WALL_OUT,
                         {"cmlsa_first_wall_blanket_shield": LSA_FIRST_WALL}),
    ),
    "costs/test_costs::TestHeatRejectionCost": Split(
        outputs=("c26",),
        calls=(
            Call(CO + "calculate_heat_rejection_cost_non_reactor", ("c26",),
                 args={"cmlsa_heat_rejection": LSA_HEAT_REJECTION}, when={"ireactor": 0}),
            Call(CO + "calculate_heat_rejection_cost_reactor", ("c26",),
                 args={"cmlsa_heat_rejection": LSA_HEAT_REJECTION}, when={"ireactor": 1}),
        ),
    ),
    "costs/test_costs::TestIndirectCosts": Split(
        outputs=ITER_OUT,
        calls=(Call(CO + "calculate_indirect_costs_formula", ITER_OUT, args={"cfind_lsa": _lsa("cfind")}),),
    ),
    "costs/test_costs::TestLowVoltageCost": Split(
        outputs=("c243",),
        calls=(Call(CO + "calculate_low_voltage_cost_formula", ("c243",),
                    args={"cmlsa_electrical_plant": LSA_ELECTRICAL}),),
    ),
    "costs/test_costs::TestMiscPlantEquipmentCost": Split(
        outputs=("c25",),
        calls=(Call(CO + "calculate_misc_plant_equipment_cost_formula", ("c25",), args={"cmlsa_misc_plant": LSA_MISC}),),
    ),
    "costs/test_costs::TestPfMagnetCost": Split(
        outputs=PF_OUT,
        calls=tuple(
            Call(CO + fn, PF_OUT, args={**PF_LSA, **PF_CS},
                 when={"iohcl": iohcl, "supercond_cost_model": sc, "i_pf_conductor": cond})
            for fn, iohcl, sc, cond in (
                ("calculate_pf_magnet_cost_per_kg_superconducting", 1, 0, 0),
                ("calculate_pf_magnet_cost_per_kg_no_central_solenoid_superconducting", 0, 0, 0),
                ("calculate_pf_magnet_cost_per_kg_no_central_solenoid_resistive", 0, 0, 1),
                ("calculate_pf_magnet_cost_per_kam_superconducting", 1, 1, 0),
                ("calculate_pf_magnet_cost_per_kam_no_central_solenoid_superconducting", 0, 1, 0),
            )
        ),
    ),
    "costs/test_costs::TestPowerInjectionCost": Split(
        outputs=PI_OUT,
        calls=tuple(
            Call(CO + f"calculate_power_injection_cost_{arm}", PI_OUT, args={"uc_lower_hybrid": uc},
                 when={"ifueltyp": k, "i_hcd_primary": h})
            for k, arm in ((0, "capital"), (2, "capital"), (1, "fuel"))
            for h, uc in ((2, "ucich"), (5, "uclh"))
        ),
    ),
    "costs/test_costs::TestReactorCoolingSystemCost": Split(
        outputs=RCS_OUT,
        calls=(Call(CO + "calculate_reactor_cooling_system_cost_formula", RCS_OUT,
                    args={"uchts_blkt_coolant": _at("uchts", "i_blkt_coolant_type"),
                          "cmlsa_heat_transport": LSA_HEAT_TRANSPORT}),),
    ),
    "costs/test_costs::TestReactorStructureCost": Split(
        outputs=("c2214",),
        calls=(Call(CO + "calculate_reactor_structure_cost_formula", ("c2214",),
                    args={"cmlsa_reactor_structure": LSA_REACTOR_STRUCTURE}),),
    ),
    "costs/test_costs::TestShieldCost": Split(
        outputs=SHIELD_OUT,
        calls=(Call(CO + "calculate_shield_cost_magnetic_confinement", SHIELD_OUT,
                    args={"cmlsa_first_wall_blanket_shield": LSA_FIRST_WALL}),),
    ),
    "costs/test_costs::TestStructuresCost": Split(
        outputs=STRUCTURES_OUT,
        calls=_switch((("calculate_structures_cost_non_reactor", 0), ("calculate_structures_cost_reactor", 1)),
                      "ireactor", STRUCTURES_OUT, {"cmlsa_structures": LSA_STRUCTURES}),
    ),
    "costs/test_costs::TestSwitchyardCost": Split(
        outputs=("c241",),
        calls=(Call(CO + "calculate_switchyard_cost_formula", ("c241",), args={"cmlsa_electrical_plant": LSA_ELECTRICAL}),),
    ),
    "costs/test_costs::TestTfCoilPowerConditioningCost": Split(
        outputs=TF_PC_OUT,
        calls=_switch((("calculate_tf_coil_power_conditioning_cost_superconducting", 1),
                       ("calculate_tf_coil_power_conditioning_cost_resistive", 0)), "i_tf_sup", TF_PC_OUT),
    ),
    "costs/test_costs::TestTfMagnetCostResistive": Split(
        outputs=TF_R_OUT,
        calls=(  # the centrepost: capital (conventional, or ifueltyp 0), fuel (1), capital then fuel (2)
            Call(CO + "calculate_tf_magnet_cost_resistive_capital", TF_R_OUT, args={"cmlsa_magnets": LSA_MAGNETS},
                 when={"itart": 0}),
            Call(CO + "calculate_tf_magnet_cost_resistive_fuel", TF_R_OUT, args={"cmlsa_magnets": LSA_MAGNETS},
                 when={"itart": 1, "ifueltyp": 1}),
            Call(CO + "calculate_tf_magnet_cost_resistive_capital_then_fuel", TF_R_OUT,
                 args={"cmlsa_magnets": LSA_MAGNETS}, when={"itart": 1, "ifueltyp": 2}),
        ),
    ),
    "costs/test_costs::TestTfMagnetCostSuperconducting": Split(
        outputs=TF_SC_OUT,
        calls=(
            Call(CO + "calculate_tf_magnet_cost_superconducting_per_kg", TF_SC_OUT,
                 args={"cmlsa_magnets": LSA_MAGNETS, "ucsc_tf": _at("ucsc", "i_tf_sc_mat")},
                 when={"supercond_cost_model": 0}),
            Call(CO + "calculate_tf_magnet_cost_superconducting_per_kam", TF_SC_OUT,
                 args={"cmlsa_magnets": LSA_MAGNETS, "sc_mat_cost_0_tf": _at("sc_mat_cost_0", "i_tf_sc_mat"),
                       "j_crit_str_0_tf": _at("j_crit_str_0", "i_tf_sc_mat")},
                 when={"supercond_cost_model": 1}),
        ),
    ),
    "costs/test_costs::TestTransformersCost": Split(
        outputs=("c242",),
        calls=(Call(CO + "calculate_transformers_cost_formula", ("c242",), args={"cmlsa_electrical_plant": LSA_ELECTRICAL}),),
    ),
    "costs/test_costs::TestTurbinePlantEquipmentCost": Split(
        outputs=("c23",),
        calls=(
            Call(CO + "calculate_turbine_plant_equipment_cost_non_reactor", ("c23",), when={"ireactor": 0}),
            Call(CO + "calculate_turbine_plant_equipment_cost_reactor", ("c23",),
                 args={"ucturb_blkt_coolant": _at("ucturb", "i_blkt_coolant_type")}, when={"ireactor": 1}),
        ),
    ),
    "costs/test_costs::TestVacuumSystemCost": Split(
        outputs=VAC_OUT,
        calls=tuple(
            Call(CO + "calculate_vacuum_system_cost_for_pump", VAC_OUT, args={"uc_vac_pump": uc},
                 when={"i_vacuum_pump_type": t})
            for t, uc in ((1, "UCCPMP"), (0, "UCTPMP"))
        ),
    ),
    "costs/test_costs::TestVacuumVesselAssemblyCost": Split(
        outputs=("c2223",),
        calls=(Call(CO + "calculate_vacuum_vessel_assembly_cost_formula", ("c2223",), args={"cmlsa_magnets": LSA_MAGNETS}),),
    ),
    "test_constraints::TestConstraint2": Split(
        outputs=CON_OUT,
        calls=_constraint(2,
            ("constraint_2_non_ignited", {"i_plasma_ignited": 0}, {"pden_plasma_radiated_mw": "radiated"}),
            ("constraint_2_ignited", {"i_plasma_ignited": 1}, {"pden_plasma_radiated_mw": "radiated"})),
        derived={"radiated": _radiated_power},
    ),
    "test_constraints::TestConstraint4": Split(
        outputs=CON_OUT,
        calls=_constraint(4,
            ("constraint_4_non_ignited", {"i_plasma_ignited": 0}, {"pden_plasma_radiated_mw": "radiated"}),
            ("constraint_4_ignited", {"i_plasma_ignited": 1}, {"pden_plasma_radiated_mw": "radiated"})),
        derived={"radiated": _radiated_power},
    ),
    "test_constraints::TestConstraint3": Split(
        outputs=CON_OUT,
        calls=_constraint(3,
            ("constraint_3_non_ignited", {"i_plasma_ignited": 0}, {}),
            ("constraint_3_ignited", {"i_plasma_ignited": 1}, {})),
    ),
    "test_constraints::TestConstraint5": Split(
        outputs=CON_OUT,
        calls=_constraint(5,
            ("constraint_5_density_limit", {"i_density_limit": 7}, {"nd_plasma_electron_limited": "nd_plasma_electron_line"}),
            ("constraint_5_density_limit", {"i_density_limit": 1}, {"nd_plasma_electron_limited": "nd_plasma_electrons_vol_avg"})),
    ),
    "test_constraints::TestConstraint7": Split(
        outputs=CON_OUT,
        calls=_constraint(7, ("constraint_7_non_ignited", {"i_plasma_ignited": 0}, {})),
    ),
    "test_constraints::TestConstraint45": Split(  # spherical tokamaks only: upstream refuses `itart=0`
        outputs=CON_OUT,
        calls=_constraint(45, ("constraint_45_tart", {"itart": 1}, {})),
    ),
    "test_constraints::TestConstraint46": Split(
        outputs=CON_OUT,
        calls=_constraint(46, ("constraint_46_tart", {"itart": 1}, {})),
    ),
    "test_constraints::TestConstraint90": Split(  # the bound: the blanket's cycles when both blanket-life switches are on
        outputs=CON_OUT,
        calls=_constraint(90,
            ("constraint_90_cycles", {"ibkt_life": 1, "bkt_life_csf": 1.0}, {"n_cycle_bound": "bktcycles"}),
            ("constraint_90_cycles", {"ibkt_life": 0}, {"n_cycle_bound": "n_cycle_min"}),
            ("constraint_90_cycles", {"ibkt_life": 1, "bkt_life_csf": 0.0}, {"n_cycle_bound": "n_cycle_min"})),
    ),
    "test_constraints::TestConstraint17": Split(
        outputs=CON_OUT,
        calls=_constraint(17,
            ("constraint_17_tokamak", {"istell": 0}, {}),
            ("constraint_17_stellarator", {"istell": 1}, {})),
    ),
    "test_constraints::TestConstraint24": Split(
        outputs=CON_OUT,
        calls=_constraint(24,
            ("constraint_24_beta_limit", {"istell": 1}, {"beta_limited": "beta_total_vol_avg"}),
            ("constraint_24_beta_limit", {"istell": 0, "i_beta_component": 0}, {"beta_limited": "beta_total_vol_avg"}),
            ("constraint_24_beta_limit", {"istell": 0, "i_beta_component": 1}, {"beta_limited": "beta_thermal_vol_avg"}),
            ("constraint_24_thermal_and_beam", {"istell": 0, "i_beta_component": 2}, {}),
            ("constraint_24_beta_limit", {"istell": 0, "i_beta_component": 3}, {"beta_limited": "beta_toroidal_vol_avg"})),
    ),
    "test_constraints::TestConstraint28": Split(
        outputs=CON_OUT,
        calls=_constraint(28, ("constraint_28_non_ignited", {"i_plasma_ignited": 0}, {})),
    ),
    "test_constraints::TestConstraint43": Split(
        outputs=CON_OUT,
        calls=_constraint(43,
            ("constraint_43_copper", {"i_tf_sup": 0}, {}),
            ("constraint_43_other", {"i_tf_sup": 1}, {})),
    ),
    "test_constraints::TestConstraint44": Split(
        outputs=CON_OUT,
        calls=_constraint(44,
            ("constraint_44_copper", {"i_tf_sup": 0}, {}),
            ("constraint_44_other", {"i_tf_sup": 1}, {})),
    ),
    "test_constraints::TestConstraint68": Split(
        outputs=CON_OUT,
        calls=_constraint(68,
            ("constraint_68_fixed_q95", {"i_q95_fixed": 1}, {}),
            ("constraint_68_computed_q95", {"i_q95_fixed": 0}, {})),
    ),
    "test_constraints::TestConstraint72": Split(
        outputs=CON_OUT,
        calls=_constraint(72,
            ("constraint_72_bucked", {"i_tf_bucking": 2, "i_tf_inside_cs": 0}, {}),
            ("constraint_72_free", {"i_tf_bucking": 1, "i_tf_inside_cs": 0}, {})),
    ),
    "test_constraints::TestConstraint85": Split(
        outputs=CON_OUT,
        calls=_constraint(85,
            ("constraint_85_lifetime", {"i_cp_lifetime": 0}, {"cplife_bound": "cplife_input"}),
            ("constraint_85_lifetime", {"i_cp_lifetime": 1}, {"cplife_bound": "life_div_fpy"}),
            ("constraint_85_lifetime", {"i_cp_lifetime": 2}, {"cplife_bound": "life_blkt_fpy"}),
            ("constraint_85_lifetime", {"i_cp_lifetime": 3}, {"cplife_bound": "life_plant"})),
    ),
    "test_constraints::TestConstraint91": Split(
        outputs=CON_OUT,
        calls=_constraint(91,
            ("constraint_91_non_ignited", {"i_plasma_ignited": 0}, {}),
            ("constraint_91_ignited", {"i_plasma_ignited": 1}, {})),
    ),
    "test_objectives::TestObjectiveMetric7": Split(
        outputs=("objective_metric_7",),
        calls=(
            Call(OBJ + "objective_metric_7_direct", ("objective_metric_7",), when={"ireactor": 0}),
            Call(OBJ + "objective_metric_7_reactor", ("objective_metric_7",), when={"ireactor": 1}),
        ),
    ),
    "test_objectives::TestObjectiveMetric15": Split(
        outputs=("objective_metric_15",),
        calls=(Call(OBJ + "objective_metric_15_modelled", ("objective_metric_15",)),),
    ),
    "test_build::TestRippleSuperconducting": Split(
        outputs=("ripple_b_tf_plasma_edge", "r_tf_outboard_midmin"),
        calls=(Call(BUILD + "plasma_outboard_edge_toroidal_ripple_fitted", ("ripple_b_tf_plasma_edge", "r_tf_outboard_midmin"),
                    args={"dx_tf_wp_conductor_max": "dx_tf_wp_conductor_max"}),),
        derived={"dx_tf_wp_conductor_max": _dx_tf_wp_conductor_max},
    ),
}
