"""Power contracts (see `splits.py`): the component thermal powers, from one switched function to its variants.

Upstream's `i_shld_primary_heat` is a 0/1 input (`choices=[0, 1]`) the recorder fuzzed as a fraction: an input PROCESS
rejects, so no sample is evidence for either shield-heat variant and all are dropped.
A pass-through arm (an input returned unchanged: `secondary_cycle_liq == 2`, `qnuc` when it is not computed) is no
function's evidence, and the aluminium TF coil (`i_tf_sup == 2`) has no variant: those samples are dropped.
"""
from splits import M, Call, Split

TC  = M + "power.thermal_cryo:"
KEY = "power/test_thermal_cryo::TestComponentThermalPowers::"

OWNED_OUT = (
    "p_fw_blkt_coolant_pump_elec_mw", "p_shld_coolant_pump_elec_mw", "p_div_coolant_pump_elec_mw",
    "p_blkt_breeder_pump_elec_mw", "p_coolant_pump_total_mw", "p_coolant_pump_elec_total_mw",
    "p_coolant_pump_loss_total_mw", "p_hcd_electric_loss_mw", "p_blkt_liquid_breeder_heat_deposited_mw",
    "p_fw_blkt_heat_deposited_mw", "p_fw_heat_deposited_mw", "p_blkt_heat_deposited_mw", "p_shld_heat_deposited_mw",
    "p_div_heat_deposited_mw", "p_plant_primary_heat_mw", "p_div_secondary_heat_mw", "i_div_primary_heat",
    "f_p_div_primary_heat", "p_shld_secondary_heat_mw", "p_hcd_secondary_heat_mw", "n_primary_heat_exchangers",
)
BLANKET = ("p_blkt_liquid_breeder_heat_deposited_mw", "p_fw_blkt_heat_deposited_mw")
PRIMARY = ("p_plant_primary_heat_mw", "p_div_secondary_heat_mw")
PUMP    = {"p_fw_blkt_coolant_pump_mw": "pump"}  # what the pumping variant (or the mechanical model) supplies
CRYO_OUT  = ("helpow", "p_cryo_plant_electric_mw", "helpow_cryal", "cryo_cool_req", "qss_out", "qac_out", "qcl_out",
             "qmisc_out", "qnuc_out")
Q_LOADS   = ("qss_out", "qac_out", "qcl_out", "qmisc_out")
PLANT     = ("helpow", "p_cryo_plant_electric_mw", "helpow_cryal", "cryo_cool_req")
CRYO_ARGS = {"qss": "qss_out", "qac": "qac_out", "qcl": "qcl_out", "qmisc": "qmisc_out", "qnuc": "qnuc_out"}
EP        = M + "power.electric_production:"
PLANT_OUT = ("p_cp_coolant_pump_elec_mw", "p_plant_electric_base_total_mw", "fachtmw", "p_plant_core_systems_elec_mw",
             "p_plant_secondary_heat_mw", "p_plant_electric_gross_mw_out", "p_turbine_loss_mw",
             "p_plant_electric_recirc_mw", "p_plant_electric_net_mw_out", "f_p_plant_electric_recirc", "energy_made_kwh",
             "energy_made_mj", "p_plant_electric_base_total_profile_mw", "p_plant_electric_gross_profile_mw",
             "p_plant_electric_net_profile_mw", "p_hcd_electric_total_profile_mw",
             "p_coolant_pump_elec_total_profile_mw", "p_tf_electric_supplies_profile_mw",
             "p_pf_electric_supplies_profile_mw", "vachtmw_profile_mw", "p_tritium_plant_electric_profile_mw",
             "p_cryo_plant_electric_profile_mw", "p_fusion_total_profile_mw")
PRODUCED  = tuple(o for o in PLANT_OUT if o not in ("p_cp_coolant_pump_elec_mw", "p_plant_electric_gross_mw_out"))

SPLITS = {
    KEY + "calculate_component_thermal_powers_owned->" + ",".join(OWNED_OUT): Split(
        outputs=OWNED_OUT,
        derived={
            "pump": lambda e: (e["p_fw_coolant_pump_mw"] + e["p_blkt_coolant_pump_mw"]
                               if e["i_p_coolant_pumping"] in (0, 1) else e["p_fw_blkt_coolant_pump_mw"]),
            "p_fw_div_heat_deposited_mw": lambda e: e["p_fw_heat_deposited_mw"] + e["p_div_heat_deposited_mw"],
        },
        calls=(
            Call(TC + "coolant_pump_powers", OWNED_OUT[:8], args=PUMP),
            Call(TC + "blanket_heat_solid_breeder",  BLANKET, args=PUMP, when={"i_blkt_dual_coolant": 0}),
            Call(TC + "blanket_heat_liquid_breeder", BLANKET, args=PUMP, when={"i_blkt_dual_coolant": 1}),
            Call(TC + "blanket_heat_dual_coolant",   BLANKET, args=PUMP, when={"i_blkt_dual_coolant": 2}),
            Call(TC + "component_heat_deposited", OWNED_OUT[10:14]),
            Call(TC + "calculate_p_fw_div_heat_deposited_mw_summed", ("p_fw_div_heat_deposited_mw",),
                 when={"i_p_coolant_pumping": (0, 1, 2)}),
        ),
    ),
    KEY + "calculate_p_fw_blkt_coolant_pump_mw->p_fw_blkt_coolant_pump_mw_out": Split(
        outputs=("p_fw_blkt_coolant_pump_mw_out",),
        calls=(Call(TC + "calculate_p_fw_blkt_coolant_pump_mw_summed", ("p_fw_blkt_coolant_pump_mw_out",),
                    when={"i_p_coolant_pumping": (0, 1)}),),
    ),
    KEY + "calculate_p_fw_div_heat_deposited_mw->p_fw_div_heat_deposited_mw_out": Split(  # covered from the owned contract
        outputs=("p_fw_div_heat_deposited_mw_out",), calls=(),
    ),
    # the shield-heat contracts: every sample has a fractional `i_shld_primary_heat`, an input PROCESS rejects
    **{KEY + key: Split(outputs=(), calls=()) for key in (
        "primary_heat_divertor_secondary_shield_primary->p_plant_primary_heat_mw,p_div_secondary_heat_mw",
        "primary_heat_divertor_primary_shield_primary->p_plant_primary_heat_mw,p_div_secondary_heat_mw",
        "secondary_heat_shield_secondary->f_p_div_primary_heat,p_shld_secondary_heat_mw,p_hcd_secondary_heat_mw,"
        "n_primary_heat_exchangers",
    )},
    "power/test_thermal_cryo::TestPlantThermalEfficiency2": Split(
        outputs=("etath_liq_out", "temp_turbine_coolant_in_out"),
        calls=(
            Call(TC + "etath_liq_supercritical_co2", ("etath_liq_out",), when={"secondary_cycle_liq": 4}),
            Call(TC + "temp_turbine_coolant_in_from_liquid_breeder", ("temp_turbine_coolant_in_out",),
                 when={"secondary_cycle_liq": 4}),
        ),
    ),
    "power/test_thermal_cryo::TestCryoLoads": Split(
        outputs=CRYO_OUT,
        calls=(
            Call(TC + "calculate_cryo_qnuc_when_computed", ("qnuc_out",), when={"inuclear": 0, "i_tf_sup": 1}),
            Call(TC + "calculate_cryo_q_loads_superconducting_tf", Q_LOADS, args={"qnuc": "qnuc_out"},
                 when={"i_tf_sup": 1}),
            Call(TC + "calculate_cryo_q_loads_resistive_tf", Q_LOADS, args={"qnuc": "qnuc_out"},
                 when={"i_tf_sup": 0, "i_pf_conductor": 0}),
            Call(TC + "calculate_cryo_plant_loads_active", PLANT, args=CRYO_ARGS, when={"i_tf_sup": 1}),
            Call(TC + "calculate_cryo_plant_loads_active", PLANT, args=CRYO_ARGS, when={"i_tf_sup": 0, "i_pf_conductor": 0}),
            Call(TC + "calculate_cryo_plant_loads_inactive", PLANT, when={"i_tf_sup": 0, "i_pf_conductor": 1}),
        ),
    ),
    "power/test_thermal_cryo::TestCryo::calculate_cryo_qnuc->qnuc_out": Split(
        outputs=("qnuc_out",),
        calls=(Call(TC + "calculate_cryo_qnuc_when_computed", ("qnuc_out",), when={"inuclear": 0, "i_tf_sup": 1}),),
    ),
    "power/test_thermal_cryo::TestCryo::calculate_cryo_q_loads->qss,qac,qcl,qmisc": Split(
        outputs=("qss", "qac", "qcl", "qmisc"),
        calls=(
            Call(TC + "calculate_cryo_q_loads_superconducting_tf", ("qss", "qac", "qcl", "qmisc"), when={"i_tf_sup": 1}),
            Call(TC + "calculate_cryo_q_loads_resistive_tf", ("qss", "qac", "qcl", "qmisc"), when={"i_tf_sup": 0}),
        ),
    ),
    "power/test_electric_production::TestPlantElectricProduction::calculate_plant_electric_production_reactor->"
    + ",".join(PLANT_OUT) + "[ireactor=1]": Split(
        outputs=PLANT_OUT,
        calls=(Call(EP + "calculate_plant_electric_production", PRODUCED),),
    ),
}
