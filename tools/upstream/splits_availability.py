"""Availability contracts (see `splits.py`)."""
from splits import M, Call, Split

from processax.process.models.availability.availability import (
    _REF_DPA_FPY, _REF_FUSION_POWER_MW, calculate_cp_lifetime_resistive, calculate_cp_lifetime_superconducting)

AV  = M + "availability.availability:"
KEY = "test_availability::"

LIFETIMES = ("life_blkt_fpy", "life_div_fpy", "life_hcd_fpy", "cplife", "t_plant_operational_total_yrs",
             "f_t_plant_available", "cpfact")  # what TestAvail2 and TestAvailSt observe
AVAIL_OUT   = tuple(n + "_out" for n in LIFETIMES[:3]) + LIFETIMES[4:]
RAW_BLANKET = {"life_blkt_raw": lambda e: min(e["abktflnc"] / e["pflux_fw_neutron_mw"], e["life_plant"])}  # ibkt_life 0
NAMED       = {n: (lambda m: lambda e: e[m])(n) for n in LIFETIMES[:3]}

SPLITS = {
    KEY + "TestBlanketLifetimeFpySimple": Split(
        outputs=("life_blkt_fpy_out",),
        derived={"p_fusion_total_mw": lambda e: e["dpa_fpy"] / _REF_DPA_FPY * _REF_FUSION_POWER_MW},
        calls=(
            Call(AV + "blanket_lifetime_fpy_simple_neutron_fluence", ("life_blkt_fpy_out",), when={"ibkt_life": 0}),
            Call(AV + "blanket_lifetime_fpy_simple_displacements_per_atom", ("life_blkt_fpy_out",),
                 when={"ibkt_life": 1}),
        ),
    ),
    KEY + "TestUPlanned": Split(
        outputs=("u_planned", "life_blkt_fpy_out", "life_div_fpy_out", "life_hcd_fpy_out"),
        calls=(
            Call(AV + "calculate_u_planned", ("u_planned", "life_div_fpy_out"), args={"life_blkt_fpy": "life_blkt_fpy_out"}),
            Call(AV + "blanket_lifetime_fpy_simple_neutron_fluence", ("life_blkt_fpy_out",), when={"ibkt_life": 0}),
        ),
    ),
    KEY + "TestAvail2": Split(
        outputs=tuple(n + "_out" if n in NAMED else n for n in LIFETIMES),
        derived=RAW_BLANKET,
        calls=(Call(AV + "calculate_avail_2", AVAIL_OUT, args={"life_blkt_fpy": "life_blkt_raw"}, when={"ibkt_life": 0}),),
    ),
    KEY + "TestAvailSt": Split(
        outputs=tuple(n + "_out" if n in NAMED else n + "_st" if n == "cplife" else n for n in LIFETIMES),
        derived=RAW_BLANKET,
        calls=(Call(AV + "calculate_avail_st", AVAIL_OUT, args={"life_blkt_fpy": "life_blkt_raw"}, when={"ibkt_life": 0}),),
    ),
    KEY + "TestCplifeNext::calculate_cplife_superconducting->cplife_out[itart=1][i_tf_sup=1]": Split(
        outputs=("cplife_out",),
        derived={"cplife": lambda e: float(calculate_cp_lifetime_superconducting(
            e["neut_flux_cp"], e["flu_tf_neutron_fast_max"], e["life_plant"]))},
        calls=(Call(AV + "calculate_cplife_lifetime_adjustment", ("cplife_out",)),),
    ),
    KEY + "TestCplifeNext::calculate_cplife_resistive->cplife_out[itart=1][i_tf_sup=0]": Split(
        outputs=("cplife_out",),
        derived={"cplife": lambda e: float(calculate_cp_lifetime_resistive(
            e["cpstflnc"], e["pflux_fw_neutron_mw"], e["life_plant"]))},
        calls=(Call(AV + "calculate_cplife_lifetime_adjustment", ("cplife_out",)),),
    ),
}

AVAIL1_OUT = ("life_blkt_fpy_out", "life_div_fpy_out", "cplife_out", "bktcycles", "cpfact", "life_hcd_fpy_out")
AVAIL1     = tuple(n for n in AVAIL1_OUT if n != "cplife_out")
SPLITS |= {
    KEY + "TestAvail": Split(
        outputs=AVAIL1_OUT,
        calls=(
            Call(AV + "calculate_avail_neutron_fluence", AVAIL1, when={"ibkt_life": 0}),
            Call(AV + "calculate_avail_displacements_per_atom", AVAIL1, when={"ibkt_life": 1}),
        ),
    ),
    KEY + "TestBlanketLifetimeFpyAvail": Split(
        outputs=("life_blkt_fpy_out",),
        calls=(
            Call(AV + "blanket_lifetime_fpy_neutron_fluence", ("life_blkt_fpy_out",), when={"ibkt_life": 0}),
            Call(AV + "blanket_lifetime_fpy_displacements_per_atom", ("life_blkt_fpy_out",), when={"ibkt_life": 1}),
        ),
    ),
}
