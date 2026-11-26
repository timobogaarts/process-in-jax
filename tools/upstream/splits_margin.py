"""The temperature-margin contracts, once of the secant loop, now of the residual each family holds (`convert.py`): iterative contracts,
the solved margin and the family's residual; upstream's margins stay as `expected` and its residual is the family's at them."""
from __future__ import annotations

from splits import Call, Split

ADAPTERS = "adapters:"
MARGIN   = ("temp_tf_superconductor_margin",)
CS       = ("temp_cs_superconductor_margin",)

_TF_ARGS = {
    "j_tf_superconductor":                               "j_superconductor",
    "b_tf_inboard_peak_with_ripple":                     "b_tf_inboard_peak",
    "b_tf_superconductor_critical_zero_temp_strain":     "b_c20max",
    "temp_tf_superconductor_critical_zero_field_strain": "temp_c0max",
    "tftmp":                                             "temp_tf_coolant_peak_field",
    "str_wp":                                            "strain",
    "dr_tf_hts_tape":                                    "dr_hts_tape",
    "dx_tf_hts_tape_rebco":                              "dx_hts_tape_rebco",
    "dx_tf_hts_tape_total":                              "dx_hts_tape_total",
}


def _tf(family):
    return Split(outputs=MARGIN, calls=(Call(ADAPTERS + f"solved_tf_margin_{family}", MARGIN, args=_TF_ARGS, residual=ADAPTERS + f"residual_tf_margin_{family}"),))


def _cs(family):
    return Split(outputs=("margin",), calls=(Call(ADAPTERS + f"solved_cs_margin_{family}", CS, args={"str_cs_con_res": "strain"}, residual=ADAPTERS + f"residual_cs_margin_{family}"),), derived={"temp_cs_superconductor_margin": lambda env: env["margin"]})


_DISPATCH = "tfcoil/test_superconducting::TestCalculateSuperconductorTemperatureMargin::"

SPLITS = {
    "tfcoil/test_superconducting::TestTemperatureMarginIterNb3sn::temperature_margin_itersc->temp_tf_superconductor_margin":      _tf("iter_nb3sn"),
    "tfcoil/test_superconducting::TestTemperatureMarginWstNb3sn::temperature_margin_wst_nb3sn->temp_tf_superconductor_margin":    _tf("wst_nb3sn"),
    "tfcoil/test_superconducting::TestTemperatureMarginOldLubellNbti::temperature_margin_lubell_nbti->temp_tf_superconductor_margin": _tf("lubell_nbti"),
    "tfcoil/test_croco::TestDurhamRebcoCrocoTemperatureMargin":                                                                   _tf("gl_rebco"),
    "tfcoil/test_croco::TestHazeltonZhaiRebcoCrocoTemperatureMargin":                                                             _tf("hijc_rebco"),
    _DISPATCH + "temperature_margin_itersc->temp_tf_superconductor_margin[i_tf_superconductor=1]":                                _tf("iter_nb3sn"),
    _DISPATCH + "temperature_margin_itersc->temp_tf_superconductor_margin[i_tf_superconductor=4]":                                _tf("iter_nb3sn"),
    _DISPATCH + "temperature_margin_lubell_nbti->temp_tf_superconductor_margin[i_tf_superconductor=3]":                           _tf("lubell_nbti"),
    _DISPATCH + "temperature_margin_wst_nb3sn->temp_tf_superconductor_margin[i_tf_superconductor=5]":                             _tf("wst_nb3sn"),
    _DISPATCH + "temperature_margin_gl_rebco->temp_tf_superconductor_margin[i_tf_superconductor=8]":                              _tf("gl_rebco"),
    _DISPATCH + "temperature_margin_hijc_rebco->temp_tf_superconductor_margin[i_tf_superconductor=9]":                            _tf("hijc_rebco"),
    "pfcoil/test_superconductor::TestCSTemperatureMarginIterNb3Sn":                                                               _cs("iter_nb3sn"),
    "pfcoil/test_superconductor::TestCSTemperatureMarginWstNb3Sn":                                                                _cs("wst_nb3sn"),
}
