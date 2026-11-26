"""Splits of the tfcoil reference contracts that run an adapter (`reference/tfcoil.json`), see `convert.py`.

Each adapter's top-level outputs are named as the processax graph names them (`graphs/tfcoil/*.py`). An adapter that
returns one value twice (the temperature-margin pair) records the one value its model function returns; the second
name is not recorded by any call.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from splits import M, Call, Split

from processax.process.graphs.tfcoil.superconducting import _RIPPLE_FIT_COEFFICIENTS

_FIXTURES = pathlib.Path(__file__).resolve().parents[2] / "packages/process/tests/reference/fixtures.json"

TF = M + "tfcoil."

# The CICC family's outputs: the shared tail of `cicc_superconductor_properties` plus the critical-surface constants.
CICC_OUT = ("j_tf_wp_critical", "j_crit_str_tf", "f_c_tf_turn_operating_critical", "j_tf_coil_turn",
            "j_tf_superconductor", "c_tf_turn_cables_critical", "j_tf_superconductor_critical",
            "b_tf_superconductor_critical_zero_temp_strain", "temp_tf_superconductor_critical_zero_field_strain")
# The tape (CroCo) family's outputs: the shared tail of `_croco_superconductor_properties` plus the critical-surface
# constants; its sixth and seventh entries are the two spellings of the strand critical current.
CROCO_OUT = ("j_tf_wp_critical", "j_crit_str_tf", "f_c_tf_turn_operating_critical", "j_tf_coil_turn",
             "j_tf_superconductor", "cur_tf_turn_croco_strand_critical", "c_tf_turn_cables_critical",
             "j_tf_superconductor_critical", "b_tf_superconductor_critical_zero_temp_strain",
             "temp_tf_superconductor_critical_zero_field_strain")
MARGIN_OUT = ("temp_tf_superconductor_margin", "temp_margin")
RIPPLE_OUT = ("tf_fit_t", "tf_fit_z", "f_b_tf_inboard_peak_ripple_symmetric", "b_tf_inboard_peak_with_ripple")


def _strain(env):
    """The strain of the strained arms: the strand's, or the winding pack's `str_wp` when `i_str_wp` is set."""
    return env["str_tf_con_res"] if env["i_str_wp"] == 0 else env["str_wp"]


def _helium(field):
    """Helium `field` (`den` or `cp`) at the sample's quench nodes, as the recorder stored it in `fixtures.json`."""
    def value(env):
        key = f"{env['temp_he_peak']!r}|{env['temp_quench_max']!r}"
        return np.asarray(json.loads(_FIXTURES.read_text())["helium_properties_at_quench_nodes"][key][field])
    return value


SPLITS = {
    "tfcoil/test_croco::TestTfCrocoSuperconductorProperties": Split(
        outputs=CROCO_OUT,
        derived={"strain": _strain},
        calls=(
            Call(TF + "croco:croco_superconductor_properties_gl_rebco", CROCO_OUT,
                 when={"i_tf_superconductor": 8}),
            Call(TF + "croco:croco_superconductor_properties_hijc_rebco", CROCO_OUT,
                 when={"i_tf_superconductor": 9}),
        ),
    ),
    "tfcoil/test_quench::TestJTfWpQuenchHeatMax": Split(
        outputs=("j_tf_wp_quench_heat_max",),
        calls=(
            Call(TF + "quench:j_tf_wp_quench_heat_max", ("j_tf_wp_quench_heat_max",),
                 args={"den_helium_at_nodes": _helium("den"), "cp_helium_at_nodes": _helium("cp")}),
        ),
    ),
    "tfcoil/test_superconducting::TestCalculateSuperconductorTemperatureMargin": Split(
        outputs=MARGIN_OUT,
        calls=(
            Call(TF + "superconducting:temperature_margin_itersc", MARGIN_OUT[:1],
                 args={"b_c20max": "bc20m", "temp_c0max": "tc0m"}, when={"i_tf_superconductor": 1}),
            Call(TF + "superconducting:temperature_margin_lubell_nbti", MARGIN_OUT[:1],
                 args={"b_c20max": "bc20m", "temp_c0max": "tc0m"}, when={"i_tf_superconductor": 3}),
            Call(TF + "superconducting:temperature_margin_itersc", MARGIN_OUT[:1],
                 args={"b_c20max": "bc20m", "temp_c0max": "tc0m"}, when={"i_tf_superconductor": 4}),
            Call(TF + "superconducting:temperature_margin_wst_nb3sn", MARGIN_OUT[:1],
                 args={"b_c20max": "bc20m", "temp_c0max": "tc0m"}, when={"i_tf_superconductor": 5}),
            Call(TF + "croco:temperature_margin_gl_rebco", MARGIN_OUT[:1],
                 args={"b_c20max": "bc20m", "temp_c0max": "tc0m"}, when={"i_tf_superconductor": 8}),
            Call(TF + "croco:temperature_margin_hijc_rebco", MARGIN_OUT[:1],
                 args={"b_c20max": "bc20m", "temp_c0max": "tc0m", "dr_hts_tape": "dr_tf_hts_tape",
                       "dx_hts_tape_rebco": "dx_tf_hts_tape_rebco", "dx_hts_tape_total": "dx_tf_hts_tape_total"},
                 when={"i_tf_superconductor": 9}),
        ),
    ),
    "tfcoil/test_superconducting::TestCiccSuperconductorPropertiesIterNb3sn": Split(
        outputs=CICC_OUT,
        calls=(
            Call(TF + "superconducting:cicc_superconductor_properties_itersc", CICC_OUT,
                 args={"b_c20max": 32.97, "temp_c0max": 16.06}),
        ),
    ),
    "tfcoil/test_superconducting::TestCiccSuperconductorPropertiesUserDefinedNb3sn": Split(
        outputs=CICC_OUT,
        calls=(
            Call(TF + "superconducting:cicc_superconductor_properties_itersc", CICC_OUT,
                 args={"b_c20max": "bcritsc", "temp_c0max": "tcritsc"}),
        ),
    ),
    "tfcoil/test_superconducting::TestPeakBTfInboardWithRipple16Coils": Split(
        outputs=RIPPLE_OUT,
        calls=(
            Call(TF + "superconducting:peak_b_tf_inboard_with_ripple_kovari", RIPPLE_OUT,
                 args={"coefficients": _RIPPLE_FIT_COEFFICIENTS[16]}),
        ),
    ),
    "tfcoil/test_superconducting::TestTemperatureMarginIterNb3sn": Split(
        outputs=MARGIN_OUT,
        calls=(
            Call(TF + "superconducting:temperature_margin_itersc", MARGIN_OUT[:1]),
        ),
    ),
    "tfcoil/test_superconducting::TestTemperatureMarginOldLubellNbti": Split(
        outputs=MARGIN_OUT,
        calls=(
            Call(TF + "superconducting:temperature_margin_lubell_nbti", MARGIN_OUT[:1], args={"c0": 1e10}),
        ),
    ),
    "tfcoil/test_superconducting::TestTemperatureMarginWstNb3sn": Split(
        outputs=MARGIN_OUT,
        calls=(
            Call(TF + "superconducting:temperature_margin_wst_nb3sn", MARGIN_OUT[:1]),
        ),
    ),
    "tfcoil/test_superconducting::TestTfCableInConduitSuperconductorProperties": Split(
        outputs=CICC_OUT,
        derived={"strain": _strain},
        calls=(
            Call(TF + "superconducting:cicc_superconductor_properties_itersc", CICC_OUT,
                 args={"b_c20max": 32.97, "temp_c0max": 16.06}, when={"i_tf_superconductor": 1}),
            Call(TF + "superconducting:cicc_superconductor_properties_lubell_nbti", CICC_OUT,
                 when={"i_tf_superconductor": 3}),
            Call(TF + "superconducting:cicc_superconductor_properties_itersc", CICC_OUT,
                 args={"b_c20max": "bcritsc", "temp_c0max": "tcritsc"}, when={"i_tf_superconductor": 4}),
            Call(TF + "superconducting:cicc_superconductor_properties_wst_nb3sn", CICC_OUT,
                 when={"i_tf_superconductor": 5}),
            Call(TF + "superconducting:cicc_superconductor_properties_durham_nbti", CICC_OUT,
                 when={"i_tf_superconductor": 7}),
        ),
    ),
}
