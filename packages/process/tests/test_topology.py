"""The per-coil arrays a machine's values state have the length its PF coil topology implies."""

import json
from pathlib import Path

import pytest

from processax.process import study

EXAMPLES  = Path(__file__).resolve().parents[3] / "examples"
PER_COIL  = ("c_pf_coil_turn_peak_input", "f_a_pf_coil_void", "j_pf_coil_wp_peak")  # PF coils, then the CS if any
PER_GROUP = ("rref", "zref")                                                        # one entry per coil group
TOKAMAKS  = sorted(path.stem for path in EXAMPLES.glob("*.py") if study.load(path).state.pf_coil.topology is not None)


@pytest.mark.parametrize("name", TOKAMAKS)
def test_per_coil_arrays_match_topology(name):
    configuration = study.load(EXAMPLES / f"{name}.py")
    topology      = configuration.state.pf_coil.topology
    stated        = json.loads((EXAMPLES / f"{name}.json").read_text()).get("pf_coil", {})
    for field in PER_COIL:
        if field in stated:
            assert len(stated[field]) == topology.n_cs_pf_coils, (field, len(stated[field]), topology.n_cs_pf_coils)
    for field in PER_GROUP:
        if field in stated:
            assert len(stated[field]) == topology.n_pf_coil_groups, (field, len(stated[field]), topology.n_pf_coil_groups)
