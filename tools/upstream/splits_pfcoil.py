"""PF-coil reference contracts, split into processax's own functions (see `convert.py`).

Not split, because a call takes a `topology` that the reference format cannot hold (a `PFCoilTopology`, not a
number or array), and `convert.py` needs every parameter supplied:
`_ported_pf_volt_seconds_no_central_solenoid` (its only call takes `topology`). Calls of the PF-coil chains
that take `topology`, or whose inputs or outputs are not recorded by the chain (the group positions, the CS
geometry, the CS sizes, the turn currents), are left out as well; the chains convert what is recordable.
"""
from __future__ import annotations

import numpy as np

from processax.process.models.pfcoil import REFERENCE_TOPOLOGY
from splits import M, Call, Split

N_CS_PF_COILS = REFERENCE_TOPOLOGY.n_cs_pf_coils  # the reference layout's PF coils plus the CS
PLASMA_INDEX  = REFERENCE_TOPOLOGY.plasma_index

PFC = M + "pfcoil."

# `_ported_pf_coil_chain` and `_ported_pf_coil_chain_no_central_solenoid`: the adapters' top-level outputs, in return order.
CHAIN_OUT = (
    "m_pf_coil_conductor_total", "m_pf_coil_structure_total", "r_pf_coil_outer", "m_pf_coil_conductor",
    "m_pf_coil_structure", "pfcaseth", "m_pf_coil_max", "ricpf", "a_cs_steel_poloidal", "a_cs_cable_space",
    "r_pf_coil_outer_max", "n_pf_coil_turns", "r_pf_coil_inner", "z_pf_coil_upper", "z_pf_coil_lower",
    "r_pf_coil_middle", "z_pf_coil_middle", "ccl0", "ccls", "ssq0", "b_plasma_vertical_required",
    "f_j_cs_start_end_flat_top", "c_start", "c_flat", "c_end", "c_peak", "b_pf_coil_peak", "bpf2",
    "r_pf_outside_tf_midplane", "a_cs_poloidal", "dz_cs_full", "c_pf_coil_turn",
)
NO_CS_OUT = (
    "m_pf_coil_conductor_total", "m_pf_coil_structure_total", "m_pf_coil_conductor", "m_pf_coil_structure",
    "pfcaseth", "m_pf_coil_max", "ricpf", "r_pf_coil_outer_max", "n_pf_coil_turns", "r_pf_coil_inner",
    "r_pf_coil_outer", "z_pf_coil_upper", "z_pf_coil_lower", "r_pf_coil_middle", "z_pf_coil_middle", "ccl0",
    "ccls", "ssq0", "b_plasma_vertical_required", "f_j_cs_start_end_flat_top", "c_start", "c_flat", "c_end",
    "c_peak", "f_c_peak_time", "b_pf_coil_peak", "bpf2", "r_pf_outside_tf_midplane",
)

# The first `N_CS_PF_COILS` rows of a PF-coil array: the CS coils' share of the chain's per-coil outputs.
CS_ROWS = {
    "n_pf_coil_turns_cs":    lambda env: env["n_pf_coil_turns"][:N_CS_PF_COILS],
    "r_pf_coil_inner_cs":    lambda env: env["r_pf_coil_inner"][:N_CS_PF_COILS],
    "r_pf_coil_outer_cs":    lambda env: env["r_pf_coil_outer"][:N_CS_PF_COILS],
    "z_pf_coil_upper_cs":    lambda env: env["z_pf_coil_upper"][:N_CS_PF_COILS],
    "z_pf_coil_lower_cs":    lambda env: env["z_pf_coil_lower"][:N_CS_PF_COILS],
}

MASSES_OUT = ("m_pf_coil_conductor", "m_pf_coil_structure", "pfcaseth", "m_pf_coil_conductor_total",
              "m_pf_coil_structure_total", "m_pf_coil_max", "ricpf", "a_cs_steel_poloidal", "a_cs_cable_space")

# `calculate_pf_coil_masses` on the chain's CS-coil rows (its layout is `test_reference.LAYOUT`).
CHAIN_MASSES = Call(
    PFC + "masses:calculate_pf_coil_masses", MASSES_OUT,
    args={
        "c_pf_cs_coils_peak_ma": "c_peak",
        "n_pf_coil_turns": "n_pf_coil_turns_cs",
        "r_pf_coil_inner": "r_pf_coil_inner_cs",
        "r_pf_coil_outer": "r_pf_coil_outer_cs",
        "z_pf_coil_upper": "z_pf_coil_upper_cs",
        "z_pf_coil_lower": "z_pf_coil_lower_cs",
    },
)

WAVEFORM_OUT = ("c_peak", "f_c_peak_time")
NO_CS_WAVEFORM = Call(
    PFC + "fields:calculate_coil_current_waveform", WAVEFORM_OUT,
    args={
        "c_pf_cs_coil_pulse_start_ma": "c_start",
        "c_pf_cs_coil_flat_top_ma": "c_flat",
        "c_pf_cs_coil_pulse_end_ma": "c_end",
    },
)


def _embed_cs_volt_seconds(env):
    """`_ported_pf_cs_volt_seconds`'s embedding of the free rows in the circuit block (PLASMA_INDEX + 1 square)."""
    ind = np.zeros((PLASMA_INDEX + 1, PLASMA_INDEX + 1))
    ind[PLASMA_INDEX, :N_CS_PF_COILS] = env["ind_plasma_row"]
    return ind


def _embed_cs_turns(env):
    c_turn = np.zeros((PLASMA_INDEX + 1, 6))
    c_turn[:N_CS_PF_COILS, :] = env["c_pf_coil_turn_rows"]
    return c_turn


SPLITS = {
    "pfcoil/test_masses::TestPFCoilChain": Split(
        outputs=CHAIN_OUT,
        calls=(CHAIN_MASSES,),
        derived=CS_ROWS,
        keep=True,
    ),
    "pfcoil/test_masses::TestPFCoilChainCsWstNb3Sn": Split(
        outputs=CHAIN_OUT,
        calls=(CHAIN_MASSES,),
        derived=CS_ROWS,
        keep=True,
    ),
    "pfcoil/test_volt_seconds::TestCalculatePfCsVoltSeconds": Split(
        outputs=("vs_cs_pf_total_burn", "vs_cs_pf_total_pulse"),
        calls=(
            Call(PFC + "volt_seconds:calculate_pf_cs_volt_seconds", ("vs_cs_pf_total_burn", "vs_cs_pf_total_pulse"),
                 args={"ind_pf_cs_plasma_mutual": "ind_pf_cs_plasma_mutual", "c_pf_coil_turn": "c_pf_coil_turn"}),
        ),
        derived={"ind_pf_cs_plasma_mutual": _embed_cs_volt_seconds, "c_pf_coil_turn": _embed_cs_turns},
    ),
}
