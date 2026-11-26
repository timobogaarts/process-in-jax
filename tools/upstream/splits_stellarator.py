"""Splits of the stellarator contracts that were recorded against adapters (see `convert.py`).

Each adapter's top-level outputs are named as its model functions return them; a switch branch becomes one Call per
branch. The two `TestDetailedPowerflowBlanketShieldPower` contracts (their adapters drop two outputs the reference never
recorded) are not split here.

The winding-pack crossing was an in-node solve; the graph holds `intersect_residual` and a driver answers it. Its contracts
are iterative: a test's solve of the residual (`adapters:solve_intersect`, and per material the intersect-inputs variant then
that solve), checked on the residual, with upstream's crossing as `expected`. The post-crossing sizing outputs of
`TestWindingPackTotalSize` go with it (an iterative contract checks only the solve), and so does the superconductor area
fraction, which no graph node writes.
"""
from __future__ import annotations

from splits import M, Call, Split

PP   = M + "stellarator.plasma_physics:"
DL   = M + "stellarator.density_limits:"
FWS1 = M + "stellarator.stellarator_fwbs_s1_s5:"
AD   = "adapters:"

ECRH_OUT     = ("dlimit_ecrh", "bt_max")
HEATING_OUT  = ("p_plasma_rad_mw", "psolradmw", "p_plasma_separatrix_mw", "p_fw_alpha_mw")
NEUTRON_OUT  = ("pflux_fw_neutron_mw",)
RADIATED_OUT = ("pflux_fw_rad_mw", "pflux_fw_rad_max_mw", "rad_fraction_total")
FW_OUT       = ("life_fw_fpy", "a_fw_inboard", "a_fw_outboard", "a_blkt_total_surface", "a_blkt_inboard_surface",
                "a_blkt_outboard_surface", "vol_blkt_inboard", "vol_blkt_outboard", "vol_blkt_total",
                "a_shld_total_surface", "a_shld_inboard_surface", "a_shld_outboard_surface", "vol_shld_total",
                "pnucloss", "wallpf")

ECRH_DENSITY = Split(
    outputs=ECRH_OUT,
    calls=(Call(DL + "calculate_ecrh_density_limit_parabolic", ECRH_OUT, when={"i_plasma_pedestal": 0}),),
)

HEATING = Split(
    outputs=HEATING_OUT,
    calls=(
        Call(PP + "calculate_heating_and_radiation_power_ignited", HEATING_OUT, when={"i_plasma_ignited": 1}),
        Call(PP + "calculate_heating_and_radiation_power_non_ignited", HEATING_OUT, when={"i_plasma_ignited": 0}),
    ),
)

NEUTRON_WALL = Split(
    outputs=NEUTRON_OUT,
    calls=(
        Call(PP + "calculate_neutron_wall_load_scaled_plasma_surface", NEUTRON_OUT,
             when={"i_pflux_fw_neutron": 1}),
        Call(PP + "calculate_neutron_wall_load_first_wall_area_pre_2014", NEUTRON_OUT,
             when={"i_pflux_fw_neutron": 0, "ipowerflow": 0}),
        Call(PP + "calculate_neutron_wall_load_first_wall_area_comprehensive_2014", NEUTRON_OUT,
             when={"i_pflux_fw_neutron": 0, "ipowerflow": 1}),
    ),
)

RADIATED_WALL = Split(
    outputs=RADIATED_OUT,
    calls=(
        Call(PP + "calculate_radiated_wall_load_scaled_plasma_surface", RADIATED_OUT,
             when={"i_pflux_fw_neutron": 1}),
        Call(PP + "calculate_radiated_wall_load_first_wall_area_pre_2014", RADIATED_OUT,
             when={"i_pflux_fw_neutron": 0, "ipowerflow": 0}),
        Call(PP + "calculate_radiated_wall_load_first_wall_area_comprehensive_2014", RADIATED_OUT,
             when={"i_pflux_fw_neutron": 0, "ipowerflow": 1}),
    ),
)

FW_BLANKET_SHIELD = Split(
    outputs=FW_OUT,
    calls=(
        Call(FWS1 + "calculate_fw_blanket_shield_geometry_no_powerflow", FW_OUT, when={"ipowerflow": 0}),
        Call(FWS1 + "calculate_fw_blanket_shield_geometry_with_powerflow", FW_OUT, when={"ipowerflow": 1}),
    ),
)

WINDING_PACK_OUT = ("b_tf_inboard_peak_symmetric", "dx_tf_wp_primary_toroidal", "dx_tf_wp_secondary_toroidal",
                    "dr_tf_wp_with_insulation", "j_tf_wp_out", "n_tf_coil_turns", "c_tf_turn", "a_tf_wp_conductor",
                    "a_tf_wp_extra_void", "a_tf_coil_wp_turn_insulation", "a_tf_wp_steel", "a_tf_wp_no_insulation",
                    "a_tf_wp_with_insulation", "fraction_area_superconductor_of_wp")
ORDINARY_SAMPLING = {"sample_lower_divisor": 40.0, "guess_divisor": 10.0}  # as `graphs/stellarator/coils/calculate.py` reads them

WINDING_PACK_TOTAL_SIZE = Split(
    outputs=WINDING_PACK_OUT,
    derived={"wp_width_r_min": lambda e: e["dr_tf_wp_with_insulation"]},  # the crossing, above the turn-size floor
    calls=tuple(
        Call(AD + f"solved_winding_pack_intersect_{material}", ("wp_width_r_min",), args=ORDINARY_SAMPLING,
             when={"i_tf_sc_mat": i}, residual=AD + f"residual_winding_pack_intersect_{material}")
        for i, material in ((1, "iter_nb3sn"), (5, "wst_nb3sn"), (7, "durham_nbti"))  # the materials recorded
    ),
)

INTERSECT = Split(
    outputs=("x",),
    calls=(Call(AD + "solve_intersect", ("x",), residual=AD + "residual_intersect"),),
)

SPLITS: dict[str, Split] = {
    "stellarator/test_density_limits::TestEcrhDensityLimit": ECRH_DENSITY,
    "stellarator/test_plasma_physics::TestHeatingAndRadiationPowerIgnited": HEATING,
    "stellarator/test_plasma_physics::TestHeatingAndRadiationPowerNonIgnited": HEATING,
    "stellarator/test_plasma_physics::TestNeutronWallLoadDetailedPowerflow": NEUTRON_WALL,
    "stellarator/test_plasma_physics::TestNeutronWallLoadDirect": NEUTRON_WALL,
    "stellarator/test_plasma_physics::TestNeutronWallLoadSimplePowerflow": NEUTRON_WALL,
    "stellarator/test_plasma_physics::TestRadiatedWallLoadAndFractionDetailedPowerflow": RADIATED_WALL,
    "stellarator/test_plasma_physics::TestRadiatedWallLoadAndFractionDirect": RADIATED_WALL,
    "stellarator/test_plasma_physics::TestRadiatedWallLoadAndFractionSimplePowerflow": RADIATED_WALL,
    "stellarator/test_stellarator_fwbs_s1_s5::TestFwBlanketShieldGeometry": FW_BLANKET_SHIELD,
    "stellarator/coils/test_calculate::TestWindingPackTotalSize": WINDING_PACK_TOTAL_SIZE,
    "stellarator/coils/test_coils::TestIntersect": INTERSECT,
    # the old config-table loader: a machine states its values (4ce6ebf), so no function of ours is evidenced
    "stellarator/test_preset_config::TestStellaratorMachineConfig": Split(outputs=(), calls=()),
}
