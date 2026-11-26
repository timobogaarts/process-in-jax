"""Buildings contracts (see `splits.py`): the buildings sizes, from one switched function to the HCD-hall variant and the sizes.

Upstream's `bldgs_sizes` branches on whether the primary heating is neutral beams. That is now a slot (`BldgsSizes.hcd_hall`)
whose two variants say what the heating adds: the reactor hall's extra length and width, or a separate heating building's
volume. The sizes read those three values. The recording holds only the sizes, so the variants' values are derived here with
the variants' own formula, and only `calculate_bldgs_sizes` is checked.
"""
from splits import M, Call, Split

B   = M + "buildings.buildings:"
OUT = ("reactor_hall_l", "reactor_hall_w", "reactor_hall_h", "a_plant_floor_effective", "volnucb")

SPLITS = {
    "test_buildings::TestBldgsSizes": Split(
        outputs=OUT,
        derived={
            "dl_reactor_hall_hcd": lambda e: (e["nbi_sys_l"] + e["reactor_clrnc"] + e["transp_clrnc"]
                                              if e["is_neutral_beam"] else 0.0),
            "dw_reactor_hall_hcd": lambda e: (e["nbi_sys_w"] + e["reactor_clrnc"] + e["transp_clrnc"]
                                              if e["is_neutral_beam"] else 0.0),
            "hcd_building_vol":    lambda e: (0.0 if e["is_neutral_beam"]
                                              else e["hcd_building_l"] * e["hcd_building_w"] * e["hcd_building_h"]),
        },
        calls=(Call(B + "calculate_bldgs_sizes", OUT),),
    ),
}
