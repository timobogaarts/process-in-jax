"""Plant buildings and envelope nodes."""

import equinox as eqx
from cottax.assemblies.jax import Explicit, V

from processax.process.graphs.paths import (
    buildings,
)
from processax.process.models.buildings.buildings import (
    bldgs_sizes_hcd_hall_neutral_beam,
    bldgs_sizes_hcd_hall_other,
    calculate_bldgs_from_elements,
    calculate_bldgs_sizes,
    calculate_tf_coil_envelope,
    tf_inboard_hotcell_thickness,
)

TfCoilEnvelope = buildings.function(
    calculate_tf_coil_envelope,
    "tfro",
    "tfri",
    "tf_radial_dim",
    "tf_vertical_dim",
    "tfmtn",
)


Bldgs = buildings.function(
    calculate_bldgs_from_elements,
    "cryvol",
    "volrci",
    "rbvol",
    "rmbvol",
    "wsvol",
    "elevol",
    "wrbi",
    "a_plant_floor_effective",
    "admvol",
    "shovol",
    "convol",
    "volnucb",
)


# Buildings sizes (`i_bldgs_size = 1`): what the heating and current drive adds to the plant, by whether it is neutral
# beams, then the sizes from it.
HCD_HALL  = ("dl_reactor_hall_hcd", "dw_reactor_hall_hcd", "hcd_building_vol")
BldgsSizesFromHcdHall = buildings.function(
    calculate_bldgs_sizes,
    "reactor_hall_l",
    "reactor_hall_w",
    "reactor_hall_h",
    "a_plant_floor_effective",
    "volnucb",
)


class BldgsSizes(eqx.Module):
    """The buildings sizes: the heating and current drive's share of the reactor hall, and the sizes from it."""

    hcd_hall: Explicit
    sizes:    Explicit = BldgsSizesFromHcdHall


BldgsSizesNeutralBeam = BldgsSizes( hcd_hall=buildings.function(bldgs_sizes_hcd_hall_neutral_beam, *HCD_HALL))
BldgsSizesOtherHcd    = BldgsSizes( hcd_hall=buildings.function(bldgs_sizes_hcd_hall_other,        *HCD_HALL))


TfInboardHotcellResistive        = buildings.function(tf_inboard_hotcell_thickness, "dr_tf_inboard_hotcell",
                                                      reads={"dr": V.build.r_cp_top})
TfInboardHotcellSuperconducting  = buildings.function(tf_inboard_hotcell_thickness, "dr_tf_inboard_hotcell",
                                                      reads={"dr": V.build.dr_tf_inboard})
