"""Plant availability and component lifetimes: the `avail()`, `avail_2` (MORRIS) and `avail_st` (ST) models."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import costs, fwbs
from processax.process.models.availability.availability import (
    blanket_lifetime_fpy_simple_displacements_per_atom,
    blanket_lifetime_fpy_simple_neutron_fluence,
    calculate_avail_2,
    calculate_avail_displacements_per_atom,
    calculate_avail_neutron_fluence,
    calculate_avail_st,
    calculate_cp_lifetime_resistive,
    calculate_cp_lifetime_superconducting,
    calculate_cplife_lifetime_adjustment,
    calculate_ward_taylor_availability,
)


# Centrepost lifetime, by TF conductor; a spherical tokamak adjusts it for the availability.
CpLifetimeSuperconducting = costs.function(calculate_cp_lifetime_superconducting, V.costs.cplife_unadjusted)
CpLifetimeResistive       = costs.function(calculate_cp_lifetime_resistive,       V.costs.cplife_unadjusted)
CplifeAdjusted = costs.function(
    calculate_cplife_lifetime_adjustment,
    "cplife",
    reads={"cplife": V.costs.cplife_unadjusted},
)


WardTaylorAvailability = costs.function(
    calculate_ward_taylor_availability,
    "f_t_plant_available",
)


# `avail()`, by blanket-lifetime model.
AVAIL_OUT                 = ("life_blkt_fpy", V.costs.life_div_fpy, V.costs.bktcycles, V.costs.cpfact, V.costs.life_hcd_fpy)
AvailNeutronFluence       = fwbs.function(calculate_avail_neutron_fluence,        *AVAIL_OUT)
AvailDisplacementsPerAtom = fwbs.function(calculate_avail_displacements_per_atom, *AVAIL_OUT)


# `avail_2` and `avail_st`, from the unadjusted blanket lifetime, by blanket-lifetime model.
BlanketLifetimeSimpleNeutronFluence = fwbs.function(
    blanket_lifetime_fpy_simple_neutron_fluence, V.fwbs.life_blkt_fpy_unadjusted
)
BlanketLifetimeSimpleDisplacementsPerAtom = fwbs.function(
    blanket_lifetime_fpy_simple_displacements_per_atom, V.fwbs.life_blkt_fpy_unadjusted
)
LIFETIMES_OUT = (
    V.fwbs.life_blkt_fpy,
    "life_div_fpy",
    "life_hcd_fpy",
    "t_plant_operational_total_yrs",
    "f_t_plant_available",
    "cpfact",
)
Avail2 = costs.function(calculate_avail_2, *LIFETIMES_OUT, reads={"life_blkt_fpy": V.fwbs.life_blkt_fpy_unadjusted})
AvailSt = costs.function(
    calculate_avail_st,
    *LIFETIMES_OUT,
    reads={"life_blkt_fpy": V.fwbs.life_blkt_fpy_unadjusted, "cplife": V.costs.cplife_unadjusted},
)
