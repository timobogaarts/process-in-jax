"""How big each coil has to be, and what it weighs."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import pf_coil
from processax.process.models.pfcoil.masses import (
    calculate_pf_coil_masses_for_topology,
    calculate_pf_coil_masses_no_central_solenoid_for_topology,
    calculate_pf_coil_sizes,
    calculate_pf_coil_sizes_no_central_solenoid,
)

# Coil sizes, with and without a central solenoid.
PFCoilSizes = pf_coil.function(
    calculate_pf_coil_sizes,
    "n_pf_coil_turns",
    "r_pf_coil_inner",
    "r_pf_coil_outer",
    "z_pf_coil_upper",
    "z_pf_coil_lower",
    "r_pf_coil_outer_max",
)


PFCoilSizesNoCentralSolenoid = pf_coil.function(
    calculate_pf_coil_sizes_no_central_solenoid,
    "n_pf_coil_turns",
    "r_pf_coil_inner",
    "r_pf_coil_outer",
    "z_pf_coil_upper",
    "z_pf_coil_lower",
    "r_pf_coil_outer_max",
)


# Coil masses, with and without a central solenoid.
# Conductor densities are the PF and CS coils' superconductors'.
PFCoilMasses = pf_coil.function(
    calculate_pf_coil_masses_for_topology,
    "m_pf_coil_conductor",
    "m_pf_coil_structure",
    "pfcaseth",
    "m_pf_coil_conductor_total",
    "m_pf_coil_structure_total",
    "m_pf_coil_max",
    "ricpf",
    "a_cs_steel_poloidal",
    "a_cs_cable_space",
    reads={
        "b_pf_coil_peak": V.pf_coil.b_pf_coil_peak.pf,
        "bpf2": V.pf_coil.bpf2.pf,
        "den_pf_conductor": V.pf_coil.superconductor.den_superconductor,
        "den_cs_conductor": V.pf_coil.cs_superconductor.den_superconductor,
    },
)


PFCoilMassesNoCentralSolenoid = pf_coil.function(
    calculate_pf_coil_masses_no_central_solenoid_for_topology,
    "m_pf_coil_conductor",
    "m_pf_coil_structure",
    "pfcaseth",
    "m_pf_coil_conductor_total",
    "m_pf_coil_structure_total",
    "m_pf_coil_max",
    "ricpf",
    reads={
        "b_pf_coil_peak": V.pf_coil.b_pf_coil_peak.pf,
        "bpf2": V.pf_coil.bpf2.pf,
        "den_pf_conductor": V.pf_coil.superconductor.den_superconductor,
    },
)
