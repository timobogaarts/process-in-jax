"""Plasma composition and effective-charge ionisation nodes."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import impurity_radiation, physics
from processax.process.models.physics.composition import (
    H_INDEX,
    HE_INDEX,
    effective_charge_ionisation_profiles_from_indexed_impurities,
    nd_beam_ions_from_fraction,
    nd_beam_ions_ignited,
    plasma_composition_elements,
    stack_heavy_impurity_fractions,
)


# The species a machine states, each a place a design variable may hold, stacked once; the composition computes H and He from the stack.
HeavyImpurityFractions = impurity_radiation.function(
    stack_heavy_impurity_fractions,
    "f_nd_impurity_electron_heavy",
    reads={f"f_nd_impurity_electron_array_{i}": V.impurity_radiation.f_nd_impurity_electron_array[i] for i in range(2, 14)},
)


_COMPOSITION_OUTPUTS = (
    "nd_plasma_alphas_thermal_vol_avg",
    "nd_plasma_protons_vol_avg",
    "nd_plasma_fuel_ions_vol_avg",
    V.impurity_radiation.f_nd_impurity_electron_array[H_INDEX],
    V.impurity_radiation.f_nd_impurity_electron_array[HE_INDEX],
    "nd_plasma_impurities_vol_avg",
    "nd_plasma_ions_total_vol_avg",
    "f_nd_plasma_carbon_electron",
    "f_nd_plasma_oxygen_electron",
    "f_nd_plasma_iron_argon_electron",
    "n_charge_plasma_effective_vol_avg",
    "f_alpha_electron",
    "f_alpha_ion",
    "m_fuel_amu",
    "m_beam_amu",
    "m_ions_total_amu",
    "n_charge_plasma_effective_mass_weighted_vol_avg",
)

_COMPOSITION_READS = {"f_nd_impurity_electron_array": V.impurity_radiation.f_nd_impurity_electron_heavy}


# The beam-ion density: ignited (no beams) or not.
NdBeamIonsIgnited      = physics.function(nd_beam_ions_ignited,       "nd_beam_ions")
NdBeamIonsFromFraction = physics.function(nd_beam_ions_from_fraction, "nd_beam_ions")


PlasmaComposition = physics.function(plasma_composition_elements, *_COMPOSITION_OUTPUTS, reads=_COMPOSITION_READS)


CalculateEffectiveChargeIonisationProfiles = physics.function(
    effective_charge_ionisation_profiles_from_indexed_impurities,
    "n_charge_plasma_effective_profile",
    V.impurity_radiation.n_charge_impurity_profile,
    reads={
        "f_nd_impurity_electron_array_0": V.impurity_radiation.f_nd_impurity_electron_array[H_INDEX],
        "f_nd_impurity_electron_array_1": V.impurity_radiation.f_nd_impurity_electron_array[HE_INDEX],
    },
)
