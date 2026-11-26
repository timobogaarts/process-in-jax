"""Initial values the seed writes, as graph nodes."""

import dataclasses

import equinox as eqx
import jax.numpy as jnp
from cottax.assemblies.jax import Explicit

from processax.process.graphs.paths import build, pf_coil, physics, tfcoil

# What PROCESS's initialisation settles from the values a machine states: each rule is a variant node, the machine choosing it.


def _identity(value):
    return value


def _default_below(default):
    """A value PROCESS reads as `default` when it states the sentinel -1."""
    return lambda value: jnp.where(jnp.abs(value + 1.0) < 1e-6, default, value)


def _modulus_above_default(default):
    """A modulus up to 1e8 Pa is the default."""
    return lambda value: jnp.where(value > 1.0e8, value, default)


def _stated_as(scope, name, rule=_identity):
    return scope.function(rule, name, reads={"value": f"{name}_requested"})


# The cryoplant efficiency: the default (-1) is the conductor's.
TfCryoplantEfficiencySuperconducting = _stated_as(tfcoil, "eff_tf_cryo", _default_below(0.13))
TfCryoplantEfficiencyAluminium       = _stated_as(tfcoil, "eff_tf_cryo", _default_below(0.40))
TfCryoplantEfficiencyStated          = _stated_as(tfcoil, "eff_tf_cryo")

# The insulation's modulus: the default is the conductor's.
TfInsulationYoungsModulusOf20GPa  = _stated_as(tfcoil, "eyoung_ins", _modulus_above_default(20.0e9))
TfInsulationYoungsModulusOf2p5GPa = _stated_as(tfcoil, "eyoung_ins", _modulus_above_default(2.5e9))


def _conductor_modulus_off():
    return jnp.zeros(()), jnp.zeros(())


def _conductor_modulus_stated(eyoung_cond_axial, eyoung_cond_trans):
    return eyoung_cond_axial, eyoung_cond_trans


def _conductor_modulus_by_material(eyoung_superconductor_axial):
    """The superconductor's modulus, both ways."""
    return eyoung_superconductor_axial, eyoung_superconductor_axial


def _conductor_modulus_by_material_axial(eyoung_superconductor_axial):
    """The superconductor's modulus along the axis only."""
    return eyoung_superconductor_axial, jnp.zeros(())


# The conductor's moduli: none, as stated, or the TF coils' superconductor's.
_moduli                                 = ("eyoung_cond_axial", "eyoung_cond_trans")
TfConductorYoungsModulusOff             = tfcoil.function(_conductor_modulus_off, *_moduli)
TfConductorYoungsModulusStated          = tfcoil.function(_conductor_modulus_stated, *_moduli, reads={name: f"{name}_requested" for name in _moduli})
TfConductorYoungsModulusByMaterial      = tfcoil.function(_conductor_modulus_by_material, *_moduli)
TfConductorYoungsModulusByMaterialAxial = tfcoil.function(_conductor_modulus_by_material_axial, *_moduli)

# The PF coil resistivity as requested; with no node the machine states it (0 for a superconducting coil).
PfCoilResistivityStated = _stated_as(pf_coil, "rho_pf_coil")

# The beam fraction as requested; with no node the machine states it (0 unless the primary heating is a calculated neutral beam).
BeamElectronDensityFractionStated = _stated_as(physics, "f_nd_beam_electron")


def _double_null_upper_build(dz_shld_lower, dz_vv_lower):
    return dz_shld_lower, dz_vv_lower


DoubleNullUpperBuild = build.function(
    _double_null_upper_build, "dz_shld_upper", "dz_vv_upper"
)


class Initialisation(eqx.Module):
    """Initial-value slots, one per resolved field."""

    tf_cryoplant_efficiency:        Explicit | None = dataclasses.field( kw_only=True)
    tf_insulation_youngs_modulus:   Explicit | None = dataclasses.field( kw_only=True)
    tf_conductor_youngs_modulus:    Explicit | None = dataclasses.field( kw_only=True)  # None on a stellarator
    pf_coil_resistivity:            Explicit | None = dataclasses.field( kw_only=True)  # None on a stellarator
    beam_electron_density_fraction: Explicit | None = dataclasses.field( kw_only=True)
    double_null_upper_build:        Explicit | None = dataclasses.field( kw_only=True)  # None on single-null machines and stellarators


