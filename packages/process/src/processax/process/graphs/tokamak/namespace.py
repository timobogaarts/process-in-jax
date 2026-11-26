"""The tokamak's own subsystems."""

import dataclasses

import equinox as eqx
from processax.process.graphs.namespace import Build, Divertor
from cottax.assemblies.jax import Explicit

from processax.process.graphs.blankets.namespace import CcfeHcpb
from processax.process.graphs.pfcoil.namespace import CSCoil, PFCoil
from processax.process.graphs.physics.density_limit import TokamakDensityLimit
from processax.process.graphs.physics.plasma_current import TokamakPlasmaCurrent
from processax.process.graphs.physics.plasma_fields import PlasmaFields
from processax.process.graphs.physics.plasma_inductance import (
    TokamakPlasmaInductance,
)
from processax.process.graphs.physics.scrape_off_layer import (
    TokamakScrapeOffLayer,
)
from processax.process.graphs.physics.tokamak_namespace import (
    TokamakCurrentDrive,
    TokamakPhysics,
    TokamakPlasmaBeta,
    TokamakPlasmaGeom,
    TokamakPulse,
)
from processax.process.graphs.shield import TokamakShield
from processax.process.graphs.tfcoil.namespace import CiccSuperconductingTfCoil


class Tokamak(eqx.Module):
    """Everything a conventional tokamak has and a stellarator does not."""

    # ---- plasma geometry and the tokamak arm of the shared physics body -------------

    plasma_geom:              TokamakPlasmaGeom       = dataclasses.field( kw_only=True)  # plasma geometry sub-model
    physics:                  TokamakPhysics          = dataclasses.field( kw_only=True)  # tokamak arm of the physics model
    plasma_inductance:        TokamakPlasmaInductance = dataclasses.field( kw_only=True)  # plasma inductance sub-model
    plasma_beta:              TokamakPlasmaBeta       = dataclasses.field( kw_only=True)  # plasma beta sub-model
    plasma_current:           TokamakPlasmaCurrent    = dataclasses.field( kw_only=True)  # plasma current sub-model
    bootstrap_current:        Explicit | None         = dataclasses.field( kw_only=True)  # bootstrap current sub-model
    diamagnetic_current:      Explicit | None         = dataclasses.field( kw_only=True)  # diamagnetic current
    pfirsch_schluter_current: Explicit | None         = dataclasses.field( kw_only=True)  # Pfirsch-Schluter current
    current_fractions:        Explicit                = dataclasses.field( kw_only=True)  # inductive and auxiliary current fractions
    l_h_transition:           Explicit                = dataclasses.field( kw_only=True)  # L-H transition sub-model
    scrape_off_layer:         TokamakScrapeOffLayer   = dataclasses.field( kw_only=True)  # scrape-off layer sub-model
    density_limit:            TokamakDensityLimit     = dataclasses.field( kw_only=True)  # density limit sub-model
    current_drive:            TokamakCurrentDrive     = dataclasses.field( kw_only=True)  # current drive (NBI, ECRH, LHCD, EBW)
    plasma_fields:            PlasmaFields            = dataclasses.field( kw_only=True)  # plasma fields sub-model

    # ---- the machine ---------------------------------------------------------------

    build: Build = dataclasses.field(kw_only=True)  # radial and vertical build sub-model

    cicc_superconducting_tf_coil: CiccSuperconductingTfCoil = dataclasses.field(
        kw_only=True
    )  # CICC superconducting TF coil

    pf_coil:             PFCoil            = dataclasses.field( kw_only=True)  # PF coil sub-model
    cs_coil:             CSCoil | None     = dataclasses.field( kw_only=True)  # central solenoid sub-model
    cs_fatigue:          Explicit          = dataclasses.field( kw_only=True)  # CS fatigue sub-model
    pulse:               TokamakPulse      = dataclasses.field( kw_only=True)  # pulse sub-model
    divertor:            Divertor          = dataclasses.field( kw_only=True)  # divertor sub-model
    first_wall:          Explicit          = dataclasses.field( kw_only=True)  # first-wall sub-model
    first_wall_geometry: Explicit          = dataclasses.field( kw_only=True)  # first-wall geometry
    radiated_wall_load:  Explicit          = dataclasses.field( kw_only=True)  # radiated wall load
    shield:              TokamakShield     = dataclasses.field( kw_only=True)  # shield sub-model
    vacuum_vessel:       Explicit          = dataclasses.field( kw_only=True)  # vacuum vessel sub-model
    ccfe_hcpb:           CcfeHcpb          = dataclasses.field( kw_only=True)  # CCFE HCPB blanket
    cryostat:            Explicit          = dataclasses.field( kw_only=True)  # cryostat sub-model
    structure:           Explicit          = dataclasses.field( kw_only=True)  # structure sub-model
    water_use:           eqx.Module | None = dataclasses.field( kw_only=True)  # water use; not implemented
