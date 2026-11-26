
import dataclasses

from processax.schema._declare import area
from processax.schema.areas.blanket import Blanket
from processax.schema.areas.build import Build
from processax.schema.areas.buildings import Buildings
from processax.schema.areas.ccfe_hcpb import CcfeHcpb
from processax.schema.areas.constraints import Constraints
from processax.schema.areas.costs import Costs
from processax.schema.areas.cs_fatigue import CsFatigue
from processax.schema.areas.current_drive import CurrentDrive
from processax.schema.areas.divertor import Divertor
from processax.schema.areas.first_wall import FirstWall
from processax.schema.areas.fwbs import Fwbs
from processax.schema.areas.heat_transport import HeatTransport
from processax.schema.areas.impurity_radiation import ImpurityRadiation
from processax.schema.areas.neoclassics import Neoclassics
from processax.schema.areas.pf_power import PfPower
from processax.schema.areas.pf_coil import PfCoil
from processax.schema.areas.physics import Physics
from processax.schema.areas.power import Power
from processax.schema.areas.primary_pumping import PrimaryPumping
from processax.schema.areas.rebco import Rebco
from processax.schema.areas.stellarator_config import StellaratorConfig
from processax.schema.areas.stellarator import Stellarator
from processax.schema.areas.structure import Structure
from processax.schema.areas.superconducting_tfcoil import SuperconductingTfcoil
from processax.schema.areas.tfcoil import Tfcoil
from processax.schema.areas.times import Times
from processax.schema.areas.vacuum import Vacuum


@area
class Plant:
    """The root a run reads and writes; one field per area."""
    blanket:                Blanket               = dataclasses.field( default_factory=Blanket)
    build:                  Build                 = dataclasses.field( default_factory=Build)
    buildings:              Buildings             = dataclasses.field( default_factory=Buildings)
    ccfe_hcpb:              CcfeHcpb              = dataclasses.field( default_factory=CcfeHcpb)
    constraints:            Constraints           = dataclasses.field( default_factory=Constraints)
    costs:                  Costs                 = dataclasses.field( default_factory=Costs)
    cs_fatigue:             CsFatigue             = dataclasses.field( default_factory=CsFatigue)
    current_drive:          CurrentDrive          = dataclasses.field( default_factory=CurrentDrive)
    divertor:               Divertor              = dataclasses.field( default_factory=Divertor)
    first_wall:             FirstWall             = dataclasses.field( default_factory=FirstWall)
    fwbs:                   Fwbs                  = dataclasses.field( default_factory=Fwbs)
    heat_transport:         HeatTransport         = dataclasses.field( default_factory=HeatTransport)
    impurity_radiation:     ImpurityRadiation     = dataclasses.field( default_factory=ImpurityRadiation)
    neoclassics:            Neoclassics           = dataclasses.field( default_factory=Neoclassics)
    pf_power:               PfPower               = dataclasses.field( default_factory=PfPower)
    pf_coil:                PfCoil                = dataclasses.field( default_factory=PfCoil)
    physics:                Physics               = dataclasses.field( default_factory=Physics)
    power:                  Power                 = dataclasses.field( default_factory=Power)
    primary_pumping:        PrimaryPumping        = dataclasses.field( default_factory=PrimaryPumping)
    rebco:                  Rebco                 = dataclasses.field( default_factory=Rebco)
    stellarator_config:     StellaratorConfig     = dataclasses.field( default_factory=StellaratorConfig)
    stellarator:            Stellarator           = dataclasses.field( default_factory=Stellarator)
    structure:              Structure             = dataclasses.field( default_factory=Structure)
    superconducting_tfcoil: SuperconductingTfcoil = dataclasses.field( default_factory=SuperconductingTfcoil)
    tfcoil:                 Tfcoil                = dataclasses.field( default_factory=Tfcoil)
    times:                  Times                 = dataclasses.field( default_factory=Times)
    vacuum:                 Vacuum                = dataclasses.field( default_factory=Vacuum)
