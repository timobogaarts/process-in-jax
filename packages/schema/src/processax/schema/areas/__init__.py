from processax.schema.areas.blanket import Blanket
from processax.schema.areas.build import Build
from processax.schema.areas.buildings import Buildings
from processax.schema.areas.ccfe_hcpb import CcfeHcpb
from processax.schema.areas.constraints import Constraints
from processax.schema.areas.costs import BlanketCoolant, Costs, SafetyAssurance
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
from processax.schema.areas.superconductor import Superconductor
from processax.schema.areas.structure import Structure
from processax.schema.areas.superconducting_tfcoil import SuperconductingTfcoil
from processax.schema.areas.tfcoil import QuenchHelium, Tfcoil
from processax.schema.areas.times import Times
from processax.schema.areas.vacuum import Vacuum

AREAS = (
    ('blanket', Blanket),
    ('build', Build),
    ('buildings', Buildings),
    ('ccfe_hcpb', CcfeHcpb),
    ('constraints', Constraints),
    ('costs', Costs),
    ('cs_fatigue', CsFatigue),
    ('current_drive', CurrentDrive),
    ('divertor', Divertor),
    ('first_wall', FirstWall),
    ('fwbs', Fwbs),
    ('heat_transport', HeatTransport),
    ('impurity_radiation', ImpurityRadiation),
    ('neoclassics', Neoclassics),
    ('pf_power', PfPower),
    ('pf_coil', PfCoil),
    ('physics', Physics),
    ('power', Power),
    ('primary_pumping', PrimaryPumping),
    ('rebco', Rebco),
    ('stellarator_config', StellaratorConfig),
    ('stellarator', Stellarator),
    ('structure', Structure),
    ('superconducting_tfcoil', SuperconductingTfcoil),
    ('tfcoil', Tfcoil),
    ('times', Times),
    ('vacuum', Vacuum),
)

__all__ = ["AREAS", 'Blanket', 'BlanketCoolant', 'Build', 'Buildings', 'CcfeHcpb', 'Constraints', 'Costs', 'CsFatigue', 'CurrentDrive', 'Divertor', 'FirstWall', 'Fwbs', 'HeatTransport', 'ImpurityRadiation', 'Neoclassics', 'PfPower', 'PfCoil', 'Physics', 'Power', 'PrimaryPumping', 'QuenchHelium', 'Rebco', 'SafetyAssurance', 'StellaratorConfig', 'Stellarator', 'Structure', 'SuperconductingTfcoil', 'Superconductor', 'Tfcoil', 'Times', 'Vacuum']
