"""Cost-model nodes: the 1990-style cost account chain."""

from cottax.assemblies.jax import V

from processax.process.graphs.paths import (
    costs,
    fwbs,
    physics,
)
from processax.process.models.costs.costs import (
    calculate_atmospheric_recovery_cost,
    calculate_auxiliary_component_cooling_cost_magnetic_confinement,
    calculate_auxiliary_facility_power_cost_formula,
    calculate_blanket_cost_capital,
    calculate_blanket_cost_capital_then_fuel,
    calculate_blanket_cost_fuel,
    calculate_constructed_cost,
    calculate_cost_of_electricity_conventional_aspect_ratio_capital,
    calculate_cost_of_electricity_conventional_aspect_ratio_capital_then_fuel,
    calculate_cost_of_electricity_conventional_aspect_ratio_fuel,
    calculate_cost_of_electricity_spherical_tokamak_capital,
    calculate_cost_of_electricity_spherical_tokamak_capital_then_fuel,
    calculate_cost_of_electricity_spherical_tokamak_fuel,
    calculate_cryogenic_system_cost_formula,
    calculate_diesel_generators_cost_formula,
    calculate_divertor_cost_capital,
    calculate_divertor_cost_capital_then_fuel,
    calculate_divertor_cost_fuel,
    calculate_electric_plant_equipment_cost,
    calculate_energy_storage_cost_electrowatt_option_1,
    calculate_energy_storage_cost_electrowatt_option_2,
    calculate_first_wall_cost_capital,
    calculate_first_wall_cost_capital_then_fuel,
    calculate_first_wall_cost_fuel,
    calculate_fuel_handling_cost,
    calculate_fuel_processing_cost_magnetic_confinement,
    calculate_fuelling_system_cost,
    calculate_fusion_power_island_cost,
    calculate_heat_rejection_cost_non_reactor,
    calculate_heat_rejection_cost_reactor,
    calculate_heat_transport_system_cost,
    calculate_indirect_costs_formula,
    calculate_instrumentation_and_control_cost,
    calculate_low_voltage_cost_formula,
    calculate_magnets_cost_magnetic_confinement,
    calculate_maintenance_equipment_cost,
    calculate_misc_plant_equipment_cost_formula,
    calculate_nuclear_building_ventilation_cost,
    calculate_pf_coil_power_conditioning_cost,
    calculate_pf_magnet_cost_per_kam_no_central_solenoid_superconducting,
    calculate_pf_magnet_cost_per_kam_superconducting,
    calculate_pf_magnet_cost_per_kg_no_central_solenoid_superconducting,
    calculate_pf_magnet_cost_per_kg_superconducting,
    calculate_power_conditioning_cost_magnetic_confinement,
    calculate_power_injection_cost_capital,
    calculate_power_injection_cost_fuel,
    calculate_reactor_cooling_system_cost_formula,
    calculate_reactor_cost,
    calculate_reactor_structure_cost_formula,
    calculate_shield_cost_magnetic_confinement,
    calculate_structures_cost_non_reactor,
    calculate_structures_cost_reactor,
    calculate_switchyard_cost_formula,
    calculate_tf_coil_power_conditioning_cost_resistive,
    calculate_tf_coil_power_conditioning_cost_superconducting,
    calculate_tf_magnet_cost_resistive_capital,
    calculate_tf_magnet_cost_resistive_capital_then_fuel,
    calculate_tf_magnet_cost_resistive_fuel,
    calculate_tf_magnet_cost_superconducting_per_kam,
    calculate_tf_magnet_cost_superconducting_per_kg,
    calculate_total_plant_direct_cost,
    calculate_transformers_cost_formula,
    calculate_turbine_plant_equipment_cost_non_reactor,
    calculate_turbine_plant_equipment_cost_reactor,
    calculate_vacuum_system_cost_for_pump,
    calculate_vacuum_vessel_assembly_cost_formula,
    convert_fpy_to_calendar_conventional_aspect_ratio,
    convert_fpy_to_calendar_spherical_tokamak,
)


# Calendar lifetime, with or without the centrepost.
ConvertFpyToCalendarConventionalAspectRatio = fwbs.function(
    convert_fpy_to_calendar_conventional_aspect_ratio,
    "life_blkt",
    V.costs.cdrlife_cal,
    V.costs.life_div,
    V.costs.cplife_cal,
)

ConvertFpyToCalendarSphericalTokamak = fwbs.function(
    convert_fpy_to_calendar_spherical_tokamak,
    "life_blkt",
    V.costs.cdrlife_cal,
    V.costs.life_div,
    V.costs.cplife_cal,
)


# Structures cost, reactor or non-reactor.
StructuresCostReactor = costs.function(
    calculate_structures_cost_reactor,
    "c211",
    "c212",
    "c213",
    "c2141",
    "c2142",
    "c214",
    "c215",
    "c216",
    "c2171",
    "c2172",
    "c2173",
    "c2174",
    "c217",
    "c21",
)

StructuresCostNonReactor = costs.function(
    calculate_structures_cost_non_reactor,
    "c211",
    "c212",
    "c213",
    "c2141",
    "c2142",
    "c214",
    "c215",
    "c216",
    "c2171",
    "c2172",
    "c2173",
    "c2174",
    "c217",
    "c21",
)


IndirectCosts = costs.function(calculate_indirect_costs_formula, "cindrt", "ccont")


ReactorStructureCost = costs.function(
    calculate_reactor_structure_cost_formula,
    "c2214",
)


VacuumVesselAssemblyCost = costs.function(
    calculate_vacuum_vessel_assembly_cost_formula,
    "c2223",
)


DivertorCostCapital = costs.function(
    calculate_divertor_cost_capital,
    "c2215",
    "divcst",
)
DivertorCostFuel = costs.function(
    calculate_divertor_cost_fuel,
    "c2215",
    "divcst",
)
DivertorCostCapitalThenFuel = costs.function(
    calculate_divertor_cost_capital_then_fuel,
    "c2215",
    "divcst",
)


# Vacuum system cost, by pump type.
VacuumSystemCostTurbomolecular = costs.function(
    calculate_vacuum_system_cost_for_pump,
    "c2241",
    "c2242",
    "c2243",
    "c2244",
    "c2245",
    "c2246",
    "c224",
    reads={"uc_vac_pump": V.costs.UCTPMP},
)

VacuumSystemCostCryopump = costs.function(
    calculate_vacuum_system_cost_for_pump,
    "c2241",
    "c2242",
    "c2243",
    "c2244",
    "c2245",
    "c2246",
    "c224",
    reads={"uc_vac_pump": V.costs.UCCPMP},
)


# TF power conditioning: superconducting or resistive.
TfCoilPowerConditioningCostSuperconducting = costs.function(
    calculate_tf_coil_power_conditioning_cost_superconducting,
    "c22511",
    "c22512",
    "c22513",
    "c22514",
    "c22515",
    "c2251",
)

TfCoilPowerConditioningCostResistive = costs.function(
    calculate_tf_coil_power_conditioning_cost_resistive,
    "c22511",
    "c22512",
    "c22513",
    "c22514",
    "c22515",
    "c2251",
)


PfCoilPowerConditioningCost = costs.function(
    calculate_pf_coil_power_conditioning_cost,
    "c22521",
    "c22522",
    "c22523",
    "c22524",
    "c22525",
    "c22526",
    "c22527",
    "c2252",
)


ReactorCoolingSystemCost = costs.function(
    calculate_reactor_cooling_system_cost_formula,
    "cpp",
    "chx",
    "c2261",
)


FuellingSystemCost = costs.function(calculate_fuelling_system_cost, "c2271")


NuclearBuildingVentilationCost = costs.function(
    calculate_nuclear_building_ventilation_cost,
    "c2274",
)


InstrumentationAndControlCost = costs.function(
    calculate_instrumentation_and_control_cost, "c228"
)


MaintenanceEquipmentCost = costs.function(calculate_maintenance_equipment_cost, "c229")


# Turbine plant cost, reactor or non-reactor.
TurbinePlantEquipmentCostReactor = costs.function(
    calculate_turbine_plant_equipment_cost_reactor,
    "c23",
)

TurbinePlantEquipmentCostNonReactor = costs.function(
    calculate_turbine_plant_equipment_cost_non_reactor, "c23"
)


SwitchyardCost = costs.function(calculate_switchyard_cost_formula, "c241")


TransformersCost = costs.function(
    calculate_transformers_cost_formula,
    "c242",
)


LowVoltageCost = costs.function(
    calculate_low_voltage_cost_formula,
    "c243",
)


DieselGeneratorsCost = costs.function(calculate_diesel_generators_cost_formula, "c244")


AuxiliaryFacilityPowerCost = costs.function(
    calculate_auxiliary_facility_power_cost_formula, "c245"
)


ElectricPlantEquipmentCost = costs.function(
    calculate_electric_plant_equipment_cost, "c24"
)


MiscPlantEquipmentCost = costs.function(
    calculate_misc_plant_equipment_cost_formula, "c25"
)


# Heat rejection cost, reactor or non-reactor.
HeatRejectionCostReactor = costs.function(
    calculate_heat_rejection_cost_reactor,
    "c26",
)

HeatRejectionCostNonReactor = costs.function(
    calculate_heat_rejection_cost_non_reactor,
    "c26",
)


# Cost of electricity chain of the 1990 cost model.


FirstWallCostCapital = costs.function(
    calculate_first_wall_cost_capital,
    "c2211",
    "fwallcst",
)
FirstWallCostFuel = costs.function(
    calculate_first_wall_cost_fuel,
    "c2211",
    "fwallcst",
)
FirstWallCostCapitalThenFuel = costs.function(
    calculate_first_wall_cost_capital_then_fuel,
    "c2211",
    "fwallcst",
)


BlanketCostCapital = costs.function(
    calculate_blanket_cost_capital,
    "c22121",
    "c22122",
    "c22123",
    "c22124",
    "c22125",
    "c22126",
    "c22127",
    "c2212",
    "blkcst",
)
BlanketCostFuel = costs.function(
    calculate_blanket_cost_fuel,
    "c22121",
    "c22122",
    "c22123",
    "c22124",
    "c22125",
    "c22126",
    "c22127",
    "c2212",
    "blkcst",
)
BlanketCostCapitalThenFuel = costs.function(
    calculate_blanket_cost_capital_then_fuel,
    "c22121",
    "c22122",
    "c22123",
    "c22124",
    "c22125",
    "c22126",
    "c22127",
    "c2212",
    "blkcst",
)


ShieldCost = costs.function(
    calculate_shield_cost_magnetic_confinement,
    "c22131",
    "c22132",
    "c2213",
)


ReactorCost = costs.function(calculate_reactor_cost, "c221")


# Superconducting TF magnet cost, per kg or per kA-m.
TfMagnetCostSuperconductingPerKg = costs.function(
    calculate_tf_magnet_cost_superconducting_per_kg,
    "c22211",
    "c22212",
    "c22213",
    "c22214",
    "c22215",
    "c2221",
    reads={"ucsc_tf": V.tfcoil.superconductor.ucsc_superconductor},
)


TfMagnetCostSuperconductingPerKam = costs.function(
    calculate_tf_magnet_cost_superconducting_per_kam,
    "c22211",
    "c22212",
    "c22213",
    "c22214",
    "c22215",
    "c2221",
)


# Resistive TF magnet cost: one node per way the centrepost is costed (spherical tokamaks can cost it as fuel).
TF_RESISTIVE_OUT          = ("c22211", "c22212", "c2221", "cpstcst")
TfMagnetCostResistive     = costs.function(calculate_tf_magnet_cost_resistive_capital, *TF_RESISTIVE_OUT)
TfMagnetCostResistiveFuel = costs.function(calculate_tf_magnet_cost_resistive_fuel, *TF_RESISTIVE_OUT)
TfMagnetCostResistiveCapitalThenFuel = costs.function(calculate_tf_magnet_cost_resistive_capital_then_fuel,
                                                      *TF_RESISTIVE_OUT)


# PF magnet cost (Account 222.2), per kg or per kA-m, with and without a central solenoid.
PfMagnetCostPerKg = costs.function(
    calculate_pf_magnet_cost_per_kg_superconducting,
    "c22221",
    "c22222",
    "c22223",
    "c22224",
    "c2222",
    reads={
        "den_pf_conductor": V.pf_coil.superconductor.den_superconductor,
        "den_cs_conductor": V.pf_coil.cs_superconductor.den_superconductor,
        "ucsc_pf":          V.pf_coil.superconductor.ucsc_superconductor,
        "ucsc_cs":          V.pf_coil.cs_superconductor.ucsc_superconductor,
    },
)


PfMagnetCostPerKgNoCentralSolenoid = costs.function(
    calculate_pf_magnet_cost_per_kg_no_central_solenoid_superconducting,
    "c22221",
    "c22222",
    "c22223",
    "c22224",
    "c2222",
    reads={"den_pf_conductor": V.pf_coil.superconductor.den_superconductor, "ucsc_pf": V.pf_coil.superconductor.ucsc_superconductor},
)


PfMagnetCostPerKam = costs.function(
    calculate_pf_magnet_cost_per_kam_superconducting,
    "c22221",
    "c22222",
    "c22223",
    "c22224",
    "c2222",
)


PfMagnetCostPerKamNoCentralSolenoid = costs.function(
    calculate_pf_magnet_cost_per_kam_no_central_solenoid_superconducting,
    "c22221",
    "c22222",
    "c22223",
    "c22224",
    "c2222",
)


MagnetsCost = costs.function(calculate_magnets_cost_magnetic_confinement, "c222")


# Power injection cost: capital or fuel, at the lower-hybrid or ion-cyclotron unit cost.
PowerInjectionCostCapitalLowerHybrid = costs.function(
    calculate_power_injection_cost_capital,
    "c2231",
    "c2232",
    "c2233",
    "c223",
    "cdcost",
    reads={"uc_lower_hybrid": V.costs.uclh},
)

PowerInjectionCostCapitalIonCyclotron = costs.function(
    calculate_power_injection_cost_capital,
    "c2231",
    "c2232",
    "c2233",
    "c223",
    "cdcost",
    reads={"uc_lower_hybrid": V.costs.ucich},
)

PowerInjectionCostFuelLowerHybrid = costs.function(
    calculate_power_injection_cost_fuel,
    "c2231",
    "c2232",
    "c2233",
    "c223",
    "cdcost",
    reads={"uc_lower_hybrid": V.costs.uclh},
)

PowerInjectionCostFuelIonCyclotron = costs.function(
    calculate_power_injection_cost_fuel,
    "c2231",
    "c2232",
    "c2233",
    "c223",
    "cdcost",
    reads={"uc_lower_hybrid": V.costs.ucich},
)


# Energy storage cost: by the pulsed storage option; an unpulsed plant states it.
# Pulsed-plant energy storage: ELECTROWATT options 1 and 2.
EnergyStorageCostPulsedElectrowattOption1 = costs.function(
    calculate_energy_storage_cost_electrowatt_option_1,
    "c2253",
)


EnergyStorageCostPulsedElectrowattOption2 = costs.function(
    calculate_energy_storage_cost_electrowatt_option_2,
    "c2253",
)


PowerConditioningCost = costs.function(
    calculate_power_conditioning_cost_magnetic_confinement, "c225"
)


AuxiliaryComponentCoolingCost = costs.function(
    calculate_auxiliary_component_cooling_cost_magnetic_confinement,
    "cppa",
    "c2262",
)


CryogenicSystemCost = costs.function(
    calculate_cryogenic_system_cost_formula,
    "c2263",
)


HeatTransportSystemCost = costs.function(calculate_heat_transport_system_cost, "c226")


FuelProcessingCost = physics.function(
    calculate_fuel_processing_cost_magnetic_confinement,
    "wtgpd",
    V.costs.c2272,
)


AtmosphericRecoveryCost = costs.function(
    calculate_atmospheric_recovery_cost,
    "c2273",
)


FuelHandlingCost = costs.function(calculate_fuel_handling_cost, "c227")


FusionPowerIslandCost = costs.function(
    calculate_fusion_power_island_cost, "crctcore", "c22"
)


TotalPlantDirectCost = costs.function(calculate_total_plant_direct_cost, "cdirt")


ConstructedCost = costs.function(calculate_constructed_cost, "concost")


# Cost of electricity by aspect ratio and fuel type.
CostOfElectricityConventionalAspectRatioCapital = costs.function(
    calculate_cost_of_electricity_conventional_aspect_ratio_capital,
    "moneyint",
    "capcost",
    "coecap",
    "coeoam",
    "coefuelt",
    "coe",
)

CostOfElectricityConventionalAspectRatioFuel = costs.function(
    calculate_cost_of_electricity_conventional_aspect_ratio_fuel,
    "moneyint",
    "capcost",
    "coecap",
    "coeoam",
    "coefuelt",
    "coe",
)

CostOfElectricityConventionalAspectRatioCapitalThenFuel = costs.function(
    calculate_cost_of_electricity_conventional_aspect_ratio_capital_then_fuel,
    "moneyint",
    "capcost",
    "coecap",
    "coeoam",
    "coefuelt",
    "coe",
)

CostOfElectricitySphericalTokamakCapital = costs.function(
    calculate_cost_of_electricity_spherical_tokamak_capital,
    "moneyint",
    "capcost",
    "coecap",
    "coeoam",
    "coefuelt",
    "coe",
)

CostOfElectricitySphericalTokamakFuel = costs.function(
    calculate_cost_of_electricity_spherical_tokamak_fuel,
    "moneyint",
    "capcost",
    "coecap",
    "coeoam",
    "coefuelt",
    "coe",
)

CostOfElectricitySphericalTokamakCapitalThenFuel = costs.function(
    calculate_cost_of_electricity_spherical_tokamak_capital_then_fuel,
    "moneyint",
    "capcost",
    "coecap",
    "coeoam",
    "coefuelt",
    "coe",
)


