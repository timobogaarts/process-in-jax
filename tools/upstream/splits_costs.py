"""Costs contracts of the old `itart` and `ife` dispatchers (see `splits.py`). The inertial-fusion arm has no model,
so its samples are no evidence for any call."""
from splits import Call, Split

CO       = "processax.process.models.costs.costs:"
CALENDAR = ("life_blkt", "cdrlife_cal", "life_div", "cplife_cal")

SPLITS = {
    "costs/test_costs::TestConvertFpyToCalendar": Split(
        outputs=CALENDAR,
        calls=(
            Call(CO + "convert_fpy_to_calendar_conventional_aspect_ratio", CALENDAR, when={"itart": 0}),
            Call(CO + "convert_fpy_to_calendar_spherical_tokamak",         CALENDAR, when={"itart": 1}),
        ),
    ),
    "costs/test_costs::TestMagnetsCost": Split(
        outputs=("c222",),
        calls=(Call(CO + "calculate_magnets_cost_magnetic_confinement", ("c222",), when={"ife": 0}),),
    ),
    "costs/test_costs::TestPowerConditioningCost": Split(
        outputs=("c225",),
        calls=(Call(CO + "calculate_power_conditioning_cost_magnetic_confinement", ("c225",), when={"ife": 0}),),
    ),
    "costs/test_costs::TestFuelProcessingCost": Split(
        outputs=("wtgpd", "c2272"),
        calls=(Call(CO + "calculate_fuel_processing_cost_magnetic_confinement", ("wtgpd", "c2272"), when={"ife": 0}),),
    ),
}
