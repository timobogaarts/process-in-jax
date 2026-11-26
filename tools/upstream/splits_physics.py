"""Physics contracts of the old plasma-profile dispatchers (see `splits.py`). A non-positive ion-electron temperature
ratio kept the incumbent ion temperature: that is the empty slot (the temperature an input), no call."""
from splits import Above, Call, Split

PP       = "processax.process.models.physics.plasma_profiles:"
PEDESTAL = ("radius_plasma_pedestal_temp_norm", "radius_plasma_pedestal_density_norm", "temp_plasma_pedestal_kev",
            "temp_plasma_separatrix_kev", "nd_plasma_pedestal_electron", "nd_plasma_separatrix_electron", "tbeta")

SPLITS = {
    "physics/test_plasma_profiles::TestIonVolAvgTemperature": Split(
        outputs=("temp_plasma_ion_vol_avg_kev",),
        calls=(Call(PP + "calculate_ion_vol_avg_temperature_from_ratio", ("temp_plasma_ion_vol_avg_kev",),
                    when={"f_temp_plasma_ion_electron": Above(0.0)}),),
    ),
    "physics/test_plasma_profiles::TestLModeProfileReset": Split(
        outputs=PEDESTAL,
        calls=(Call(PP + "lmode_profile_values", PEDESTAL),),
    ),
}
