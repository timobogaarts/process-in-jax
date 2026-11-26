"""Stellarator divertor-plate mass."""


def calculate_divertor_plate_mass(
    a_div_surface_total,
    den_div_structure,
    f_vol_div_coolant,
    dx_div_plate,
):
    """Divertor plate mass (kg), excluding coolant.

    `a_div_surface_total` is a cross-call value: the hardcoded bootstrap `50.0` on the first call, and the previous
    iteration's divertor output on every call after.
    """
    return (
        a_div_surface_total
        * den_div_structure
        * (1.0 - f_vol_div_coolant)
        * dx_div_plate
    )
