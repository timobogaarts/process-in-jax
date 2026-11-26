"""Stellarator support-structure masses."""

from processax.process.models.safe_math import safe_pow

_INTERCOIL_THICKNESS_COEFFICIENT = 0.18
"""Effective intercoil thickness coefficient (m)."""


_INTERCOIL_REFERENCE_FIELD_T = 5.6
"""Reference toroidal field (T) of the Helias 5-B design point."""


_GRAVITY_SUPPORT_FRACTION = 0.2
"""Gravity support mass as a fraction of the intercoil support mass."""


_SCALING_LAW_COEFFICIENT = 1.3483


_SCALING_LAW_EXPONENT = 0.7821


def calculate_structure_masses(
    coilsurface,
    f_st_rmajor,
    r_coil_minor,
    coil_rminor,
    dx_tf_inboard_out_toroidal,
    len_tf_coil,
    n_tf_coils,
    b_plasma_toroidal_on_axis,
    den_steel,
    m_tf_coils_total,
    dewmkg,
):
    """Intercoil support, gravity support and cooled-component masses (kg): `(aintmass, clgsmass, coldmass)`."""
    intercoil_surface = (
        coilsurface
        * f_st_rmajor
        * (r_coil_minor / coil_rminor)
        - dx_tf_inboard_out_toroidal * len_tf_coil * n_tf_coils
    )

    aintmass = (
        _INTERCOIL_THICKNESS_COEFFICIENT
        * (b_plasma_toroidal_on_axis / _INTERCOIL_REFERENCE_FIELD_T) ** 2
        * intercoil_surface
        * den_steel
    )

    clgsmass = _GRAVITY_SUPPORT_FRACTION * aintmass

    coldmass = m_tf_coils_total + aintmass + dewmkg

    return aintmass, clgsmass, coldmass


def calculate_intercoil_mass_scaling_reference(e_tf_magnetic_stored_total_gj):
    """Previous (Moon 1982) intercoil structure mass (kg), for comparison only; not used by `calculate_structure_masses`."""
    m_struc = _SCALING_LAW_COEFFICIENT * safe_pow(
        1000.0 * e_tf_magnetic_stored_total_gj, _SCALING_LAW_EXPONENT
    )
    return 1000.0 * m_struc
