"""L-H (and L-I) transition power thresholds from the ITER-1996, Snipes, Martin 2008 and Hubbard fits."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow


def calculate_iter1996_nominal(dnla20, b_plasma_toroidal_on_axis, rmajor):
    """Nominal ITER-1996 L-H threshold power."""
    return 0.45 * safe_pow(dnla20, 0.75) * b_plasma_toroidal_on_axis * rmajor**2


def calculate_iter1996_upper(dnla20, b_plasma_toroidal_on_axis, rmajor):
    """Upper ITER-1996 L-H threshold power."""
    return 0.3960502816 * dnla20 * b_plasma_toroidal_on_axis * rmajor**2.5


def calculate_iter1996_lower(dnla20, b_plasma_toroidal_on_axis, rmajor):
    """Lower ITER-1996 L-H threshold power."""
    return 0.5112987149 * safe_pow(dnla20, 0.5) * b_plasma_toroidal_on_axis * rmajor**1.5


def calculate_snipes1997_iter(dnla20, b_plasma_toroidal_on_axis, rmajor):
    """Snipes 1997 ITER L-H threshold power."""
    return (
        0.65
        * safe_pow(dnla20, 0.93)
        * safe_pow(b_plasma_toroidal_on_axis, 0.86)
        * rmajor**2.15
    )


def calculate_snipes1997_kappa(dnla20, b_plasma_toroidal_on_axis, rmajor, kappa):
    """Snipes 1997 ITER L-H threshold power, with a kappa factor."""
    return (
        0.42
        * safe_pow(dnla20, 0.80)
        * safe_pow(b_plasma_toroidal_on_axis, 0.90)
        * rmajor**1.99
        * safe_pow(kappa, 0.76)
    )


def calculate_martin08_nominal(
    dnla20, b_plasma_toroidal_on_axis, a_plasma_surface, m_ions_total_amu
):
    """Nominal Martin 2008 L-H threshold power."""
    return (
        0.0488
        * safe_pow(dnla20, 0.717)
        * safe_pow(b_plasma_toroidal_on_axis, 0.803)
        * safe_pow(a_plasma_surface, 0.941)
        * (2.0 / m_ions_total_amu)
    )


def calculate_martin08_upper(
    dnla20, b_plasma_toroidal_on_axis, a_plasma_surface, m_ions_total_amu
):
    """Upper Martin 2008 L-H threshold power."""
    return (
        0.05166240355
        * safe_pow(dnla20, 0.752)
        * safe_pow(b_plasma_toroidal_on_axis, 0.835)
        * safe_pow(a_plasma_surface, 0.96)
        * (2.0 / m_ions_total_amu)
    )


def calculate_martin08_lower(
    dnla20, b_plasma_toroidal_on_axis, a_plasma_surface, m_ions_total_amu
):
    """Lower Martin 2008 L-H threshold power."""
    return (
        0.04609619059
        * safe_pow(dnla20, 0.682)
        * safe_pow(b_plasma_toroidal_on_axis, 0.771)
        * safe_pow(a_plasma_surface, 0.922)
        * (2.0 / m_ions_total_amu)
    )


def calculate_snipes2000_nominal(
    dnla20, b_plasma_toroidal_on_axis, rmajor, rminor, m_ions_total_amu
):
    """Nominal Snipes 2000 L-H threshold power."""
    return (
        1.42
        * safe_pow(dnla20, 0.58)
        * safe_pow(b_plasma_toroidal_on_axis, 0.82)
        * rmajor
        * safe_pow(rminor, 0.81)
        * (2.0 / m_ions_total_amu)
    )


def calculate_snipes2000_upper(
    dnla20, b_plasma_toroidal_on_axis, rmajor, rminor, m_ions_total_amu
):
    """Upper Snipes 2000 L-H threshold power."""
    return (
        1.547
        * safe_pow(dnla20, 0.615)
        * safe_pow(b_plasma_toroidal_on_axis, 0.851)
        * rmajor**1.089
        * safe_pow(rminor, 0.876)
        * (2.0 / m_ions_total_amu)
    )


def calculate_snipes2000_lower(
    dnla20, b_plasma_toroidal_on_axis, rmajor, rminor, m_ions_total_amu
):
    """Lower Snipes 2000 L-H threshold power."""
    return (
        1.293
        * safe_pow(dnla20, 0.545)
        * safe_pow(b_plasma_toroidal_on_axis, 0.789)
        * safe_pow(rmajor, 0.911)
        * safe_pow(rminor, 0.744)
        * (2.0 / m_ions_total_amu)
    )


def calculate_snipes2000_closed_divertor_nominal(
    dnla20, b_plasma_toroidal_on_axis, rmajor, m_ions_total_amu
):
    """Nominal Snipes 2000 (closed divertor) L-H threshold power."""
    return (
        0.8
        * safe_pow(dnla20, 0.5)
        * safe_pow(b_plasma_toroidal_on_axis, 0.53)
        * rmajor**1.51
        * (2.0 / m_ions_total_amu)
    )


def calculate_snipes2000_closed_divertor_upper(
    dnla20, b_plasma_toroidal_on_axis, rmajor, m_ions_total_amu
):
    """Upper Snipes 2000 (closed divertor) L-H threshold power."""
    return (
        0.867
        * safe_pow(dnla20, 0.561)
        * safe_pow(b_plasma_toroidal_on_axis, 0.588)
        * rmajor**1.587
        * (2.0 / m_ions_total_amu)
    )


def calculate_snipes2000_closed_divertor_lower(
    dnla20, b_plasma_toroidal_on_axis, rmajor, m_ions_total_amu
):
    """Lower Snipes 2000 (closed divertor) L-H threshold power."""
    return (
        0.733
        * safe_pow(dnla20, 0.439)
        * safe_pow(b_plasma_toroidal_on_axis, 0.472)
        * rmajor**1.433
        * (2.0 / m_ions_total_amu)
    )


def calculate_hubbard2012_nominal(plasma_current, dnla20):
    """Nominal Hubbard 2012 L-I threshold power."""
    return 2.11 * safe_pow(plasma_current / 1.0e6, 0.94) * safe_pow(dnla20, 0.65)


def calculate_hubbard2012_upper(plasma_current, dnla20):
    """Upper Hubbard 2012 L-I threshold power."""
    return 2.11 * (plasma_current / 1.0e6) ** 1.18 * safe_pow(dnla20, 0.83)


def calculate_hubbard2012_lower(plasma_current, dnla20):
    """Lower Hubbard 2012 L-I threshold power."""
    return 2.11 * safe_pow(plasma_current / 1.0e6, 0.7) * safe_pow(dnla20, 0.47)


def calculate_hubbard2017(dnla20, a_plasma_surface, b_plasma_toroidal_on_axis):
    """Hubbard 2017 L-I threshold power."""
    return 0.162 * dnla20 * a_plasma_surface * safe_pow(b_plasma_toroidal_on_axis, 0.26)


def _martin08_aspect_correction(aspect):
    """Aspect-ratio correction shared by the three aspect-corrected Martin 2008 laws, 1 for aspect > 2.7.
    Singular at aspect == 1, outside the valid range.
    """
    correction = 0.098 * aspect / (1.0 - safe_pow(2.0 / (1.0 + aspect), 0.5))
    return jnp.where(aspect <= 2.7, correction, 1.0)


def calculate_martin08_aspect_nominal(
    dnla20, b_plasma_toroidal_on_axis, a_plasma_surface, m_ions_total_amu, aspect
):
    """Nominal Martin 2008 L-H threshold power, aspect-ratio corrected (PROCESS default)."""
    return (
        0.0488
        * safe_pow(dnla20, 0.717)
        * safe_pow(b_plasma_toroidal_on_axis, 0.803)
        * safe_pow(a_plasma_surface, 0.941)
        * (2.0 / m_ions_total_amu)
        * _martin08_aspect_correction(aspect)
    )


def calculate_martin08_aspect_upper(
    dnla20, b_plasma_toroidal_on_axis, a_plasma_surface, m_ions_total_amu, aspect
):
    """Upper Martin 2008 L-H threshold power, aspect-ratio corrected."""
    return (
        0.05166240355
        * safe_pow(dnla20, 0.752)
        * safe_pow(b_plasma_toroidal_on_axis, 0.835)
        * safe_pow(a_plasma_surface, 0.96)
        * (2.0 / m_ions_total_amu)
        * _martin08_aspect_correction(aspect)
    )


def calculate_martin08_aspect_lower(
    dnla20, b_plasma_toroidal_on_axis, a_plasma_surface, m_ions_total_amu, aspect
):
    """Lower Martin 2008 L-H threshold power, aspect-ratio corrected."""
    return (
        0.04609619059
        * safe_pow(dnla20, 0.682)
        * safe_pow(b_plasma_toroidal_on_axis, 0.771)
        * safe_pow(a_plasma_surface, 0.922)
        * (2.0 / m_ions_total_amu)
        * _martin08_aspect_correction(aspect)
    )


def calculate_martin08_nominal_threshold_power(
    nd_plasma_electron_line,
    b_plasma_toroidal_on_axis,
    a_plasma_surface,
    m_ions_total_amu,
):
    """Nominal Martin 2008 L-H threshold power, without the aspect correction."""
    return calculate_martin08_nominal(
        1.0e-20 * nd_plasma_electron_line,
        b_plasma_toroidal_on_axis,
        a_plasma_surface,
        m_ions_total_amu,
    )


def calculate_martin08_upper_threshold_power(
    nd_plasma_electron_line,
    b_plasma_toroidal_on_axis,
    a_plasma_surface,
    m_ions_total_amu,
):
    """Upper Martin 2008 L-H threshold power, without the aspect correction."""
    return calculate_martin08_upper(
        1.0e-20 * nd_plasma_electron_line,
        b_plasma_toroidal_on_axis,
        a_plasma_surface,
        m_ions_total_amu,
    )


def calculate_martin08_lower_threshold_power(
    nd_plasma_electron_line,
    b_plasma_toroidal_on_axis,
    a_plasma_surface,
    m_ions_total_amu,
):
    """Lower Martin 2008 L-H threshold power, without the aspect correction."""
    return calculate_martin08_lower(
        1.0e-20 * nd_plasma_electron_line,
        b_plasma_toroidal_on_axis,
        a_plasma_surface,
        m_ions_total_amu,
    )


def calculate_martin08_aspect_nominal_threshold_power(
    nd_plasma_electron_line,
    b_plasma_toroidal_on_axis,
    a_plasma_surface,
    m_ions_total_amu,
    aspect,
):
    """Nominal aspect-corrected Martin 2008 L-H threshold power."""
    return calculate_martin08_aspect_nominal(
        1.0e-20 * nd_plasma_electron_line,
        b_plasma_toroidal_on_axis,
        a_plasma_surface,
        m_ions_total_amu,
        aspect,
    )


def calculate_martin08_aspect_upper_threshold_power(
    nd_plasma_electron_line,
    b_plasma_toroidal_on_axis,
    a_plasma_surface,
    m_ions_total_amu,
    aspect,
):
    """Upper aspect-corrected Martin 2008 L-H threshold power."""
    return calculate_martin08_aspect_upper(
        1.0e-20 * nd_plasma_electron_line,
        b_plasma_toroidal_on_axis,
        a_plasma_surface,
        m_ions_total_amu,
        aspect,
    )


def calculate_martin08_aspect_lower_threshold_power(
    nd_plasma_electron_line,
    b_plasma_toroidal_on_axis,
    a_plasma_surface,
    m_ions_total_amu,
    aspect,
):
    """Lower aspect-corrected Martin 2008 L-H threshold power."""
    return calculate_martin08_aspect_lower(
        1.0e-20 * nd_plasma_electron_line,
        b_plasma_toroidal_on_axis,
        a_plasma_surface,
        m_ions_total_amu,
        aspect,
    )
