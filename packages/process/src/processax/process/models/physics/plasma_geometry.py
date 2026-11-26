"""Plasma shape and geometry: arcs, perimeter, surface area, volume, cross-section and shape fits."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow, safe_sqrt


def plasma_angles_arcs(a, kappa, triang):
    """Two-arc cross-section parameters (xi, thetai, xo, thetao): arc radius and half-angle, inboard
    and outboard. Requires kappa > 1 + triang: below that, arctan takes the wrong branch and the
    output signs flip.
    """
    t = 1.0 - triang
    denomi = (kappa**2 - t**2) / (2.0 * t)
    thetai = jnp.arctan(kappa / denomi)
    xi = a * (denomi + 1.0 - triang)

    n = 1.0 + triang
    denomo = (kappa**2 - n**2) / (2.0 * n)
    thetao = jnp.arctan(kappa / denomo)
    xo = a * (denomo + 1.0 + triang)

    return xi, thetai, xo, thetao


def plasma_poloidal_perimeter(xi, thetai, xo, thetao):
    """Plasma poloidal perimeter (m)."""
    return 2.0 * (xo * thetao + xi * thetai)


def plasma_surface_area(rmajor, rminor, xi, thetai, xo, thetao):
    """Inboard and outboard plasma surface areas (m^2), as (xsi, xso)."""
    fourpi = 4.0 * jnp.pi

    rc = rmajor - rminor + xi
    xsi = fourpi * xi * (rc * thetai - xi * jnp.sin(thetai))

    rc = rmajor + rminor - xo
    xso = fourpi * xo * (rc * thetao + xo * jnp.sin(thetao))

    return xsi, xso


def plasma_volume(rmajor, rminor, xi, thetai, xo, thetao):
    """Plasma volume (m^3)."""
    third = 1.0 / 3.0

    rc = rmajor - rminor + xi
    vin = (
        2.0
        * jnp.pi
        * xi
        * (
            rc**2 * jnp.sin(thetai)
            - rc * xi * thetai
            - 0.5 * rc * xi * jnp.sin(2.0 * thetai)
            + xi * xi * jnp.sin(thetai)
            - third * xi * xi * (jnp.sin(thetai)) ** 3
        )
    )

    rc = rmajor + rminor - xo
    vout = (
        2.0
        * jnp.pi
        * xo
        * (
            rc**2 * jnp.sin(thetao)
            + rc * xo * thetao
            + 0.5 * rc * xo * jnp.sin(2.0 * thetao)
            + xo * xo * jnp.sin(thetao)
            - third * xo * xo * (jnp.sin(thetao)) ** 3
        )
    )

    return vout - vin


def plasma_cross_section(xi, thetai, xo, thetao):
    """Plasma cross-sectional area (m^2)."""
    return xo**2 * (thetao - jnp.cos(thetao) * jnp.sin(thetao)) + xi**2 * (
        thetai - jnp.cos(thetai) * jnp.sin(thetai)
    )


def sauter_geometry(a, r0, kappa, triang, square):
    """Sauter-model plasma geometry: poloidal length, surface area, poloidal area and volume."""
    w07 = square + 1.0
    eps = a / r0

    len_plasma_poloidal = (
        2.0
        * jnp.pi
        * a
        * (1.0 + 0.55 * (kappa - 1.0))
        * (1.0 + 0.08 * triang**2)
        * (1.0 + 0.2 * (w07 - 1.0))
    )

    a_plasma_surface = (
        2.0 * jnp.pi * r0 * (1.0 - 0.32 * triang * eps) * len_plasma_poloidal
    )

    a_plasma_poloidal = jnp.pi * a**2 * kappa * (1.0 + 0.52 * (w07 - 1.0))

    vol_plasma = 2.0 * jnp.pi * r0 * (1.0 - 0.25 * triang * eps) * a_plasma_poloidal

    return len_plasma_poloidal, a_plasma_surface, a_plasma_poloidal, vol_plasma


def calculate_minor_radius(rmajor, aspect):
    """Plasma minor radius (m) and inverse aspect ratio."""
    rminor = rmajor / aspect
    eps = 1.0 / aspect
    return rminor, eps


def calculate_shape_ipdg89_x_point(kappa, triang):
    """95%-surface elongation and triangularity, IPDG89 fit."""
    kappa95 = kappa / 1.12
    triang95 = triang / 1.50
    return kappa95, triang95


def calculate_shape_create_data_eu_demo_x_point(aspect, m_s_limit, triang):
    """95%-surface elongation and triangularity from the CREATE-data EU-DEMO fit, returned as (kappa95,
    kappa, triang95). The fit is valid for 2.6 < aspect < 3.6; outside it the square root radicand
    can go negative and the result is nan. kappa95 above 1.77 takes a correction that is continuous
    but not C1 at 1.77.
    """
    a = 3.68436807e0
    b = -0.27706527e0
    c = 0.87040251e0
    d = -18.83740952e0
    e = -0.27267618e0
    f = 20.5141261e0

    kappa95 = (
        -d
        - c * aspect
        - safe_sqrt(
            (c**2.0e0 - 4.0e0 * a * b) * aspect**2.0e0
            + (2.0e0 * d * c - 4.0e0 * a * e) * aspect
            + d**2.0e0
            - 4.0e0 * a * f
            + 4.0e0 * a * m_s_limit
        )
    ) / (2.0e0 * a)

    # jnp.where over both arms: the untaken arm stays finite for kappa95 > 0.
    ratio = 1.77e0 / kappa95
    corner_fudge = 0.3e0 * (kappa95 - 1.77e0) / ratio
    kappa95 = jnp.where(
        kappa95 > 1.77e0, safe_pow(kappa95, ratio) + corner_fudge, kappa95
    )

    kappa = 1.12e0 * kappa95
    triang95 = triang / 1.50e0
    return kappa95, kappa, triang95


def calculate_geometry_double_arc(rmajor, rminor, kappa, triang, f_vol_plasma):
    """Poloidal perimeter, volume, cross-section and surface area, double-arc model."""
    xi, thetai, xo, thetao = plasma_angles_arcs(rminor, kappa, triang)
    xsi, xso = plasma_surface_area(rmajor, rminor, xi, thetai, xo, thetao)

    len_plasma_poloidal = plasma_poloidal_perimeter(xi, thetai, xo, thetao)
    vol_plasma = f_vol_plasma * plasma_volume(rmajor, rminor, xi, thetai, xo, thetao)
    a_plasma_poloidal = plasma_cross_section(xi, thetai, xo, thetao)
    a_plasma_surface = xsi + xso

    return len_plasma_poloidal, vol_plasma, a_plasma_poloidal, a_plasma_surface


def calculate_geometry_sauter(rmajor, rminor, kappa, triang, plasma_square):
    """Poloidal perimeter, volume, cross-section and surface area, Sauter model."""
    len_plasma_poloidal, a_plasma_surface, a_plasma_poloidal, vol_plasma = (
        sauter_geometry(rminor, rmajor, kappa, triang, plasma_square)
    )
    return len_plasma_poloidal, vol_plasma, a_plasma_poloidal, a_plasma_surface
