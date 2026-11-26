"""Toroidal-shell area and volume formulas, shared by the first-wall, vacuum-vessel and shield models.

Elliptical shells (`eshell*`) and D-shaped shells (`dshell*`) are separate formulas, not one formula with a switch.
"""

import jax.numpy as jnp


def eshellarea(rshell, rmini, rmino, zminor):
    """Inboard, outboard and total surface areas (m^2) of a toroidal shell made of two elliptical sections."""
    elong_in = zminor / rmini
    ain = 2.0 * jnp.pi * elong_in * (jnp.pi * rshell * rmini - 2.0 * rmini * rmini)

    elong_out = zminor / rmino
    aout = 2.0 * jnp.pi * elong_out * (jnp.pi * rshell * rmino + 2.0 * rmino * rmino)

    return ain, aout, ain + aout


def dshellarea(rmajor, rminor, zminor):
    """Inboard, outboard and total surface areas (m^2) of a D-shaped toroidal shell: an inboard cylinder and an outboard semi-ellipse."""
    ain = 4.0 * zminor * jnp.pi * rmajor

    elong = zminor / rminor
    aout = 2.0 * jnp.pi * elong * (jnp.pi * rmajor * rminor + 2.0 * rminor * rminor)

    return ain, aout, ain + aout


def eshellvol(rshell, rmini, rmino, zminor, drin, drout, dz):
    """Inboard, outboard and total volumes (m^3) of a toroidal shell made of two elliptical sections."""
    # Inboard section.
    a = rmini
    b = zminor
    elong = b / a
    v1 = 2.0 * jnp.pi * elong * (0.5 * jnp.pi * rshell * a**2 - (2.0 / 3.0) * a**3)

    a = rmini + drin
    b = zminor + dz
    elong = b / a
    v2 = 2.0 * jnp.pi * elong * (0.5 * jnp.pi * rshell * a**2 - (2.0 / 3.0) * a**3)

    vin = v2 - v1

    # Outboard section.
    a = rmino
    b = zminor
    elong = b / a
    v1 = 2.0 * jnp.pi * elong * (0.5 * jnp.pi * rshell * a**2 + (2.0 / 3.0) * a**3)

    a = rmino + drout
    b = zminor + dz
    elong = b / a
    v2 = 2.0 * jnp.pi * elong * (0.5 * jnp.pi * rshell * a**2 + (2.0 / 3.0) * a**3)

    vout = v2 - v1

    return vin, vout, vin + vout


def dshellvol(rmajor, rminor, zminor, drin, drout, dz):
    """Inboard, outboard and total volumes (m^3) of a D-shaped toroidal shell."""
    # Inboard cylindrical shell -- an annulus of thickness `drin`, extruded.
    vin = 2.0 * (zminor + dz) * jnp.pi * (rmajor**2 - (rmajor - drin) ** 2)

    # Outboard elliptical section.
    a = rminor
    b = zminor
    elong = b / a
    v1 = 2.0 * jnp.pi * elong * (0.5 * jnp.pi * rmajor * a**2 + (2.0 / 3.0) * a**3)

    a = rminor + drout
    b = zminor + dz
    elong = b / a
    v2 = 2.0 * jnp.pi * elong * (0.5 * jnp.pi * rmajor * a**2 + (2.0 / 3.0) * a**3)

    vout = v2 - v1

    return vin, vout, vin + vout
