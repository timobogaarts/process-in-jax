"""Support-structure masses: the closure for `.structure.coldmass` and its terms.

Only the superconducting TF and PF coil combination is implemented.
"""

import jax.numpy as jnp

_DENS  = 7.8e3  # kg/m^3, `structure()`'s local `dens` -- coil/gravity-support density.
_SIGAL = 2.5e7  # Pa, `structure()`'s local `sigal` -- allowable stress.


def calculate_structure_masses(
    ai,
    r0,
    a,
    akappa,
    b0,
    tf_h_width,
    tfhmax,
    shldmass,
    dvrtmass,
    pfmass,
    tfmass,
    m_fw_total,
    blmass,
    m_fw_blkt_div_coolant_total,
    dewmass,
):
    """Support-structure masses (kg) for superconducting TF and PF coils: `(fncmass, aintmass, clgsmass, coldmass, gsm)`.

    Parameters
    ----------
    ai :
        Plasma current (A).
    r0, a, akappa :
        Plasma major radius (m), minor radius (m) and elongation.
    b0 :
        Toroidal field on axis (T).
    tf_h_width, tfhmax :
        TF coil horizontal bore width (m) and maximum height (m).
    shldmass, dvrtmass, pfmass, tfmass, m_fw_total, blmass, m_fw_blkt_div_coolant_total, dewmass :
        Masses (kg) of the shield, divertor, PF coils, TF coils, first wall, blanket, coolant, and the vacuum vessel with cryostat.
    """
    # Outer PF coil fence (1990 ITER fit).
    fncmass = 2.1e-11 * ai * ai * r0 * akappa * a

    # Intercoil support between TF coils, reacting overturning moment (1990 ITER fit).
    aintmass_raw = 1.4e6 * (ai / 2.2e7) * b0 / 4.85e0 * tf_h_width**2 / 50.0e0
    # An overflowing `aintmass` is set to 1e10 kg, as in PROCESS.
    aintmass = jnp.where(jnp.isinf(aintmass_raw), 1e10, aintmass_raw)

    # Total mass of coils, support and vacuum vessel with cryostat.
    coilmass = tfmass + pfmass + aintmass + dewmass

    # Total mass of cooled components.
    coldmass = tfmass + aintmass + dewmass + pfmass

    # Coil gravity support mass.
    clgsmass = coilmass * (r0 / 6.0e0) * 9.1e0 * 9.807e0 * _DENS / _SIGAL

    # Gravity support masses, scaled from Spears algorithms (9/90).
    ws1 = m_fw_blkt_div_coolant_total + m_fw_total + blmass + shldmass + dvrtmass
    gsm1 = 5.0e0 * 9.807e0 * ws1 * _DENS / _SIGAL  # Torus leg support.

    ws2 = ws1 + tfmass + pfmass + aintmass + clgsmass
    # Ring beam.
    gsm2 = 1.0e-3 * 34.77e0 * (r0 + 1.0e0) * jnp.sqrt(0.001e0 * ws2) * _DENS

    gsm3 = 1.0e-6 * 0.3e0 * (tfhmax + 2.0e0) * ws2 * _DENS  # Ring legs.

    gsm = gsm1 + gsm2 + gsm3

    return fncmass, aintmass, clgsmass, coldmass, gsm
