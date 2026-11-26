"""Stellarator blanket component and shield masses."""


def calculate_blanket_component_masses(
    vol_blkt_total,
    fblli2o,
    fblbe,
    den_steel,
    fblss,
    fblvd,
):
    """Blanket component masses (kg), excluding coolant, for the solid-breeder blanket:
    `(m_blkt_li2o, m_blkt_beryllium, m_blkt_steel_total, m_blkt_vanadium, m_blkt_total)`.

    There are no liquid-breeder or blanket-model variants. The densities 2010, 1850 and 5870 kg/m^3 are PROCESS's own.
    """
    m_blkt_li2o = vol_blkt_total * fblli2o * 2010.0
    m_blkt_beryllium = vol_blkt_total * fblbe * 1850.0

    m_blkt_steel_total = vol_blkt_total * den_steel * fblss
    m_blkt_vanadium = vol_blkt_total * 5870.0 * fblvd

    m_blkt_total = m_blkt_li2o + m_blkt_beryllium + m_blkt_steel_total + m_blkt_vanadium

    return (
        m_blkt_li2o,
        m_blkt_beryllium,
        m_blkt_steel_total,
        m_blkt_vanadium,
        m_blkt_total,
    )


def calculate_shield_mass(vol_shld_total, den_steel, vfshld):
    """Shield mass (kg) and penetration shield mass (kg), equal by construction."""
    whtshld = vol_shld_total * den_steel * (1.0 - vfshld)
    wpenshld = whtshld

    return whtshld, wpenshld
