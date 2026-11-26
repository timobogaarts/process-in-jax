"""Structure mass node."""


from processax.process.graphs.paths import (
    structure,
)
from processax.process.models.structure import calculate_structure_masses


def calculate_structure(
    plasma_current,
    rmajor,
    rminor,
    kappa,
    b_plasma_toroidal_on_axis,
    dr_tf_inner_bore,
    dr_tf_outboard,
    dr_tf_inboard,
    z_tf_inside_half,
    whtshld,
    m_div_plate,
    m_pf_coil_conductor_total,
    m_pf_coil_structure_total,
    m_tf_coils_total,
    m_fw_total,
    m_blkt_total,
    m_fw_blkt_div_coolant_total,
    dewmkg,
):
    """Sum the PF coil masses and the TF horizontal bore width, then compute the structure masses."""
    total_weight_pf = m_pf_coil_conductor_total + m_pf_coil_structure_total
    tf_h_width = dr_tf_inner_bore + dr_tf_outboard + dr_tf_inboard

    return calculate_structure_masses(
        ai=plasma_current,
        r0=rmajor,
        a=rminor,
        akappa=kappa,
        b0=b_plasma_toroidal_on_axis,
        tf_h_width=tf_h_width,
        tfhmax=z_tf_inside_half,
        shldmass=whtshld,
        dvrtmass=m_div_plate,
        pfmass=total_weight_pf,
        tfmass=m_tf_coils_total,
        m_fw_total=m_fw_total,
        blmass=m_blkt_total,
        m_fw_blkt_div_coolant_total=m_fw_blkt_div_coolant_total,
        dewmass=dewmkg,
    )


Structure = structure.function(
    calculate_structure,
    "fncmass",
    "aintmass",
    "clgsmass",
    "coldmass",
    "gsmass",
)
