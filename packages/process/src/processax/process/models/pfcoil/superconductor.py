"""Pure functions for PF/CS superconductor critical current density and temperature margin."""

import jax.numpy as jnp

from processax.process.models.physics.superconductors import (
    current_sharing_temperature_start,
    hijc_rebco,
    itersc,
    jcrit_nbti,
    western_superconducting_nb3sn,
)

ITER_NB3SN_B_C20MAX = 32.97
"""Upper critical field at 0 K and zero strain for the ITER Nb3Sn arm (T)."""


ITER_NB3SN_TEMP_C0MAX = 16.06
"""Critical temperature at 0 T and zero strain for the ITER Nb3Sn arm (K)."""


WST_NB3SN_B_C20MAX = 32.97
"""Upper critical field at 0 K and zero strain for the WST Nb3Sn arm (T).

Same value as the ITER arm; kept as a separate constant so the two arms can change independently.
"""


WST_NB3SN_TEMP_C0MAX = 16.06
"""Critical temperature at 0 T and zero strain for the WST Nb3Sn arm (K)."""


OLD_LUBELL_NBTI_B_C20MAX = 15.0
"""Upper critical field at 0 K and zero strain for the NbTi arm (T)."""


OLD_LUBELL_NBTI_TEMP_C0MAX = 9.3
"""Critical temperature at 0 T and zero strain for the NbTi arm (K)."""


OLD_LUBELL_NBTI_C0 = 1.0e10
"""Lubell scaling constant for the NbTi arm (A/m^2)."""


def calculate_cs_critical_current_density(
    j_crit_sc,
    f_a_cs_void,
    fcuohsu,
    a_cs_cable_space,
    a_cs_poloidal,
):
    """Filament critical current density scaled to the whole CS cross-section (A/m^2).

    Parameters
    ----------
    j_crit_sc :
        Critical current density in the superconductor filaments alone (A/m^2).
    f_a_cs_void :
        Fraction of the cable space taken by helium coolant.
    fcuohsu :
        Copper fraction of the CS cable conductor.
    a_cs_cable_space :
        CS cable-space cross-sectional area (m^2).
    a_cs_poloidal :
        CS total poloidal cross-sectional area (m^2).

    Returns
    -------
    :
        Critical current density referred to the whole CS cross-section (A/m^2).
    """
    j_crit_cable = j_crit_sc * (1.0 - fcuohsu) * (1.0 - f_a_cs_void)
    return j_crit_cable * a_cs_cable_space / a_cs_poloidal


def calculate_cs_critical_current_density_iter_nb3sn(
    b_cs_peak,
    f_a_cs_void,
    fcuohsu,
    strain,
    temp_cs_superconductor_operating,
    a_cs_cable_space,
    a_cs_poloidal,
):
    """CS critical current densities for ITER Nb3Sn (A/m^2).

    Returns (j_cs_critical, j_cs_conductor_critical): the first referred to the whole CS cross-section,
    the second to the superconductor filaments alone.

    `j_pf_wp` is not read on this arm; only the BI2212 arm uses it.

    Parameters
    ----------
    b_cs_peak :
        Peak field at the CS conductor (T).
    f_a_cs_void :
        Fraction of the cable space taken by helium coolant.
    fcuohsu :
        Copper fraction of the CS cable conductor.
    strain :
        Strain on the CS superconductor.
    temp_cs_superconductor_operating :
        Helium temperature at the peak-field point (K).
    a_cs_cable_space :
        CS cable-space cross-sectional area (m^2).
    a_cs_poloidal :
        CS total poloidal cross-sectional area (m^2).
    """
    j_crit_sc, _b_critical, _temp_critical = itersc(
        temp_conductor=temp_cs_superconductor_operating,
        b_conductor=b_cs_peak,
        strain=strain,
        b_c20max=ITER_NB3SN_B_C20MAX,
        temp_c0max=ITER_NB3SN_TEMP_C0MAX,
    )
    return (
        calculate_cs_critical_current_density(
            j_crit_sc, f_a_cs_void, fcuohsu, a_cs_cable_space, a_cs_poloidal
        ),
        j_crit_sc,
    )


def calculate_cs_critical_current_density_wst_nb3sn(
    b_cs_peak,
    f_a_cs_void,
    fcuohsu,
    strain,
    temp_cs_superconductor_operating,
    a_cs_cable_space,
    a_cs_poloidal,
):
    """CS critical current densities for WST Nb3Sn (A/m^2). Same as the ITER arm but for the critical surface.

    Parameters: see `calculate_cs_critical_current_density_iter_nb3sn`.
    """
    j_crit_sc, _b_critical, _temp_critical = western_superconducting_nb3sn(
        temp_conductor=temp_cs_superconductor_operating,
        b_conductor=b_cs_peak,
        strain=strain,
        b_c20max=WST_NB3SN_B_C20MAX,
        temp_c0max=WST_NB3SN_TEMP_C0MAX,
    )
    return (
        calculate_cs_critical_current_density(
            j_crit_sc, f_a_cs_void, fcuohsu, a_cs_cable_space, a_cs_poloidal
        ),
        j_crit_sc,
    )


def calculate_cs_strand_critical_current_density(
    j_cs_conductor_critical_flat_top_end, fcuohsu
):
    """CS strand critical current density for costing (A/m^2).

    Returns the conductor density with the copper fraction removed.

    Parameters
    ----------
    j_cs_conductor_critical_flat_top_end :
        Critical current density in the CS superconductor filaments at end of flat-top (A/m^2).
    fcuohsu :
        Copper fraction of the CS cable conductor.
    """
    return j_cs_conductor_critical_flat_top_end * (1.0 - fcuohsu)


def calculate_pf_strand_critical_current_density(
    b_pf_coil_peak, bpf2, temp_pf_peak_field, fcupfsu
):
    """PF strand critical current density for costing (A/m^2), for an NbTi PF coil.

    The value is the one of the last PF coil: the scalar is shared by all six coils and the last one wins.
    The critical-surface arm does not use the helium or copper fractions.

    Parameters
    ----------
    b_pf_coil_peak, bpf2 :
        Field at the inner and outer edge of the last PF coil (T).
    temp_pf_peak_field :
        Helium temperature at the peak-field point (K).
    fcupfsu :
        Copper fraction of the PF superconducting strand.
    """
    b_pf_peak = jnp.maximum(jnp.abs(b_pf_coil_peak), jnp.abs(bpf2))
    j_crit_sc, _temp_critical = jcrit_nbti(
        temp_conductor=temp_pf_peak_field,
        b_conductor=b_pf_peak,
        c0=OLD_LUBELL_NBTI_C0,
        b_c20max=OLD_LUBELL_NBTI_B_C20MAX,
        temp_c0max=OLD_LUBELL_NBTI_TEMP_C0MAX,
    )
    return j_crit_sc * (1.0 - fcupfsu)


HAZELTON_ZHAI_REBCO_B_C20MAX = 138.0
"""Upper critical field at zero temperature and strain for the Hazelton-Zhai REBCO arm (T)."""


HAZELTON_ZHAI_REBCO_T_C0 = 92.0
"""Critical temperature at zero field and strain for the Hazelton-Zhai REBCO arm (K)."""


def calculate_pf_strand_critical_current_density_hazelton_zhai_rebco(
    b_pf_coil_peak,
    bpf2,
    temp_pf_peak_field,
    fcupfsu,
    dr_hts_tape,
    dx_hts_tape_rebco,
    dx_hts_tape_total,
):
    """`calculate_pf_strand_critical_current_density` for REBCO tape PF coils (A/m^2).

    Also takes the tape width and thicknesses (m) of the TF coil.

    Parameters
    ----------
    b_pf_coil_peak, bpf2 :
        Field at the inner and outer edge of the last PF coil (T).
    temp_pf_peak_field :
        Helium temperature at the peak-field point (K).
    fcupfsu :
        Copper fraction of the PF superconducting strand.
    dr_hts_tape, dx_hts_tape_rebco, dx_hts_tape_total :
        Tape width, REBCO layer thickness and total tape thickness (m).
    """
    b_pf_peak = jnp.maximum(jnp.abs(b_pf_coil_peak), jnp.abs(bpf2))
    j_crit_sc, _b_critical, _temp_critical = hijc_rebco(
        temp_conductor=temp_pf_peak_field,
        b_conductor=b_pf_peak,
        b_c20max=HAZELTON_ZHAI_REBCO_B_C20MAX,
        t_c0=HAZELTON_ZHAI_REBCO_T_C0,
        dr_hts_tape=dr_hts_tape,
        dx_hts_tape_rebco=dx_hts_tape_rebco,
        dx_hts_tape_total=dx_hts_tape_total,
    )
    return j_crit_sc * (1.0 - fcupfsu)


def calculate_cs_superconductor_current_density(
    c_pf_cs_coils_peak_ma, a_cs_cable_space, f_a_cs_void, fcuohsu
):
    """CS operating current density in the superconductor filaments alone (A/m^2).

        j_pf_wp  = |c_pf_cs_coils_peak_ma[CS]| / a_cs_cable_space * 1e6
        jstrand  = j_pf_wp / (1 - fhe)
        jsc      = jstrand / (1 - fcu)

    Parameters
    ----------
    c_pf_cs_coils_peak_ma :
        Peak current in the CS (MA).
    a_cs_cable_space :
        CS cable-space cross-sectional area (m^2).
    f_a_cs_void :
        Fraction of the cable space taken by helium coolant.
    fcuohsu :
        Copper fraction of the CS cable conductor.
    """
    j_pf_wp = jnp.abs(c_pf_cs_coils_peak_ma) / a_cs_cable_space * 1.0e6
    return j_pf_wp / (1.0 - f_a_cs_void) / (1.0 - fcuohsu)


def cs_superconductor_current_density(c_pf_cs_coils_peak_ma, a_cs_cable_space, f_a_cs_void, fcuohsu, topology):
    """CS operating current density in the superconductor filaments alone (A/m^2), from the full-width current array."""
    return calculate_cs_superconductor_current_density(c_pf_cs_coils_peak_ma[topology.cs_index], a_cs_cable_space, f_a_cs_void, fcuohsu)


def _cs_current_sharing_starts(critical_surface, b_c20max, temp_c0max, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res, temp_cs_superconductor_operating):
    """Where the current-sharing temperatures' root find starts (K), at the flat-top end and at the pulse start."""

    def start(b_cs_peak):
        j_critical, _, temp_critical = critical_surface(temp_cs_superconductor_operating, b_cs_peak, str_cs_con_res, b_c20max, temp_c0max)
        return current_sharing_temperature_start(temp_cs_superconductor_operating, j_cs_superconductor, j_critical, temp_critical)

    return start(b_cs_peak_flat_top_end), start(b_cs_peak_pulse_start)


def _cs_current_sharing_residuals(critical_surface, b_c20max, temp_c0max, temp_flat_top_end, temp_pulse_start, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res):
    """`j_critical(T) / j_operating - 1` at the flat-top end and at the pulse start, zero at each current-sharing temperature."""

    def residual(temperature, b_cs_peak):
        return critical_surface(temperature, b_cs_peak, str_cs_con_res, b_c20max, temp_c0max)[0] / j_cs_superconductor - 1.0

    return residual(temp_flat_top_end, b_cs_peak_flat_top_end), residual(temp_pulse_start, b_cs_peak_pulse_start)


def cs_current_sharing_starts_iter_nb3sn(b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res, temp_cs_superconductor_operating):
    """Where the CS's current-sharing temperatures start (K), ITER Nb3Sn."""
    return _cs_current_sharing_starts(itersc, ITER_NB3SN_B_C20MAX, ITER_NB3SN_TEMP_C0MAX, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res, temp_cs_superconductor_operating)


def cs_current_sharing_residuals_iter_nb3sn(temp_cs_current_sharing_flat_top_end, temp_cs_current_sharing_pulse_start, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res):
    """The CS's current-sharing residuals, ITER Nb3Sn."""
    return _cs_current_sharing_residuals(itersc, ITER_NB3SN_B_C20MAX, ITER_NB3SN_TEMP_C0MAX, temp_cs_current_sharing_flat_top_end, temp_cs_current_sharing_pulse_start, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res)


def cs_current_sharing_starts_wst_nb3sn(b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res, temp_cs_superconductor_operating):
    """Where the CS's current-sharing temperatures start (K), WST Nb3Sn."""
    return _cs_current_sharing_starts(western_superconducting_nb3sn, WST_NB3SN_B_C20MAX, WST_NB3SN_TEMP_C0MAX, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res, temp_cs_superconductor_operating)


def cs_current_sharing_residuals_wst_nb3sn(temp_cs_current_sharing_flat_top_end, temp_cs_current_sharing_pulse_start, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res):
    """The CS's current-sharing residuals, WST Nb3Sn."""
    return _cs_current_sharing_residuals(western_superconducting_nb3sn, WST_NB3SN_B_C20MAX, WST_NB3SN_TEMP_C0MAX, temp_cs_current_sharing_flat_top_end, temp_cs_current_sharing_pulse_start, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j_cs_superconductor, str_cs_con_res)


def cs_temperature_margin(temp_cs_current_sharing_flat_top_end, temp_cs_current_sharing_pulse_start, temp_cs_superconductor_operating):
    """CS temperature margin (K): the smaller over the flat-top end and the pulse start."""
    return jnp.minimum(temp_cs_current_sharing_flat_top_end, temp_cs_current_sharing_pulse_start) - temp_cs_superconductor_operating


def calculate_cs_critical_current_densities(
    critical_surface,
    b_cs_peak_flat_top_end,
    b_cs_peak_pulse_start,
    f_a_cs_void,
    fcuohsu,
    str_cs_con_res,
    temp_cs_superconductor_operating,
    a_cs_cable_space,
    a_cs_poloidal,
):
    """CS critical current densities at both time points for one critical surface."""
    shared = {
        "f_a_cs_void": f_a_cs_void,
        "fcuohsu": fcuohsu,
        "strain": str_cs_con_res,
        "temp_cs_superconductor_operating": temp_cs_superconductor_operating,
        "a_cs_cable_space": a_cs_cable_space,
        "a_cs_poloidal": a_cs_poloidal,
    }
    j_flat_top_end, j_cond_flat_top_end = critical_surface(
        b_cs_peak=b_cs_peak_flat_top_end, **shared
    )
    j_pulse_start, j_cond_pulse_start = critical_surface(
        b_cs_peak=b_cs_peak_pulse_start, **shared
    )
    return (
        j_flat_top_end,
        j_pulse_start,
        j_cond_flat_top_end,
        j_cond_pulse_start,
        calculate_cs_strand_critical_current_density(j_cond_flat_top_end, fcuohsu),
    )


def calculate_pf_strand_critical_current_density_hazelton_zhai_rebco_topology(
    b_pf_coil_peak,
    bpf2,
    tftmp,
    fcupfsu,
    dr_tf_hts_tape,
    dx_tf_hts_tape_rebco,
    dx_tf_hts_tape_total,
    topology,
):
    """`PFStrandCriticalCurrentDensityHazeltonZhaiRebco`: picks the last PF coil's peak field out of the whole-array reads."""
    last = topology.n_pf_coils - 1
    return calculate_pf_strand_critical_current_density_hazelton_zhai_rebco(
        b_pf_coil_peak=b_pf_coil_peak[last],
        bpf2=bpf2[last],
        temp_pf_peak_field=tftmp,
        fcupfsu=fcupfsu,
        dr_hts_tape=dr_tf_hts_tape,
        dx_hts_tape_rebco=dx_tf_hts_tape_rebco,
        dx_hts_tape_total=dx_tf_hts_tape_total,
    )


def calculate_cs_critical_current_densities_iter_nb3sn(
    b_cs_peak_flat_top_end,
    b_cs_peak_pulse_start,
    f_a_cs_void,
    fcuohsu,
    str_cs_con_res,
    temp_cs_superconductor_operating,
    a_cs_cable_space,
    a_cs_poloidal,
):
    """`calculate_cs_critical_current_densities` on the ITER Nb3Sn critical surface."""
    return calculate_cs_critical_current_densities(
        calculate_cs_critical_current_density_iter_nb3sn,
        b_cs_peak_flat_top_end,
        b_cs_peak_pulse_start,
        f_a_cs_void,
        fcuohsu,
        str_cs_con_res,
        temp_cs_superconductor_operating,
        a_cs_cable_space,
        a_cs_poloidal,
    )


def calculate_cs_critical_current_densities_wst_nb3sn(
    b_cs_peak_flat_top_end,
    b_cs_peak_pulse_start,
    f_a_cs_void,
    fcuohsu,
    str_cs_con_res,
    temp_cs_superconductor_operating,
    a_cs_cable_space,
    a_cs_poloidal,
):
    """`calculate_cs_critical_current_densities` on the WST Nb3Sn critical surface."""
    return calculate_cs_critical_current_densities(
        calculate_cs_critical_current_density_wst_nb3sn,
        b_cs_peak_flat_top_end,
        b_cs_peak_pulse_start,
        f_a_cs_void,
        fcuohsu,
        str_cs_con_res,
        temp_cs_superconductor_operating,
        a_cs_cable_space,
        a_cs_poloidal,
    )
