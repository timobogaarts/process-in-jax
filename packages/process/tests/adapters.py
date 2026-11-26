"""Port-side adapters of the reference-data suite, written against ``processax.process``.

Each is the old suite's non-plain ``ported`` (a composition of port functions, a
binding of a constant, a reshaping of the output) and nothing here imports upstream
PROCESS. ``reference/*.json`` names them as ``adapters:<name>``.

Loaders removed from the package are handled here, from the recorded fixtures:
``helium_properties_at_quench_nodes`` (CoolProp) is replaced by the table the recorder
computed with it for the very temperatures the samples use (``reference/fixtures.json``).
"""

import functools
import inspect
import json
import pathlib

import equinox as eqx
import jax.numpy as jnp
import optimistix as optx
from processax.process.models.blankets.hcpb import calculate_centrepost_neutronics_spherical_tokamak_superconducting
from processax.process.models.blankets.hcpb import calculate_nuclear_heating_renormalisation_double_null_spherical_tokamak
from processax.process.models.blankets.hcpb import calculate_nuclear_heating_renormalisation_single_null_spherical_tokamak
from processax.process.models.build import calculate_dr_shld_vv_gap_outboard
from processax.process.models.build import calculate_dr_tf_inner_bore
from processax.process.models.build import calculate_dr_tf_outboard_superconducting
from processax.process.models.build import calculate_dx_tf_wp_conductor_max_superconducting
from processax.process.models.build import calculate_r_shld_outboard_outer
from processax.process.models.build import calculate_r_tf_inboard_radii_tf_outside_cs
from processax.process.models.build import calculate_r_tf_outboard_mid
from processax.process.models.build import calculate_r_tf_outboard_mid_unrippled
from processax.process.models.build import plasma_outboard_edge_toroidal_ripple_fitted
from processax.process.models.pfcoil import REFERENCE_TOPOLOGY, SPHERICAL_TOKAMAK_TOPOLOGY
from processax.process.models.pfcoil.currents import calculate_cs_flux_swing
from processax.process.models.pfcoil.currents import calculate_equilibrium_currents
from processax.process.models.pfcoil.currents import calculate_plasma_initiation_currents
from processax.process.models.pfcoil.currents import calculate_plasma_initiation_currents_no_central_solenoid
from processax.process.models.pfcoil.currents import calculate_time_point_currents
from processax.process.models.pfcoil.currents import calculate_time_point_currents_no_central_solenoid
from processax.process.models.pfcoil.fields import calculate_coil_current_waveform
from processax.process.models.pfcoil.fields import calculate_pf_coil_peak_fields
from processax.process.models.pfcoil.fields import calculate_pf_coil_peak_fields_no_central_solenoid
from processax.process.models.pfcoil.geometry import calculate_cs_geometry
from processax.process.models.pfcoil.geometry import calculate_pf_coil_group_positions
from processax.process.models.pfcoil.geometry import calculate_pf_coil_positions
from processax.process.models.pfcoil.geometry import calculate_pf_coil_positions_no_central_solenoid
from processax.process.models.pfcoil.masses import calculate_pf_coil_masses
from processax.process.models.pfcoil.masses import calculate_pf_coil_masses_no_central_solenoid
from processax.process.models.pfcoil.masses import calculate_pf_coil_sizes
from processax.process.models.pfcoil.masses import calculate_pf_coil_sizes_no_central_solenoid
from processax.process.models.pfcoil.volt_seconds import calculate_pf_coil_turn_currents
from processax.process.models.pfcoil.volt_seconds import calculate_pf_volt_seconds_no_central_solenoid
from processax.process.models.stellarator.coils.calculate import calculate_durham_nbti_winding_pack_intersect_inputs
from processax.process.models.stellarator.coils.calculate import calculate_iter_nb3sn_winding_pack_intersect_inputs
from processax.process.models.stellarator.coils.calculate import calculate_wst_nb3sn_winding_pack_intersect_inputs
from processax.process.models.stellarator.coils.coils import intersect_residual
from processax.process.models.vacuum.vacuum import (
    SP_COMPOUND_CRYOPUMP,
    SP_TURBOMOLECULAR,
    XMULT,
    calculate_duct_lengths,
    calculate_duct_shield,
    duct_diameter_residual,
)
from processax.process.models.pfcoil.superconductor import (
    calculate_cs_superconductor_current_density,
    cs_current_sharing_residuals_iter_nb3sn,
    cs_current_sharing_residuals_wst_nb3sn,
    cs_current_sharing_starts_iter_nb3sn,
    cs_current_sharing_starts_wst_nb3sn,
    cs_temperature_margin,
)
from processax.process.models.tfcoil.croco import (
    tf_current_sharing_residual_gl_rebco,
    tf_current_sharing_residual_hijc_rebco,
    tf_current_sharing_start_rebco,
)
from processax.process.models.tfcoil.superconducting import (
    tf_current_sharing_residual_iter_nb3sn,
    tf_current_sharing_residual_lubell_nbti,
    tf_current_sharing_residual_wst_nb3sn,
    tf_current_sharing_start_iter_nb3sn,
    tf_current_sharing_start_lubell_nbti,
    tf_current_sharing_start_wst_nb3sn,
)
from processax.process.models.vacuum.vacuum import _duct_target_given
from processax.process.models.vacuum.vacuum import _derive_vacuum_locals


def _ported_centrepost_and_renormalisation_spherical(renormalise, **kwargs):
    """`CentrepostNeutronicsSphericalTokamakSuperconducting` then the renormalisation.

    The graph edge between the two nodes written out as a composition -- the two mints
    `.ccfe_hcpb.f_geom_cp` and `.fwbs.pnuc_cp_tf` crossing from the first to the second,
    in the order `Blocking.scc` puts them in.
    """
    (
        f_geom_cp,
        neut_flux_cp,
        pnuc_cp_tf,
        _p_cp_shield_nuclear_heat_mw_fit,
        pnuc_cp,
    ) = calculate_centrepost_neutronics_spherical_tokamak_superconducting(
        kwargs["rmajor"],
        kwargs["rminor"],
        kwargs["triang"],
        kwargs["dr_fw_plasma_gap_inboard"],
        kwargs["z_plasma_xpoint_upper"],
        kwargs["r_sh_inboard_out"],
        kwargs["p_neutron_total_mw"],
        kwargs["dr_shld_inboard"],
    )

    (
        pnuc_tot_blk_sector,
        p_fw_nuclear_heat_total_mw,
        p_blkt_nuclear_heat_total_mw,
        p_shld_nuclear_heat_mw,
        p_tf_nuclear_heat_mw,
        p_cp_shield_nuclear_heat_mw,
        p_blkt_multiplication_mw,
    ) = renormalise(
        kwargs["p_fw_nuclear_heat_total_mw_unnormalised"],
        kwargs["p_blkt_nuclear_heat_total_mw_unnormalised"],
        kwargs["p_shld_nuclear_heat_mw_unnormalised"],
        kwargs["p_tf_nuclear_heat_mw_unnormalised"],
        kwargs["f_ster_div_single"],
        kwargs["f_p_blkt_multiplication"],
        kwargs["p_neutron_total_mw"],
        f_geom_cp,
        pnuc_cp_tf,
    )

    return (
        pnuc_cp_tf,
        pnuc_cp,
        neut_flux_cp,
        pnuc_tot_blk_sector,
        p_fw_nuclear_heat_total_mw,
        p_blkt_nuclear_heat_total_mw,
        p_shld_nuclear_heat_mw,
        p_tf_nuclear_heat_mw,
        p_cp_shield_nuclear_heat_mw,
        p_blkt_multiplication_mw,
    )

def _ported_centrepost_and_renormalisation_single_null(**kwargs):
    """The composition at `n_divertors == 1`."""
    return _ported_centrepost_and_renormalisation_spherical(
        calculate_nuclear_heating_renormalisation_single_null_spherical_tokamak,
        **kwargs,
    )

def _ported_centrepost_and_renormalisation_double_null(**kwargs):
    """The composition at `n_divertors == 2`."""
    return _ported_centrepost_and_renormalisation_spherical(
        calculate_nuclear_heating_renormalisation_double_null_spherical_tokamak,
        **kwargs,
    )


def _ported_pf_coil_chain(
    z_tf_inside_half,
    f_z_cs_tf_internal,
    dr_cs,
    dr_cs_bore,
    z_tf_top,
    dz_tf_upper_lower_midplane,
    rpf2,
    zref,
    r_tf_outboard_out,
    dr_pf_tf_outboard_out_offset,
    rmajor,
    rminor,
    kappa,
    triang,
    aspect,
    plasma_current,
    beta_poloidal_vol_avg,
    ind_plasma_internal_norm,
    vs_plasma_ramp_required,
    alfapf,
    j_cs_flat_top_end,
    f_j_cs_start_pulse_end_flat_top,
    ind_pf_cs_plasma_mutual_column,
    n_pf_coil_turns_previous,
    j_pf_coil_wp_peak,
    c_pf_coil_turn_peak_input,
    pf_current_safety_factor,
    f_a_pf_coil_void,
    sigpfcf,
    sigpfcalw,
    den_steel,
    den_pf_conductor,
    den_cs_conductor,
    f_a_cs_turn_steel,
    f_a_cs_void,
):
    """The package's public functions composed in `PFCoil.pfcoil()`'s own order.

    Not part of the port: nothing here computes anything the port does not already
    compute, and no node binds this. It exists so that the inline blocks of `pfcoil()`
    have PROCESS's `pfcoil()` as an oracle instead of a re-implementation.
    """
    (
        z_cs_upper,
        z_cs_lower,
        _r_cs_coil_middle,
        r_cs_middle,
        _z_cs_middle,
        r_cs_outer,
        r_cs_inner,
        a_cs_poloidal,
        _a_cs_toroidal,
        dz_cs_full,
        _dr_cs_full,
    ) = calculate_cs_geometry(
        z_tf_inside_half=z_tf_inside_half,
        f_z_cs_tf_internal=f_z_cs_tf_internal,
        dr_cs=dr_cs,
        dr_cs_bore=dr_cs_bore,
    )

    r_pf_outside_tf_midplane = r_tf_outboard_out + dr_pf_tf_outboard_out_offset
    r_group, z_group = calculate_pf_coil_group_positions(
        rmajor=rmajor,
        rminor=rminor,
        triang=triang,
        rpf2=rpf2,
        z_tf_top=z_tf_top,
        dz_tf_upper_lower_midplane=dz_tf_upper_lower_midplane,
        zref=zref,
        r_pf_outside_tf_midplane=r_pf_outside_tf_midplane,
        rref=None,
        topology=REFERENCE_TOPOLOGY,
        r_pf_outside_tf_is_constant=False,
    )
    r_pf_coil_middle, z_pf_coil_middle = calculate_pf_coil_positions(
        r_pf_coil_middle_group_array=r_group,
        z_pf_coil_middle_group_array=z_group,
        r_cs_middle=r_cs_middle,
        topology=REFERENCE_TOPOLOGY,
    )

    j_cs_pulse_start = j_cs_flat_top_end * f_j_cs_start_pulse_end_flat_top

    ssq0, ccl0 = calculate_plasma_initiation_currents(
        rmajor=rmajor,
        rminor=rminor,
        r_pf_coil_middle_group_array=r_group,
        z_pf_coil_middle_group_array=z_group,
        r_cs_middle=r_cs_middle,
        dz_cs_full=dz_cs_full,
        a_cs_poloidal=a_cs_poloidal,
        j_cs_flat_top_end=j_cs_flat_top_end,
        f_j_cs_start_pulse_end_flat_top=f_j_cs_start_pulse_end_flat_top,
        alfapf=alfapf,
        topology=REFERENCE_TOPOLOGY,
    )
    ccls, b_plasma_vertical_required = calculate_equilibrium_currents(
        rmajor=rmajor,
        rminor=rminor,
        kappa=kappa,
        aspect=aspect,
        plasma_current=plasma_current,
        beta_poloidal_vol_avg=beta_poloidal_vol_avg,
        ind_plasma_internal_norm=ind_plasma_internal_norm,
        r_pf_coil_middle_group_array=r_group,
        z_pf_coil_middle_group_array=z_group,
        alfapf=alfapf,
        topology=REFERENCE_TOPOLOGY,
    )
    f_j_cs_start_end_flat_top = calculate_cs_flux_swing(
        ccls=ccls,
        ind_pf_cs_plasma_mutual_column=ind_pf_cs_plasma_mutual_column,
        n_pf_coil_turns=n_pf_coil_turns_previous,
        vs_plasma_ramp_required=vs_plasma_ramp_required,
        dr_cs_bore=dr_cs_bore,
        dr_cs=dr_cs,
        dz_cs_full=dz_cs_full,
        a_cs_poloidal=a_cs_poloidal,
        j_cs_flat_top_end=j_cs_flat_top_end,
        f_j_cs_start_pulse_end_flat_top=f_j_cs_start_pulse_end_flat_top,
        topology=REFERENCE_TOPOLOGY,
    )
    c_start, c_flat, c_end = calculate_time_point_currents(
        ccl0=ccl0,
        ccls=ccls,
        a_cs_poloidal=a_cs_poloidal,
        j_cs_flat_top_end=j_cs_flat_top_end,
        f_j_cs_start_pulse_end_flat_top=f_j_cs_start_pulse_end_flat_top,
        f_j_cs_start_end_flat_top=f_j_cs_start_end_flat_top,
        topology=REFERENCE_TOPOLOGY,
    )
    c_peak, f_c_peak_time = calculate_coil_current_waveform(c_start, c_flat, c_end)

    # `pfcoil()`'s own tail (`pfcoil.py:1082-1111`) -- added to the chain 2026-08-27
    # with `volt_seconds.py::PFCoilTurnCurrents`, whose only PROCESS oracle this is.
    c_pf_coil_turn = calculate_pf_coil_turn_currents(
        f_c_pf_cs_peak_time_array=f_c_peak_time,
        c_pf_coil_turn_peak_input=c_pf_coil_turn_peak_input,
        c_pf_cs_coils_peak_ma=c_peak,
        plasma_current=plasma_current,
        topology=REFERENCE_TOPOLOGY,
    )

    (
        n_pf_coil_turns,
        r_pf_coil_inner,
        r_pf_coil_outer,
        z_pf_coil_upper,
        z_pf_coil_lower,
        r_pf_coil_outer_max,
    ) = calculate_pf_coil_sizes(
        c_pf_cs_coils_peak_ma=c_peak,
        j_pf_coil_wp_peak=j_pf_coil_wp_peak,
        c_pf_coil_turn_peak_input=c_pf_coil_turn_peak_input,
        r_pf_coil_middle=r_pf_coil_middle,
        z_pf_coil_middle=z_pf_coil_middle,
        pf_current_safety_factor=pf_current_safety_factor,
        r_cs_inner=r_cs_inner,
        r_cs_outer=r_cs_outer,
        z_cs_upper=z_cs_upper,
        z_cs_lower=z_cs_lower,
        topology=REFERENCE_TOPOLOGY,
    )

    b_pf_coil_peak, bpf2 = calculate_pf_coil_peak_fields(
        c_pf_cs_coil_pulse_start_ma=c_start,
        c_pf_cs_coil_flat_top_ma=c_flat,
        c_pf_cs_coil_pulse_end_ma=c_end,
        r_pf_coil_middle=r_pf_coil_middle,
        z_pf_coil_middle=z_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        r_pf_coil_middle_group_array=r_group,
        z_pf_coil_middle_group_array=z_group,
        r_cs_middle=r_cs_middle,
        dz_cs_full=dz_cs_full,
        a_cs_poloidal=a_cs_poloidal,
        j_cs_pulse_start=j_cs_pulse_start,
        j_cs_flat_top_end=j_cs_flat_top_end,
        rmajor=rmajor,
        plasma_current=plasma_current,
        topology=REFERENCE_TOPOLOGY,
    )

    (
        m_pf_coil_conductor,
        m_pf_coil_structure,
        pfcaseth,
        m_pf_coil_conductor_total,
        m_pf_coil_structure_total,
        m_pf_coil_max,
        ricpf,
        a_cs_steel_poloidal,
        a_cs_cable_space,
    ) = calculate_pf_coil_masses(
        c_pf_cs_coils_peak_ma=c_peak,
        j_pf_coil_wp_peak=j_pf_coil_wp_peak,
        n_pf_coil_turns=n_pf_coil_turns,
        r_pf_coil_middle=r_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        b_pf_coil_peak=b_pf_coil_peak,
        bpf2=bpf2,
        f_a_pf_coil_void=f_a_pf_coil_void,
        pf_current_safety_factor=pf_current_safety_factor,
        sigpfcf=sigpfcf,
        sigpfcalw=sigpfcalw,
        den_steel=den_steel,
        den_pf_conductor=den_pf_conductor,
        den_cs_conductor=den_cs_conductor,
        a_cs_poloidal=a_cs_poloidal,
        f_a_cs_turn_steel=f_a_cs_turn_steel,
        f_a_cs_void=f_a_cs_void,
        topology=REFERENCE_TOPOLOGY,
    )

    return (
        m_pf_coil_conductor_total,
        m_pf_coil_structure_total,
        r_pf_coil_outer,
        m_pf_coil_conductor,
        m_pf_coil_structure,
        pfcaseth,
        m_pf_coil_max,
        ricpf,
        a_cs_steel_poloidal,
        a_cs_cable_space,
        r_pf_coil_outer_max,
        n_pf_coil_turns,
        r_pf_coil_inner,
        z_pf_coil_upper,
        z_pf_coil_lower,
        r_pf_coil_middle,
        z_pf_coil_middle,
        ccl0,
        ccls,
        ssq0,
        b_plasma_vertical_required,
        f_j_cs_start_end_flat_top,
        c_start,
        c_flat,
        c_end,
        c_peak,
        b_pf_coil_peak,
        bpf2,
        r_pf_outside_tf_midplane,
        a_cs_poloidal,
        dz_cs_full,
        c_pf_coil_turn,
    )

def _ported_pf_coil_chain_no_central_solenoid(
    z_tf_top,
    dz_tf_upper_lower_midplane,
    rpf2,
    zref,
    rref,
    r_tf_outboard_out,
    dr_pf_tf_outboard_out_offset,
    rmajor,
    rminor,
    kappa,
    triang,
    aspect,
    plasma_current,
    beta_poloidal_vol_avg,
    ind_plasma_internal_norm,
    alfapf,
    f_j_cs_start_pulse_end_flat_top,
    j_pf_coil_wp_peak,
    c_pf_coil_turn_peak_input,
    pf_current_safety_factor,
    f_a_pf_coil_void,
    sigpfcf,
    sigpfcalw,
    den_steel,
    den_pf_conductor,
):
    """`_ported_pf_coil_chain`'s sibling, composed in the same order without a central solenoid.

    Ten declared inputs fewer, which is the whole point of the arm: nothing here reads
    the CS's geometry, its current density, its steel fraction or its conductor density,
    because `ohcalc` is never entered on this machine and no CS field has a producer.
    """
    r_pf_outside_tf_midplane = r_tf_outboard_out + dr_pf_tf_outboard_out_offset
    r_group, z_group = calculate_pf_coil_group_positions(
        rmajor=rmajor,
        rminor=rminor,
        triang=triang,
        rpf2=rpf2,
        z_tf_top=z_tf_top,
        dz_tf_upper_lower_midplane=dz_tf_upper_lower_midplane,
        zref=zref,
        r_pf_outside_tf_midplane=r_pf_outside_tf_midplane,
        rref=rref,
        topology=SPHERICAL_TOKAMAK_TOPOLOGY,
        r_pf_outside_tf_is_constant=True,
    )
    r_pf_coil_middle, z_pf_coil_middle = calculate_pf_coil_positions_no_central_solenoid(
        r_pf_coil_middle_group_array=r_group,
        z_pf_coil_middle_group_array=z_group,
        topology=SPHERICAL_TOKAMAK_TOPOLOGY,
    )

    ssq0, ccl0 = calculate_plasma_initiation_currents_no_central_solenoid(
        rmajor=rmajor,
        rminor=rminor,
        r_pf_coil_middle_group_array=r_group,
        z_pf_coil_middle_group_array=z_group,
        alfapf=alfapf,
        topology=SPHERICAL_TOKAMAK_TOPOLOGY,
    )
    ccls, b_plasma_vertical_required = calculate_equilibrium_currents(
        rmajor=rmajor,
        rminor=rminor,
        kappa=kappa,
        aspect=aspect,
        plasma_current=plasma_current,
        beta_poloidal_vol_avg=beta_poloidal_vol_avg,
        ind_plasma_internal_norm=ind_plasma_internal_norm,
        r_pf_coil_middle_group_array=r_group,
        z_pf_coil_middle_group_array=z_group,
        alfapf=alfapf,
        topology=SPHERICAL_TOKAMAK_TOPOLOGY,
    )
    (
        c_start,
        c_flat,
        c_end,
        f_j_cs_start_end_flat_top,
    ) = calculate_time_point_currents_no_central_solenoid(
        ccl0=ccl0,
        ccls=ccls,
        f_j_cs_start_pulse_end_flat_top=f_j_cs_start_pulse_end_flat_top,
        topology=SPHERICAL_TOKAMAK_TOPOLOGY,
    )
    c_peak, f_c_peak_time = calculate_coil_current_waveform(c_start, c_flat, c_end)

    (
        n_pf_coil_turns,
        r_pf_coil_inner,
        r_pf_coil_outer,
        z_pf_coil_upper,
        z_pf_coil_lower,
        r_pf_coil_outer_max,
    ) = calculate_pf_coil_sizes_no_central_solenoid(
        c_pf_cs_coils_peak_ma=c_peak,
        j_pf_coil_wp_peak=j_pf_coil_wp_peak,
        c_pf_coil_turn_peak_input=c_pf_coil_turn_peak_input,
        r_pf_coil_middle=r_pf_coil_middle,
        z_pf_coil_middle=z_pf_coil_middle,
        pf_current_safety_factor=pf_current_safety_factor,
        topology=SPHERICAL_TOKAMAK_TOPOLOGY,
    )

    b_pf_coil_peak, bpf2 = calculate_pf_coil_peak_fields_no_central_solenoid(
        c_pf_cs_coil_pulse_start_ma=c_start,
        c_pf_cs_coil_flat_top_ma=c_flat,
        c_pf_cs_coil_pulse_end_ma=c_end,
        r_pf_coil_middle=r_pf_coil_middle,
        z_pf_coil_middle=z_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        rmajor=rmajor,
        plasma_current=plasma_current,
        topology=SPHERICAL_TOKAMAK_TOPOLOGY,
    )

    (
        m_pf_coil_conductor,
        m_pf_coil_structure,
        pfcaseth,
        m_pf_coil_conductor_total,
        m_pf_coil_structure_total,
        m_pf_coil_max,
        ricpf,
    ) = calculate_pf_coil_masses_no_central_solenoid(
        c_pf_cs_coils_peak_ma=c_peak,
        j_pf_coil_wp_peak=j_pf_coil_wp_peak,
        n_pf_coil_turns=n_pf_coil_turns,
        r_pf_coil_middle=r_pf_coil_middle,
        r_pf_coil_inner=r_pf_coil_inner,
        r_pf_coil_outer=r_pf_coil_outer,
        z_pf_coil_upper=z_pf_coil_upper,
        z_pf_coil_lower=z_pf_coil_lower,
        b_pf_coil_peak=b_pf_coil_peak,
        bpf2=bpf2,
        f_a_pf_coil_void=f_a_pf_coil_void,
        pf_current_safety_factor=pf_current_safety_factor,
        sigpfcf=sigpfcf,
        sigpfcalw=sigpfcalw,
        den_steel=den_steel,
        den_pf_conductor=den_pf_conductor,
        topology=SPHERICAL_TOKAMAK_TOPOLOGY,
    )

    return (
        m_pf_coil_conductor_total,
        m_pf_coil_structure_total,
        m_pf_coil_conductor,
        m_pf_coil_structure,
        pfcaseth,
        m_pf_coil_max,
        ricpf,
        r_pf_coil_outer_max,
        n_pf_coil_turns,
        r_pf_coil_inner,
        r_pf_coil_outer,
        z_pf_coil_upper,
        z_pf_coil_lower,
        r_pf_coil_middle,
        z_pf_coil_middle,
        ccl0,
        ccls,
        ssq0,
        b_plasma_vertical_required,
        f_j_cs_start_end_flat_top,
        c_start,
        c_flat,
        c_end,
        c_peak,
        f_c_peak_time,
        b_pf_coil_peak,
        bpf2,
        r_pf_outside_tf_midplane,
    )


def _ported_pf_volt_seconds_no_central_solenoid(ind_plasma_row, c_pf_coil_turn_rows):
    """`calculate_pf_volt_seconds_no_central_solenoid` from the plasma row of the mutual inductances and the coil rows of the turn currents."""
    n = SPHERICAL_TOKAMAK_TOPOLOGY.n_pf_coils
    plasma = SPHERICAL_TOKAMAK_TOPOLOGY.plasma_index
    ind = jnp.zeros((plasma + 1, plasma + 1)).at[plasma, :n].set(ind_plasma_row)
    c_turn = jnp.zeros((plasma + 1, 6)).at[:n, :].set(c_pf_coil_turn_rows)
    return calculate_pf_volt_seconds_no_central_solenoid(
        ind_pf_cs_plasma_mutual=ind,
        c_pf_coil_turn=c_turn,
        topology=SPHERICAL_TOKAMAK_TOPOLOGY,
    )


_BASELINE_BUILD = {
    "dr_bore": 2.003843190236783,
    "dr_cs": 0.546816593988753,
    "dr_cs_tf_gap": 0.08,
    "fseppc": 350000000.0,
    "fcspc": 0.6,
    "sigallpc": 300000000.0,
}
"""The inboard CS build of the old suite's ``BASELINE["build"]``, the six fields read."""


def _ported_outboard_build(
    rmajor,
    rminor,
    dr_fw_plasma_gap_outboard,
    dr_fw_outboard,
    dr_blkt_outboard,
    dr_shld_outboard,
    dr_shld_blkt_gap,
    dr_vv_outboard,
    gapomin,
    dr_shld_thermal_outboard,
    dr_tf_shld_gap,
    dr_tf_inboard,
    ripple_b_tf_plasma_edge_max,
    n_tf_coils,
    dx_tf_wp_primary_toroidal,
    dx_tf_wp_insulation,
    dx_tf_wp_insertion_gap,
):
    """The six ported functions `calculate_radial_build:1883-1977` covers, composed.

    Mirrors PROCESS's own order exactly, including its *two* calls to the ripple fit:
    the first supplies `r_tf_outboard_midmin`, the second the surviving
    `.tfcoil.ripple_b_tf_plasma_edge` at the final leg radius.
    """
    r_shld_outboard_outer = calculate_r_shld_outboard_outer(
        rmajor,
        rminor,
        dr_fw_plasma_gap_outboard,
        dr_fw_outboard,
        dr_blkt_outboard,
        dr_shld_outboard,
    )
    dr_tf_outboard = calculate_dr_tf_outboard_superconducting(dr_tf_inboard)
    r_tf_outboard_mid_unrippled = calculate_r_tf_outboard_mid_unrippled(
        r_shld_outboard_outer,
        dr_shld_blkt_gap,
        dr_vv_outboard,
        gapomin,
        dr_shld_thermal_outboard,
        dr_tf_shld_gap,
        dr_tf_outboard,
    )
    dx_tf_wp_conductor_max = calculate_dx_tf_wp_conductor_max_superconducting(
        dx_tf_wp_primary_toroidal, dx_tf_wp_insulation, dx_tf_wp_insertion_gap
    )
    _, r_tf_outboard_midmin = plasma_outboard_edge_toroidal_ripple_fitted(
        ripple_b_tf_plasma_edge_max,
        r_tf_outboard_mid_unrippled,
        n_tf_coils,
        rmajor,
        rminor,
        dx_tf_wp_conductor_max,
    )
    r_tf_outboard_mid = calculate_r_tf_outboard_mid(
        r_tf_outboard_mid_unrippled, r_tf_outboard_midmin
    )
    dr_shld_vv_gap_outboard = calculate_dr_shld_vv_gap_outboard(
        r_tf_outboard_mid,
        dr_tf_outboard,
        dr_vv_outboard,
        r_shld_outboard_outer,
        dr_shld_thermal_outboard,
        dr_tf_shld_gap,
        dr_shld_blkt_gap,
    )
    ripple_b_tf_plasma_edge, _ = plasma_outboard_edge_toroidal_ripple_fitted(
        ripple_b_tf_plasma_edge_max,
        r_tf_outboard_mid,
        n_tf_coils,
        rmajor,
        rminor,
        dx_tf_wp_conductor_max,
    )
    # The inboard half of the bore, from the same `BASELINE` fields PROCESS reads at
    # `:1691-1735`. Only `dr_tf_inboard` varies with the sample; the CS build above it
    # is fixed, exactly as `_reference_ripple_superconducting` fixes the winding pack.
    *_, r_tf_inboard_mid, _ = calculate_r_tf_inboard_radii_tf_outside_cs(
        _BASELINE_BUILD["dr_bore"],
        _BASELINE_BUILD["dr_cs"],
        _BASELINE_BUILD["fseppc"],
        _BASELINE_BUILD["fcspc"],
        _BASELINE_BUILD["sigallpc"],
        _BASELINE_BUILD["dr_cs_tf_gap"],
        dr_tf_inboard,
    )
    return (
        r_shld_outboard_outer,
        dr_tf_outboard,
        r_tf_outboard_mid,
        dr_shld_vv_gap_outboard,
        ripple_b_tf_plasma_edge,
        calculate_dr_tf_inner_bore(
            r_tf_outboard_mid, dr_tf_outboard, r_tf_inboard_mid, dr_tf_inboard
        ),
    )


_FIXTURES = pathlib.Path(__file__).parent / "reference" / "fixtures.json"


def _newton(residual, start):
    """The root of `residual` from `start`, far tighter than a graph's `Newton()`: a contract checks the equation, not a driver's setting."""
    return optx.root_find(lambda u, _: residual(u), optx.Newton(rtol=1e-12, atol=1e-12), start, max_steps=64).value


def _solved_tf_margin(start, residual):
    """A TF margin as a run has it: the family's residual solved from its start, less the operating temperature. Called with the
    residual's arguments and `tftmp`."""
    names = (*list(inspect.signature(residual).parameters)[1:], "tftmp")

    def solved(**inputs):
        given = {k: v for k, v in inputs.items() if k != "tftmp"}
        first = start(**{k: inputs[k] for k in inspect.signature(start).parameters})
        return _newton(lambda t: residual(t, **given), jnp.asarray(first, dtype=float)) - inputs["tftmp"]

    solved.__signature__ = inspect.Signature([inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY) for n in names])
    return solved


def _tf_margin_residual(residual):
    """The family's residual at a margin."""

    def at_margin(solution, *, tftmp, **inputs):
        return residual(solution + tftmp, **inputs)

    return at_margin


solved_tf_margin_iter_nb3sn    = _solved_tf_margin(tf_current_sharing_start_iter_nb3sn, tf_current_sharing_residual_iter_nb3sn)
solved_tf_margin_wst_nb3sn     = _solved_tf_margin(tf_current_sharing_start_wst_nb3sn, tf_current_sharing_residual_wst_nb3sn)
solved_tf_margin_lubell_nbti   = _solved_tf_margin(tf_current_sharing_start_lubell_nbti, tf_current_sharing_residual_lubell_nbti)
solved_tf_margin_gl_rebco      = _solved_tf_margin(tf_current_sharing_start_rebco, tf_current_sharing_residual_gl_rebco)
solved_tf_margin_hijc_rebco    = _solved_tf_margin(tf_current_sharing_start_rebco, tf_current_sharing_residual_hijc_rebco)
residual_tf_margin_iter_nb3sn  = _tf_margin_residual(tf_current_sharing_residual_iter_nb3sn)
residual_tf_margin_wst_nb3sn   = _tf_margin_residual(tf_current_sharing_residual_wst_nb3sn)
residual_tf_margin_lubell_nbti = _tf_margin_residual(tf_current_sharing_residual_lubell_nbti)
residual_tf_margin_gl_rebco    = _tf_margin_residual(tf_current_sharing_residual_gl_rebco)
residual_tf_margin_hijc_rebco  = _tf_margin_residual(tf_current_sharing_residual_hijc_rebco)


def _solved_cs_margin(starts, residuals):
    """The CS margin as a run has it, from the CS's own peak current: the family's residuals solved from their starts."""

    def solved(b_cs_peak_flat_top_end, b_cs_peak_pulse_start, c_pf_cs_coils_peak_ma, a_cs_cable_space, f_a_cs_void, fcuohsu, str_cs_con_res, temp_cs_superconductor_operating):
        j = calculate_cs_superconductor_current_density(c_pf_cs_coils_peak_ma, a_cs_cable_space, f_a_cs_void, fcuohsu)
        first = tuple(jnp.asarray(t, dtype=float) for t in starts(b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j, str_cs_con_res, temp_cs_superconductor_operating))
        temps = _newton(lambda t: residuals(t[0], t[1], b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j, str_cs_con_res), first)
        return cs_temperature_margin(temps[0], temps[1], temp_cs_superconductor_operating)

    return solved


def _cs_margin_residual(residuals):
    """The margin is the lower of two temperatures, so one of the family's two residuals vanishes at it: the smaller."""

    def at_margin(solution, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, c_pf_cs_coils_peak_ma, a_cs_cable_space, f_a_cs_void, fcuohsu, str_cs_con_res, temp_cs_superconductor_operating):
        j = calculate_cs_superconductor_current_density(c_pf_cs_coils_peak_ma, a_cs_cable_space, f_a_cs_void, fcuohsu)
        t = solution + temp_cs_superconductor_operating
        at_flat_top_end, at_pulse_start = residuals(t, t, b_cs_peak_flat_top_end, b_cs_peak_pulse_start, j, str_cs_con_res)
        return jnp.minimum(jnp.abs(at_flat_top_end), jnp.abs(at_pulse_start))

    return at_margin


solved_cs_margin_iter_nb3sn   = _solved_cs_margin(cs_current_sharing_starts_iter_nb3sn, cs_current_sharing_residuals_iter_nb3sn)
solved_cs_margin_wst_nb3sn    = _solved_cs_margin(cs_current_sharing_starts_wst_nb3sn, cs_current_sharing_residuals_wst_nb3sn)
residual_cs_margin_iter_nb3sn = _cs_margin_residual(cs_current_sharing_residuals_iter_nb3sn)
residual_cs_margin_wst_nb3sn  = _cs_margin_residual(cs_current_sharing_residuals_wst_nb3sn)


# ---- residuals of the iterative (tier-2) contracts: `(solution, **kwargs) -> array` ----


def solve_duct_diameter(l1, l2, l3, xmult_i, ceff_i):
    """The duct residual answered by optimistix's Newton from d = 1, as in a graph, to the contract's own tolerance."""
    solver = optx.Newton(rtol=1e-12, atol=1e-12)
    return optx.root_find(lambda d, _: duct_diameter_residual(d, l1, l2, l3, xmult_i, ceff_i), solver, jnp.asarray(1.0)).value


def residual_duct_diameter(solution, l1, l2, l3, xmult_i, ceff_i):
    """The duct-diameter Newton solve's defining equation at the solution."""
    return duct_diameter_residual(solution, l1, l2, l3, xmult_i, ceff_i)


def residual_vacuum_pumping_old(solution, **kwargs):
    """The winning species' duct conductance at the reported diameter equals the target.

    `l1`/`l2`/`l3` are recomputed from the same inputs the solver derives them from.
    """
    _pumpn, _nduct, _dlscalc, _mvdsh, dimax, imax, ceff_used = solution
    l1 = kwargs["dr_shld_outboard"] + kwargs["dr_tf_inboard"]
    l2 = kwargs["dr_shld_outboard"] + 4.0
    l3 = 2.0
    xmult_i = jnp.asarray(XMULT)[jnp.asarray(imax).astype(int)]
    return duct_diameter_residual(dimax, l1, l2, l3, xmult_i, ceff_used)


@eqx.filter_jit
def residual_intersect(solution, x1, y1, x2, y2, xin):
    """``intersect_residual``; ``xin`` is only a starting guess and is dropped."""
    del xin
    return intersect_residual(solution, x1, y1, x2, y2)


def solve_intersect(x1, y1, x2, y2, xin):
    """The crossing of two tabulated curves: `intersect_residual` answered by bisection over the curves' overlap from `xin`,
    then Newton. The model has the residual, not a solve of it; a contract checks the equation, not a driver."""
    xmin = jnp.maximum(jnp.min(x1), jnp.min(x2))
    xmax = jnp.minimum(jnp.max(x1), jnp.max(x2))
    bracketed = optx.root_find(
        lambda x, _: intersect_residual(x, x1, y1, x2, y2),
        optx.Bisection(rtol=0.0, atol=1e-10, flip="detect"),
        jnp.clip(xin, xmin, xmax),
        options={"lower": xmin, "upper": xmax},
        throw=False,
        max_steps=100,
    ).value
    return _newton(lambda x: intersect_residual(x, x1, y1, x2, y2), bracketed)


def _solved_winding_pack_intersect(intersect_inputs):
    """The winding-pack crossing for one material as a run has it: the material's intersect inputs (the node the machine
    picks), then `intersect_residual` solved from their guess. Called with the inputs' arguments."""

    @functools.wraps(intersect_inputs)
    def solved(*args, **kwargs):
        wp_width_r, lhs, rhs, wp_width_r_min_guess = intersect_inputs(*args, **kwargs)
        return solve_intersect(wp_width_r, lhs, wp_width_r, rhs, wp_width_r_min_guess)

    return solved


def _winding_pack_intersect_residual(intersect_inputs):
    """`intersect_residual` on the material's curves at a crossing."""

    def at_crossing(solution, **kwargs):
        wp_width_r, lhs, rhs, _guess = intersect_inputs(**kwargs)
        return intersect_residual(solution, wp_width_r, lhs, wp_width_r, rhs)

    return at_crossing


solved_winding_pack_intersect_iter_nb3sn    = _solved_winding_pack_intersect(calculate_iter_nb3sn_winding_pack_intersect_inputs)
solved_winding_pack_intersect_wst_nb3sn     = _solved_winding_pack_intersect(calculate_wst_nb3sn_winding_pack_intersect_inputs)
solved_winding_pack_intersect_durham_nbti   = _solved_winding_pack_intersect(calculate_durham_nbti_winding_pack_intersect_inputs)
residual_winding_pack_intersect_iter_nb3sn  = _winding_pack_intersect_residual(calculate_iter_nb3sn_winding_pack_intersect_inputs)
residual_winding_pack_intersect_wst_nb3sn   = _winding_pack_intersect_residual(calculate_wst_nb3sn_winding_pack_intersect_inputs)
residual_winding_pack_intersect_durham_nbti = _winding_pack_intersect_residual(calculate_durham_nbti_winding_pack_intersect_inputs)


def _solve_vacuum_pumping_old(
    p_fusion_total_mw,
    rmajor,
    rminor,
    dsol,
    a_plasma_surface,
    vol_plasma,
    dr_shld_outboard,
    dr_shld_inboard,
    dr_tf_inboard,
    ritf,
    n_tf_coils,
    t_plant_pulse_dwell,
    n_divertors,
    qtorus,
    gasld,
    i_vac_pump_dwell,
    i_vacuum_pump_type,
    pres_vv_chamber_base,
    pres_div_chamber_burn,
    outgrat_fw,
    t_plant_pulse_coil_precharge,
):
    """Upstream's `_solve_vacuum_pumping_old`: the switches pick the branches."""
    cond1 = jnp.logical_or(i_vac_pump_dwell == 1, t_plant_pulse_dwell == 0)
    cond2 = i_vac_pump_dwell == 2
    tpump = jnp.where(
        cond1,
        t_plant_pulse_coil_precharge,
        jnp.where(
            cond2,
            t_plant_pulse_dwell + t_plant_pulse_coil_precharge,
            t_plant_pulse_dwell,
        ),
    )
    l1, l2, l3 = calculate_duct_lengths(dr_shld_outboard, dr_tf_inboard)
    pumpn, nduct, imax, ceff_used = _duct_target_given(
        p_fusion_total_mw,
        rmajor,
        rminor,
        dsol,
        a_plasma_surface,
        vol_plasma,
        dr_shld_inboard,
        ritf,
        n_tf_coils,
        tpump,
        n_divertors,
        qtorus,
        gasld,
        jnp.where(i_vacuum_pump_type == 1, jnp.asarray(SP_COMPOUND_CRYOPUMP), jnp.asarray(SP_TURBOMOLECULAR)),
        jnp.where(i_vacuum_pump_type == 1, 2.0, 1.0),
        pres_vv_chamber_base,
        pres_div_chamber_burn,
        outgrat_fw,
        l1,
        l2,
        l3,
    )
    dimax = solve_duct_diameter(l1, l2, l3, jnp.asarray(XMULT)[imax], ceff_used)
    dlscalc, mvdsh = calculate_duct_shield(dimax, l1, l2, l3)
    return pumpn, nduct, dlscalc, mvdsh, dimax, imax, ceff_used


def _solve_vacuum_pumping_old_from_fields(
    p_fusion_total_mw,
    rmajor,
    rminor,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    a_plasma_surface,
    vol_plasma,
    dr_shld_outboard,
    dr_shld_inboard,
    dr_tf_inboard,
    r_shld_inboard_inner,
    dr_shld_vv_gap_inboard,
    dr_vv_inboard,
    n_tf_coils,
    t_plant_pulse_dwell,
    n_divertors,
    qtorus,
    molflow_plasma_fuelling_required,
    m_fuel_amu,
    i_vac_pump_dwell,
    i_vacuum_pump_type,
    pres_vv_chamber_base,
    pres_div_chamber_burn,
    outgrat_fw,
    t_plant_pulse_coil_precharge,
):
    """Upstream's `_solve_vacuum_pumping_old_from_fields`: the switches pick the branches."""
    dsol, ritf, gasld = _derive_vacuum_locals(
        dr_fw_plasma_gap_inboard,
        dr_fw_plasma_gap_outboard,
        r_shld_inboard_inner,
        dr_shld_vv_gap_inboard,
        dr_vv_inboard,
        molflow_plasma_fuelling_required,
        m_fuel_amu,
    )
    return _solve_vacuum_pumping_old(
        p_fusion_total_mw,
        rmajor,
        rminor,
        dsol,
        a_plasma_surface,
        vol_plasma,
        dr_shld_outboard,
        dr_shld_inboard,
        dr_tf_inboard,
        ritf,
        n_tf_coils,
        t_plant_pulse_dwell,
        n_divertors,
        qtorus,
        gasld,
        i_vac_pump_dwell,
        i_vacuum_pump_type,
        pres_vv_chamber_base,
        pres_div_chamber_burn,
        outgrat_fw,
        t_plant_pulse_coil_precharge,
    )


