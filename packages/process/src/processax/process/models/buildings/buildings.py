"""Pure functions for plant building sizes: the TF coil envelope and two building-size models.

The ITER_1992 model is `calculate_bldgs`; the CHAPMAN_2024 model is `calculate_bldgs_sizes`.
"""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow


def _safe_ratio(numerator, denominator):
    """`numerator / denominator`, with the denominator floored so that an unselected `jnp.where` branch
    has a finite gradient when `denominator == 0`.
    """
    safe_denominator = jnp.where(denominator != 0.0, denominator, 1.0)
    return numerator / safe_denominator


def calculate_tf_coil_envelope(
    r_tf_outboard_mid,
    dr_tf_outboard,
    r_tf_inboard_mid,
    dr_tf_inboard,
    z_tf_inside_half,
    m_tf_coils_total,
    n_tf_coils,
):
    """TF coil envelope geometry (m, tonne).

    Parameters
    ----------
    r_tf_outboard_mid, dr_tf_outboard :
        Outboard TF coil mid-leg radial position and half-thickness (m).
    r_tf_inboard_mid, dr_tf_inboard :
        Inboard TF coil mid-leg radial position and half-thickness (m).
    z_tf_inside_half :
        Half-height inside the TF coil (m).
    m_tf_coils_total, n_tf_coils :
        Total TF coil set mass (kg) and number of TF coils.

    Returns
    -------
    :
        (tfro, tfri, tf_radial_dim, tf_vertical_dim, tfmtn): outer and inner TF coil radius (m), TF coil
        radial width (m), full TF coil height (m), mass of one TF coil (tonne).
    """
    tfro = r_tf_outboard_mid + dr_tf_outboard * 0.5
    tfri = r_tf_inboard_mid - dr_tf_inboard * 0.5
    tf_radial_dim = tfro - tfri
    tf_vertical_dim = 2.0 * (z_tf_inside_half + dr_tf_outboard)
    tfmtn = 1.0e-3 * m_tf_coils_total / n_tf_coils
    return tfro, tfri, tf_radial_dim, tf_vertical_dim, tfmtn


def calculate_shield_height(z_tf_inside_half, dz_shld_vv_gap, dz_vv_upper, dz_vv_lower):
    """Attached shield height (m): 2 * (z_tf_inside_half - dz_shld_vv_gap) - dz_vv_upper - dz_vv_lower.

    Parameters
    ----------
    z_tf_inside_half :
        Half-height inside the TF coil (m).
    dz_shld_vv_gap :
        Shield-to-vacuum-vessel gap (m).
    dz_vv_upper, dz_vv_lower :
        Upper and lower vacuum vessel thicknesses (m).
    """
    return 2.0 * (z_tf_inside_half - dz_shld_vv_gap) - dz_vv_upper - dz_vv_lower


def calculate_bldgs(
    pfr,
    pfm,
    tfro,
    tfri,
    tfh,
    tfm,
    n_tf_coils,
    shro,
    shri,
    shh,
    shm,
    crr,
    helpow,
    rxcl,
    trcl,
    row,
    wgt,
    shmf,
    clh2,
    dz_tf_cryostat,
    stcl,
    rbvfac,
    rbwt,
    rbrt,
    fndt,
    hcwt,
    hccl,
    wgt2,
    mbvfac,
    wsvfac,
    tfcbv,
    pfbldgm3,
    esbldgm3,
    pibv,
    triv,
    conv,
    admv,
    shov,
):
    """Plant building sizes for the ITER_1992 model.

    Parameters are the PF coil, TF coil, shield, cryostat, clearance, building-volume and hot-cell inputs
    named as in PROCESS (m, kg, tonne, m^3, W).

    Returns
    -------
    :
        (cryv, vrci, rbv, rmbv, wsv, elev, wrbi, a_plant_floor_effective, admvol, shovol, convol, volnucb),
        with volumes in m^3.
    """
    bmr = jnp.maximum(jnp.maximum(crr, pfr), tfro)

    sectl = shro - shri
    coill = tfro - tfri
    sectl = jnp.maximum(coill, sectl)

    wrbi = bmr + rxcl + sectl + trcl + row

    layl = jnp.maximum(crr, pfr)
    hy = bmr + rxcl + sectl + trcl + layl
    ang = (wrbi - trcl - layl) / hy
    ang = jnp.clip(ang, -1.0, 1.0)

    drbi = trcl + layl + hy * jnp.sin(jnp.arccos(ang)) + wrbi

    wt_default = shmf * shm / n_tf_coils
    wt_default = jnp.maximum(wt_default, jnp.maximum(1.0e3 * pfm, 1.0e3 * tfm))
    wt = jnp.where(wgt > 1.0, wgt, wt_default)

    crcl = 9.41e-6 * wt + 5.1

    hrbi = clh2 + 2.0 * tfh + dz_tf_cryostat + trcl + crcl + stcl

    vrci = rbvfac * 2.0 * wrbi * drbi * hrbi
    vrci = jnp.where(jnp.isinf(vrci), 1.0e10, vrci)

    rbw = 2.0 * wrbi + 2.0 * rbwt
    rbl = drbi + 2.0 * rbwt
    rbh = hrbi + rbrt + fndt
    rbv = rbvfac * rbw * rbl * rbh

    tcw = shro - shri + 4.0 * trcl
    tcl = 5.0 * tcw + 2.0 * hcwt

    dcw = 2.0 * tcw + 1.0

    hcw = shro - shri + 3.0 * hccl + 2.0
    hcl = 3.0 * (shro - shri) + 4.0 * hccl + tcw

    rmbw = hcw + dcw + 3.0 * hcwt
    rmbl = hcl + 2.0 * hcwt

    wgts_default = shmf * shm / n_tf_coils
    wgts = jnp.where(wgt2 > 1.0, wgt2, wgts_default)

    cran = 9.41e-6 * wgts + 5.1
    rmbh = 10.0 + shh + trcl + cran + stcl + fndt
    tch = shh + stcl + fndt

    rmbv = mbvfac * rmbw * rmbl * rmbh + tcw * tcl * tch

    wsa = (rmbw + 7.0) * 20.0 + rmbl * 7.0
    wsv = wsvfac * wsa * rmbh

    cryv = 55.0 * safe_pow(helpow, 0.5)

    elev = tfcbv + pfbldgm3 + esbldgm3 + pibv

    a_plant_floor_effective = (
        rbv + rmbv + wsv + triv + elev + conv + cryv + admv + shov
    ) / 6.0

    admvol = admv
    shovol = shov
    convol = conv

    volnucb = vrci + rmbv + wsv + triv + cryv

    return (
        cryv,
        vrci,
        rbv,
        rmbv,
        wsv,
        elev,
        wrbi,
        a_plant_floor_effective,
        admvol,
        shovol,
        convol,
        volnucb,
    )


def calculate_bldgs_from_elements(
    r_pf_coil_outer_max,
    m_pf_coil_max,
    tfro,
    tfri,
    tf_vertical_dim,
    tfmtn,
    n_tf_coils,
    r_shld_outboard_outer,
    r_shld_inboard_inner,
    z_tf_inside_half,
    dz_shld_vv_gap,
    dz_vv_upper,
    dz_vv_lower,
    whtshld,
    r_cryostat_inboard,
    helpow,
    rxcl,
    trcl,
    row,
    wgt,
    shmf,
    clh2,
    dz_tf_cryostat,
    stcl,
    rbvfac,
    rbwt,
    rbrt,
    fndt,
    hcwt,
    hccl,
    wgt2,
    mbvfac,
    wsvfac,
    tfcbv,
    pfbldgm3,
    esbldgm3,
    pibv,
    triv,
    conv,
    admv,
    shov,
):
    """`calculate_bldgs` with the attached shield height computed from its inputs.

    Parameters are the inputs of `calculate_shield_height` and `calculate_bldgs`, as named there.

    Returns
    -------
    :
        (cryvol, volrci, rbvol, rmbvol, wsvol, elevol, wrbi, a_plant_floor_effective, admvol, shovol,
        convol, volnucb).
    """
    shh = calculate_shield_height(
        z_tf_inside_half, dz_shld_vv_gap, dz_vv_upper, dz_vv_lower
    )
    return calculate_bldgs(
        r_pf_coil_outer_max,
        m_pf_coil_max,
        tfro,
        tfri,
        tf_vertical_dim,
        tfmtn,
        n_tf_coils,
        r_shld_outboard_outer,
        r_shld_inboard_inner,
        shh,
        whtshld,
        r_cryostat_inboard,
        helpow,
        rxcl,
        trcl,
        row,
        wgt,
        shmf,
        clh2,
        dz_tf_cryostat,
        stcl,
        rbvfac,
        rbwt,
        rbrt,
        fndt,
        hcwt,
        hccl,
        wgt2,
        mbvfac,
        wsvfac,
        tfcbv,
        pfbldgm3,
        esbldgm3,
        pibv,
        triv,
        conv,
        admv,
        shov,
    )


def calculate_bldgs_sizes(
    r_pf_coil_outer_max,
    r_cryostat_inboard,
    tf_radial_dim,
    bioshld_thk,
    reactor_clrnc,
    transp_clrnc,
    crane_clrnc_h,
    cryostat_clrnc,
    ground_clrnc,
    crane_arm_h,
    tf_vertical_dim,
    dl_reactor_hall_hcd,
    dw_reactor_hall_hcd,
    hcd_building_vol,
    fc_building_l,
    fc_building_w,
    reactor_wall_thk,
    reactor_roof_thk,
    reactor_fndtn_thk,
    life_plant,
    z_tf_inside_half,
    dr_tf_inboard,
    dr_tf_shld_gap,
    dz_shld_thermal,
    dz_shld_vv_gap,
    dr_shld_inboard,
    dr_blkt_inboard,
    dr_fw_inboard,
    rmajor,
    rminor,
    dr_fw_plasma_gap_inboard,
    n_tf_coils,
    hot_sepdist,
    qnty_sfty_fac,
    dr_fw_outboard,
    dr_blkt_outboard,
    dr_shld_outboard,
    dr_fw_plasma_gap_outboard,
    life_div_fpy,
    dz_divertor,
    cplife,
    dr_tf_inboard_hotcell,
    hotcell_h,
    chemlab_l,
    chemlab_w,
    chemlab_h,
    heat_sink_l,
    heat_sink_w,
    heat_sink_h,
    aux_build_l,
    aux_build_w,
    aux_build_h,
    magnet_trains_l,
    magnet_trains_w,
    magnet_trains_h,
    magnet_pulse_l,
    magnet_pulse_w,
    magnet_pulse_h,
    control_buildings_l,
    control_buildings_w,
    control_buildings_h,
    warm_shop_l,
    warm_shop_w,
    warm_shop_h,
    workshop_l,
    workshop_w,
    workshop_h,
    robotics_l,
    robotics_w,
    robotics_h,
    maint_cont_l,
    maint_cont_w,
    maint_cont_h,
    cryomag_l,
    cryomag_w,
    cryomag_h,
    cryostore_l,
    cryostore_w,
    cryostore_h,
    auxcool_l,
    auxcool_w,
    auxcool_h,
    elecdist_l,
    elecdist_w,
    elecdist_h,
    elecload_l,
    elecload_w,
    elecload_h,
    elecstore_l,
    elecstore_w,
    elecstore_h,
    turbine_hall_l,
    turbine_hall_w,
    turbine_hall_h,
    ilw_smelter_l,
    ilw_smelter_w,
    ilw_smelter_h,
    ilw_storage_l,
    ilw_storage_w,
    ilw_storage_h,
    llw_storage_l,
    llw_storage_w,
    llw_storage_h,
    hw_storage_l,
    hw_storage_w,
    hw_storage_h,
    tw_storage_l,
    tw_storage_w,
    tw_storage_h,
    gas_buildings_l,
    gas_buildings_w,
    gas_buildings_h,
    water_buildings_l,
    water_buildings_w,
    water_buildings_h,
    sec_buildings_l,
    sec_buildings_w,
    sec_buildings_h,
    staff_buildings_area,
    staff_buildings_h,
):
    """Plant building sizes for the CHAPMAN_2024 model.

    Returns (reactor_hall_l, reactor_hall_w, reactor_hall_h, a_plant_floor_effective, volnucb), the only
    five building outputs (m, m, m, m^2, m^3).

    Parameters
    ----------
    dl_reactor_hall_hcd, dw_reactor_hall_hcd, hcd_building_vol :
        What the heating and current drive adds: the reactor hall's extra length and width (m) and the volume of a
        separate heating building (m^3). From the `hcd_hall` variant.
    dr_tf_inboard_hotcell :
        Radial thickness of the TF inboard part stored in the hot cell (m).
    life_plant, life_div_fpy, cplife :
        Plant, divertor and centre-post lifetimes (full-power years). A zero value disables the
        matching hot-cell storage term.
    """
    width_reactor_piece = (
        jnp.maximum(jnp.maximum(r_pf_coil_outer_max, r_cryostat_inboard), tf_radial_dim)
        + bioshld_thk
    )
    key_width = 2.0 * width_reactor_piece + reactor_clrnc + transp_clrnc + crane_clrnc_h
    reactor_hall_w = 3.0 * key_width
    reactor_hall_l = 3.0 * key_width

    height_clrnc = (
        reactor_clrnc
        + transp_clrnc
        + cryostat_clrnc
        + ground_clrnc
        + crane_clrnc_h
        + crane_arm_h
    )
    reactor_hall_h = 2.0 * tf_vertical_dim + height_clrnc

    reactor_hall_l = reactor_hall_l + dl_reactor_hall_hcd
    reactor_hall_w = reactor_hall_w + dw_reactor_hall_hcd

    reactor_hall_l = reactor_hall_l + fc_building_l
    reactor_hall_w = reactor_hall_w + fc_building_w

    reactor_hall_area = reactor_hall_l * reactor_hall_w
    reactor_hall_vol = reactor_hall_area * reactor_hall_h

    reactor_building_l = reactor_hall_l + 2.0 * reactor_wall_thk
    reactor_building_w = reactor_hall_w + 2.0 * reactor_wall_thk
    reactor_building_h = reactor_hall_h + reactor_roof_thk + reactor_fndtn_thk
    reactor_building_area = reactor_building_l * reactor_building_w
    reactor_building_vol = reactor_building_area * reactor_building_h

    reactor_basement_l = reactor_hall_w
    reactor_basement_w = reactor_hall_w
    reactor_basement_area = reactor_basement_l * reactor_basement_w
    reactor_basement_h = tf_vertical_dim + transp_clrnc + crane_clrnc_h + crane_arm_h
    reactor_basement_vol = reactor_basement_area * reactor_basement_h

    reactor_build_totvol = reactor_building_vol + reactor_basement_vol
    buildings_total_vol = reactor_hall_vol + reactor_basement_vol

    life_plant_nonzero = life_plant != 0.0

    hcomp_height_shield = 2.0 * (
        z_tf_inside_half
        - (dr_tf_inboard + dr_tf_shld_gap + dz_shld_thermal + dz_shld_vv_gap)
    )

    hcomp_rad_thk_ib = dr_shld_inboard + dr_blkt_inboard + dr_fw_inboard
    hcomp_tor_thk_ib = (
        2.0
        * jnp.pi
        * (
            rmajor
            - (
                rminor
                + dr_fw_plasma_gap_inboard
                + dr_fw_inboard
                + dr_blkt_inboard
                + dr_shld_inboard
            )
        )
    ) / n_tf_coils
    hcomp_footprint_ib = (hcomp_height_shield + hot_sepdist) * (
        jnp.maximum(hcomp_rad_thk_ib, hcomp_tor_thk_ib) + hot_sepdist
    )
    hcomp_vol_ib = hcomp_footprint_ib * (
        jnp.minimum(hcomp_rad_thk_ib, hcomp_tor_thk_ib) + hot_sepdist
    )
    # Known PROCESS bug kept: divides life_plant by itself, so this is always 1.0.
    hcomp_req_supply_ib = (
        n_tf_coils * _safe_ratio(life_plant, life_plant)
    ) * qnty_sfty_fac
    ib_hotcell_vol = jnp.where(
        life_plant_nonzero, hcomp_req_supply_ib * hcomp_vol_ib, 0.0
    )

    # Outboard first wall, blanket and shield: same height expression as the inboard.
    hcomp_rad_thk_ob = dr_fw_outboard + dr_blkt_outboard + dr_shld_outboard
    hcomp_tor_thk_ob = (
        2.0
        * jnp.pi
        * (
            rmajor
            + rminor
            + dr_fw_plasma_gap_outboard
            + dr_fw_outboard
            + dr_blkt_outboard
            + dr_shld_outboard
        )
    ) / n_tf_coils
    hcomp_footprint_ob = (hcomp_height_shield + hot_sepdist) * (
        jnp.maximum(hcomp_rad_thk_ob, hcomp_tor_thk_ob) + hot_sepdist
    )
    hcomp_vol_ob = hcomp_footprint_ob * (
        jnp.minimum(hcomp_rad_thk_ob, hcomp_tor_thk_ob) + hot_sepdist
    )
    hcomp_req_supply_ob = (
        n_tf_coils * _safe_ratio(life_plant, life_plant)
    ) * qnty_sfty_fac
    ob_hotcell_vol = jnp.where(
        life_plant_nonzero, hcomp_req_supply_ob * hcomp_vol_ob, 0.0
    )

    life_div_nonzero = life_div_fpy != 0.0
    hcomp_height_div = dz_divertor
    hcomp_rad_thk_div = 2.0 * rminor
    hcomp_tor_thk_div = rmajor + rminor
    hcomp_footprint_div = (hcomp_height_div + hot_sepdist) * (
        jnp.maximum(hcomp_rad_thk_div, hcomp_tor_thk_div) + hot_sepdist
    )
    hcomp_vol_div = hcomp_footprint_div * (
        jnp.minimum(hcomp_rad_thk_div, hcomp_tor_thk_div) + hot_sepdist
    )
    hcomp_req_supply_div = (
        n_tf_coils * _safe_ratio(life_plant, life_div_fpy)
    ) * qnty_sfty_fac
    div_hotcell_vol = jnp.where(
        life_div_nonzero, hcomp_req_supply_div * hcomp_vol_div, 0.0
    )

    cplife_nonzero = cplife != 0.0
    hcomp_height_cp = 2.0 * z_tf_inside_half
    hcomp_rad_thk_cp = dr_tf_inboard_hotcell
    hcomp_footprint_cp = (hcomp_height_cp + hot_sepdist) * (
        hcomp_rad_thk_cp + hot_sepdist
    )
    hcomp_vol_cp = hcomp_footprint_cp * (hcomp_rad_thk_cp + hot_sepdist)
    hcomp_req_supply_cp = _safe_ratio(life_plant, cplife) * qnty_sfty_fac
    cp_hotcell_vol = jnp.where(cplife_nonzero, hcomp_req_supply_cp * hcomp_vol_cp, 0.0)

    hotcell_vol = ib_hotcell_vol + ob_hotcell_vol + div_hotcell_vol + cp_hotcell_vol
    hotcell_area = hotcell_vol / hotcell_h
    hotcell_l = safe_pow(hotcell_area, 0.5)
    hotcell_w = hotcell_l
    hotcell_area_ext = (hotcell_l + 2.0 * reactor_wall_thk) * (
        hotcell_w + 2.0 * reactor_wall_thk
    )
    hotcell_vol_ext = hotcell_area_ext * (
        hotcell_h + reactor_roof_thk + reactor_fndtn_thk
    )

    buildings_total_vol = buildings_total_vol + hotcell_vol

    chemlab_area = chemlab_l * chemlab_w
    chemlab_vol = chemlab_area * chemlab_h
    heat_sink_area = heat_sink_l * heat_sink_w
    heat_sink_vol = heat_sink_area * heat_sink_h
    aux_build_area = aux_build_l * aux_build_w
    aux_build_vol = aux_build_area * aux_build_h
    reactor_aux_vol = chemlab_vol + heat_sink_vol + aux_build_vol
    buildings_total_vol = buildings_total_vol + reactor_aux_vol

    magnet_trains_area = magnet_trains_l * magnet_trains_w
    magnet_trains_vol = magnet_trains_area * magnet_trains_h
    magnet_pulse_area = magnet_pulse_l * magnet_pulse_w
    magnet_pulse_vol = magnet_pulse_area * magnet_pulse_h
    power_buildings_vol = hcd_building_vol + magnet_trains_vol + magnet_pulse_vol
    buildings_total_vol = buildings_total_vol + power_buildings_vol

    control_buildings_area = control_buildings_l * control_buildings_w
    control_buildings_vol = control_buildings_area * control_buildings_h
    buildings_total_vol = buildings_total_vol + control_buildings_vol

    warm_shop_area = warm_shop_l * warm_shop_w
    warm_shop_vol = warm_shop_area * warm_shop_h
    buildings_total_vol = buildings_total_vol + warm_shop_vol

    workshop_area = workshop_l * workshop_w
    workshop_vol = workshop_area * workshop_h
    robotics_area = robotics_l * robotics_w
    robotics_vol = robotics_area * robotics_h
    maint_cont_area = maint_cont_l * maint_cont_w
    maint_cont_vol = maint_cont_area * maint_cont_h
    maintenance_vol = workshop_vol + robotics_vol + maint_cont_vol
    buildings_total_vol = buildings_total_vol + maintenance_vol

    cryomag_area = cryomag_l * cryomag_w
    cryomag_vol = cryomag_area * cryomag_h
    cryostore_area = cryostore_l * cryostore_w
    cryostore_vol = cryostore_area * cryostore_h
    auxcool_area = auxcool_l * auxcool_w
    auxcool_vol = auxcool_area * auxcool_h
    cryocool_vol = cryomag_vol + cryostore_vol + auxcool_vol
    buildings_total_vol = buildings_total_vol + cryocool_vol

    elecdist_area = elecdist_l * elecdist_w
    elecdist_vol = elecdist_area * elecdist_h
    elecload_area = elecload_l * elecload_w
    elecload_vol = elecload_area * elecload_h
    elecstore_area = elecstore_l * elecstore_w
    elecstore_vol = elecstore_area * elecstore_h
    elec_buildings_vol = elecdist_vol + elecload_vol + elecstore_vol
    buildings_total_vol = buildings_total_vol + elec_buildings_vol

    turbine_hall_area = turbine_hall_l * turbine_hall_w
    turbine_hall_vol = turbine_hall_area * turbine_hall_h
    buildings_total_vol = buildings_total_vol + turbine_hall_vol

    ilw_smelter_area = ilw_smelter_l * ilw_smelter_w
    ilw_smelter_vol = ilw_smelter_area * ilw_smelter_h
    ilw_storage_area = ilw_storage_l * ilw_storage_w
    ilw_storage_vol = ilw_storage_area * ilw_storage_h
    llw_storage_area = llw_storage_l * llw_storage_w
    llw_storage_vol = llw_storage_area * llw_storage_h
    hw_storage_area = hw_storage_l * hw_storage_w
    hw_storage_vol = hw_storage_area * hw_storage_h
    tw_storage_area = tw_storage_l * tw_storage_w
    tw_storage_vol = tw_storage_area * tw_storage_h
    waste_buildings_vol = (
        ilw_smelter_vol
        + ilw_storage_vol
        + llw_storage_vol
        + hw_storage_vol
        + tw_storage_vol
    )
    buildings_total_vol = buildings_total_vol + waste_buildings_vol

    gas_buildings_area = gas_buildings_l * gas_buildings_w
    gas_buildings_vol = gas_buildings_area * gas_buildings_h
    water_buildings_area = water_buildings_l * water_buildings_w
    water_buildings_vol = water_buildings_area * water_buildings_h
    sec_buildings_area = sec_buildings_l * sec_buildings_w
    sec_buildings_vol = sec_buildings_area * sec_buildings_h
    buildings_total_vol = (
        buildings_total_vol + gas_buildings_vol + water_buildings_vol + sec_buildings_vol
    )

    staff_buildings_vol = staff_buildings_area * staff_buildings_h
    buildings_total_vol = buildings_total_vol + staff_buildings_vol

    a_plant_floor_effective = buildings_total_vol / 6.0
    volnucb = reactor_build_totvol + hotcell_vol_ext

    return (
        reactor_hall_l,
        reactor_hall_w,
        reactor_hall_h,
        a_plant_floor_effective,
        volnucb,
    )


def bldgs_sizes_hcd_hall_neutral_beam(nbi_sys_l, nbi_sys_w, reactor_clrnc, transp_clrnc):
    """The reactor hall grows by the beam lines and their clearances; there is no separate heating building.

    Returns (dl_reactor_hall_hcd, dw_reactor_hall_hcd, hcd_building_vol) (m, m, m^3).
    """
    return nbi_sys_l + reactor_clrnc + transp_clrnc, nbi_sys_w + reactor_clrnc + transp_clrnc, 0.0


def bldgs_sizes_hcd_hall_other(hcd_building_l, hcd_building_w, hcd_building_h):
    """Heating and current drive other than neutral beams has its own building; the reactor hall does not grow.

    Returns (dl_reactor_hall_hcd, dw_reactor_hall_hcd, hcd_building_vol) (m, m, m^3).
    """
    return 0.0, 0.0, hcd_building_l * hcd_building_w * hcd_building_h


def tf_inboard_hotcell_thickness(dr):
    """The radial thickness of the TF inboard part the hot cell handles: the centrepost top radius on a resistive TF,
    the inboard leg thickness on a superconducting one (the node reads which)."""
    return dr
