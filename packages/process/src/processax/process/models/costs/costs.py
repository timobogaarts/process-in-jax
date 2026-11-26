"""Cost accounts from costs.py: the self-contained accounts and the chain that feeds the cost of electricity."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow, safe_sqrt


STRUCTURES_SAFETY = (0.6800e0, 0.8400e0, 0.9200e0, 1.0000e0)
"""Account 21, structures and site facilities (`acc21`)."""

REACTOR_STRUCTURE_SAFETY = (0.6700e0, 0.8350e0, 0.9175e0, 1.0000e0)
"""Account 221.4, reactor structure (`acc2214`)."""

FIRST_WALL_BLANKET_SHIELD_SAFETY = (0.5000e0, 0.7500e0, 0.8750e0, 1.0000e0)
"""Accounts 221.1-221.3, first wall, blanket and shield."""

MAGNETS_SAFETY = (0.6900e0, 0.8450e0, 0.9225e0, 1.0000e0)
"""Account 222: TF and PF magnets and the vacuum vessel assembly."""

HEAT_TRANSPORT_SAFETY = (0.4000e0, 0.7000e0, 0.8500e0, 1.0000e0)
"""Account 226: reactor cooling, auxiliary cooling and cryogenics."""

ELECTRICAL_PLANT_SAFETY = (0.5700e0, 0.7850e0, 0.8925e0, 1.0000e0)
"""Account 24, electric plant equipment (`acc241`-`acc245`)."""

MISC_PLANT_SAFETY = (0.7700e0, 0.8850e0, 0.9425e0, 1.0000e0)
"""Account 25, miscellaneous plant equipment (`acc25`)."""

HEAT_REJECTION_SAFETY = (0.8000e0, 0.9000e0, 0.9500e0, 1.0000e0)
"""Account 26, heat rejection (`acc26`)."""


def _blanket_and_divertor_calendar_lives(
    life_blkt_fpy, life_plant, f_t_plant_available, life_div_fpy
):
    """(life_blkt, cdrlife_cal, life_div): blanket, current-drive and divertor calendar lives (years)."""
    blkt_is_fast = life_blkt_fpy < life_plant
    life_blkt = jnp.where(
        blkt_is_fast, life_blkt_fpy * f_t_plant_available, life_blkt_fpy
    )
    cdrlife_cal = jnp.where(blkt_is_fast, life_blkt, 0.0)

    div_is_fast = life_div_fpy < life_plant
    life_div = jnp.where(div_is_fast, life_div_fpy * f_t_plant_available, life_div_fpy)
    return life_blkt, cdrlife_cal, life_div


def convert_fpy_to_calendar_conventional_aspect_ratio(
    life_blkt_fpy, life_plant, f_t_plant_available, life_div_fpy
):
    """Calendar lives, conventional aspect ratio: no centrepost, so cplife_cal is 0.0."""
    life_blkt, cdrlife_cal, life_div = _blanket_and_divertor_calendar_lives(
        life_blkt_fpy, life_plant, f_t_plant_available, life_div_fpy
    )
    return life_blkt, cdrlife_cal, life_div, 0.0


def convert_fpy_to_calendar_spherical_tokamak(
    life_blkt_fpy, life_plant, f_t_plant_available, life_div_fpy, cplife
):
    """Calendar lives, spherical tokamak, including the centrepost."""
    life_blkt, cdrlife_cal, life_div = _blanket_and_divertor_calendar_lives(
        life_blkt_fpy, life_plant, f_t_plant_available, life_div_fpy
    )
    cp_is_fast = cplife < life_plant
    cplife_cal = jnp.where(cp_is_fast, cplife * f_t_plant_available, cplife)
    return life_blkt, cdrlife_cal, life_div, cplife_cal


def calculate_structures_cost_reactor(
    csi,
    cmlsa_structures,
    cland,
    ucrb,
    rbvol,
    UCMB,
    rmbvol,
    UCWS,
    wsvol,
    UCTR,
    triv,
    UCEL,
    elevol,
    UCAD,
    admvol,
    UCCO,
    convol,
    UCSH,
    shovol,
    UCCR,
    cryvol,
    cturbb,
):
    """Account 21 (M$), structures, for a reactor: includes the turbine building c213."""
    return _structures_cost(
        csi,
        cmlsa_structures,
        cland,
        ucrb,
        rbvol,
        UCMB,
        rmbvol,
        UCWS,
        wsvol,
        UCTR,
        triv,
        UCEL,
        elevol,
        UCAD,
        admvol,
        UCCO,
        convol,
        UCSH,
        shovol,
        UCCR,
        cryvol,
        cturbb * cmlsa_structures,
    )


def calculate_structures_cost_non_reactor(
    csi,
    cmlsa_structures,
    cland,
    ucrb,
    rbvol,
    UCMB,
    rmbvol,
    UCWS,
    wsvol,
    UCTR,
    triv,
    UCEL,
    elevol,
    UCAD,
    admvol,
    UCCO,
    convol,
    UCSH,
    shovol,
    UCCR,
    cryvol,
):
    """Account 21 (M$), structures, for a non-reactor: no turbine building, so c213 is 0.0."""
    return _structures_cost(
        csi,
        cmlsa_structures,
        cland,
        ucrb,
        rbvol,
        UCMB,
        rmbvol,
        UCWS,
        wsvol,
        UCTR,
        triv,
        UCEL,
        elevol,
        UCAD,
        admvol,
        UCCO,
        convol,
        UCSH,
        shovol,
        UCCR,
        cryvol,
        0.0,
    )


def _structures_cost(
    csi,
    cmlsa,
    cland,
    ucrb,
    rbvol,
    UCMB,
    rmbvol,
    UCWS,
    wsvol,
    UCTR,
    triv,
    UCEL,
    elevol,
    UCAD,
    admvol,
    UCCO,
    convol,
    UCSH,
    shovol,
    UCCR,
    cryvol,
    c213,
):
    """Account 21 (M$) body, given the turbine building cost c213."""
    exprb = 1.0e0

    c211 = csi * cmlsa + cland
    c212 = 1.0e-6 * ucrb * rbvol**exprb * cmlsa
    c2141 = 1.0e-6 * UCMB * rmbvol**exprb * cmlsa
    c2142 = 1.0e-6 * UCWS * wsvol**exprb * cmlsa
    c214 = c2141 + c2142
    c215 = 1.0e-6 * UCTR * triv**exprb * cmlsa
    c216 = 1.0e-6 * UCEL * elevol**exprb * cmlsa
    c2171 = 1.0e-6 * UCAD * admvol**exprb * cmlsa
    c2172 = 1.0e-6 * UCCO * convol**exprb * cmlsa
    c2173 = 1.0e-6 * UCSH * shovol**exprb * cmlsa
    c2174 = 1.0e-6 * UCCR * cryvol**exprb * cmlsa
    c217 = c2171 + c2172 + c2173 + c2174
    c21 = c211 + c212 + c213 + c214 + c215 + c216 + c217

    return (
        c211,
        c212,
        c213,
        c2141,
        c2142,
        c214,
        c215,
        c216,
        c2171,
        c2172,
        c2173,
        c2174,
        c217,
        c21,
    )


def calculate_indirect_costs_formula(cfind_lsa, cdirt, cowner, fcontng):
    """Account 9 (M$), indirect costs, given the indirect cost factor."""
    cindrt = cfind_lsa * cdirt * (1.0e0 + cowner)
    ccont = fcontng * (cdirt + cindrt)
    return cindrt, ccont


def calculate_reactor_structure_cost_formula(
    gsmass, UCGSS, cmlsa_reactor_structure, fkind
):
    """Account 221.4 (M$), reactor structure, given its cost multiplier."""
    return fkind * (1.0e-6 * gsmass * UCGSS * cmlsa_reactor_structure)


def calculate_vacuum_vessel_assembly_cost_formula(m_vv, uccryo, cmlsa_magnets, fkind):
    """Account 222.3 (M$), vacuum vessel assembly, given its cost multiplier."""
    return fkind * (1.0e-6 * m_vv * uccryo) * cmlsa_magnets


def _as_capital(raw):
    """The whole cost is capital."""
    return raw, 0.0


def _as_fuel(raw):
    """The whole cost is fuel."""
    return 0.0, raw


def _as_capital_then_fuel(raw):
    """The first is capital, the replacements are fuel."""
    return raw, raw


def _divertor_raw(a_div_surface_total, ucdiv, fkind):
    return fkind * (1.0e-6 * a_div_surface_total * ucdiv)


def calculate_divertor_cost_capital(a_div_surface_total, ucdiv, fkind):
    """Account 221.5 (M$), divertor, capital. Returns (c2215, divcst)."""
    return _as_capital(_divertor_raw(a_div_surface_total, ucdiv, fkind))


def calculate_divertor_cost_fuel(a_div_surface_total, ucdiv, fkind):
    """Account 221.5 (M$), divertor, fuel."""
    return _as_fuel(_divertor_raw(a_div_surface_total, ucdiv, fkind))


def calculate_divertor_cost_capital_then_fuel(a_div_surface_total, ucdiv, fkind):
    """Account 221.5 (M$), divertor, capital then fuel."""
    return _as_capital_then_fuel(_divertor_raw(a_div_surface_total, ucdiv, fkind))


def calculate_vacuum_system_cost_for_pump(
    n_vac_pumps_high,
    uc_vac_pump,
    n_vv_vacuum_ducts,
    UCBPMP,
    dlscal,
    UCDUCT,
    dia_vv_vacuum_ducts,
    UCVALV,
    m_vv_vacuum_duct_shield,
    UCVDSH,
    UCVIAC,
    fkind,
):
    """Account 224 (M$), vacuum system, given the high-vacuum pump unit cost: cryopump or turbomolecular."""
    c2241 = fkind * (1.0e-6 * n_vac_pumps_high * uc_vac_pump)
    c2242 = fkind * (1.0e-6 * n_vv_vacuum_ducts * UCBPMP)
    c2243 = fkind * (1.0e-6 * n_vv_vacuum_ducts * dlscal * UCDUCT)
    c2244 = fkind * (
        1.0e-6
        * 2.0e0
        * n_vv_vacuum_ducts
        * (dia_vv_vacuum_ducts * 1.2e0) ** 1.4e0
        * UCVALV
    )
    c2245 = fkind * (1.0e-6 * n_vv_vacuum_ducts * m_vv_vacuum_duct_shield * UCVDSH)
    c2246 = fkind * (1.0e-6 * UCVIAC)
    c224 = c2241 + c2242 + c2243 + c2244 + c2245 + c2246
    return c2241, c2242, c2243, c2244, c2245, c2246, c224


_TF_POWER_CONDITIONING_EXPONENT = 0.7e0


def _tf_coil_power_conditioning_cost(
    uctfps,
    tfckw,
    tfcmw,
    n_tf_coils,
    UCTFDR,
    e_tf_magnetic_stored_total_gj,
    UCTFGR,
    UCTFIC,
    fkind,
    c22512,
    c22515,
):
    """Account 225.1 (M$), TF power conditioning, given the breaker and bussing terms."""
    expel = _TF_POWER_CONDITIONING_EXPONENT
    c22511 = fkind * (1.0e-6 * uctfps * (tfckw * 1.0e3 + tfcmw * 1.0e6) ** expel)
    c22513 = fkind * (
        1.0e-6
        * (1.0e9 * UCTFDR * e_tf_magnetic_stored_total_gj + UCTFGR * 0.5e0 * n_tf_coils)
    )
    c22514 = fkind * (1.0e-6 * UCTFIC * (30.0e0 * n_tf_coils))
    c2251 = c22511 + c22512 + c22513 + c22514 + c22515
    return c22511, c22512, c22513, c22514, c22515, c2251


def calculate_tf_coil_power_conditioning_cost_superconducting(
    uctfps,
    tfckw,
    tfcmw,
    uctfbr,
    n_tf_coils,
    c_tf_turn,
    v_tf_coil_dump_quench_kv,
    uctfsw,
    UCTFDR,
    e_tf_magnetic_stored_total_gj,
    UCTFGR,
    UCTFIC,
    ucbus,
    len_tf_bus,
    fkind,
):
    """Account 225.1 (M$), superconducting TF coils: breakers and the superconducting bus."""
    expel = _TF_POWER_CONDITIONING_EXPONENT
    c22512 = fkind * (
        1.0e-6
        * (
            uctfbr * n_tf_coils * (c_tf_turn * v_tf_coil_dump_quench_kv * 1.0e3) ** expel
            + uctfsw * c_tf_turn
        )
    )
    c22515 = fkind * (1.0e-6 * ucbus * c_tf_turn * len_tf_bus)
    return _tf_coil_power_conditioning_cost(
        uctfps,
        tfckw,
        tfcmw,
        n_tf_coils,
        UCTFDR,
        e_tf_magnetic_stored_total_gj,
        UCTFGR,
        UCTFIC,
        fkind,
        c22512,
        c22515,
    )


def calculate_tf_coil_power_conditioning_cost_resistive(
    uctfps,
    tfckw,
    tfcmw,
    n_tf_coils,
    UCTFDR,
    e_tf_magnetic_stored_total_gj,
    UCTFGR,
    UCTFIC,
    uctfbus,
    m_tf_bus,
    fkind,
):
    """Account 225.1 (M$), resistive TF coils: no breakers, resistive bus by mass."""
    c22515 = fkind * (1.0e-6 * uctfbus * m_tf_bus)
    return _tf_coil_power_conditioning_cost(
        uctfps,
        tfckw,
        tfcmw,
        n_tf_coils,
        UCTFDR,
        e_tf_magnetic_stored_total_gj,
        UCTFGR,
        UCTFIC,
        fkind,
        fkind * 0.0,
        c22515,
    )


def calculate_pf_coil_power_conditioning_cost(
    ucpfps,
    peakmva,
    ucpfic,
    pfckts,
    ucpfb,
    spfbusl,
    acptmax,
    ucpfbs,
    srcktpm,
    ucpfbk,
    vpfskv,
    ucpfdr1,
    ensxpfm,
    ucpfcb,
    fkind,
):
    """Account 225.2 (M$): PF coil power conditioning.

    The denominator pfckts is guarded against division by zero in account 225.2.4; the PROCESS branch is kept as jnp.where.

    Parameters
    ----------
    ucpfps, ucpfic, ucpfb, ucpfbs, ucpfbk, ucpfdr1, ucpfcb :
        Unit costs ($) of the power supply, instrumentation (per 30 circuits), bussing, burn supply, breaker, dump resistor and AC breaker.
    peakmva :
        Peak MVA rating.
    pfckts :
        Number of PF coil circuits.
    spfbusl :
        PF coil bus length (m).
    acptmax :
        Maximum PF coil circuit current (A).
    srcktpm :
        PF coil circuit power (kVA).
    vpfskv :
        PF coil breaker voltage (kV).
    ensxpfm :
        Maximum PF coil stored energy (MJ).
    fkind :
        Nth-of-a-kind multiplier."""
    c22521 = fkind * (1.0e-6 * ucpfps * peakmva)
    c22522 = fkind * (1.0e-6 * ucpfic * pfckts * 30.0e0)
    c22523 = fkind * (1.0e-6 * ucpfb * spfbusl * acptmax)

    safe_pfckts = jnp.where(pfckts == 0.0, 1.0, pfckts)
    c22524 = fkind * jnp.where(
        pfckts != 0.0,
        1.0e-6 * ucpfbs * pfckts * safe_pow(srcktpm / safe_pfckts, 0.7e0),
        0.0,
    )

    c22525 = fkind * (1.0e-6 * ucpfbk * pfckts * safe_pow(acptmax * vpfskv, 0.7e0))
    c22526 = fkind * (1.0e-6 * ucpfdr1 * ensxpfm)
    c22527 = fkind * (1.0e-6 * ucpfcb * pfckts)
    c2252 = c22521 + c22522 + c22523 + c22524 + c22525 + c22526 + c22527
    return c22521, c22522, c22523, c22524, c22525, c22526, c22527, c2252


def calculate_reactor_cooling_system_cost_formula(
    uchts_blkt_coolant,
    p_fw_div_heat_deposited_mw,
    p_blkt_nuclear_heat_total_mw,
    p_shld_nuclear_heat_mw,
    cmlsa_heat_transport,
    fkind,
    UCPHX,
    n_primary_heat_exchangers,
    p_plant_primary_heat_mw,
):
    """Account 2261 (M$), reactor cooling, given the coolant unit cost and the cost multiplier."""
    cmlsa = cmlsa_heat_transport
    exphts = 0.7e0

    cpp = fkind * (
        1.0e-6
        * uchts_blkt_coolant
        * (
            safe_pow(1.0e6 * p_fw_div_heat_deposited_mw, exphts)
            + safe_pow(1.0e6 * p_blkt_nuclear_heat_total_mw, exphts)
            + safe_pow(1.0e6 * p_shld_nuclear_heat_mw, exphts)
        )
        * cmlsa
    )
    chx = fkind * (
        1.0e-6
        * UCPHX
        * n_primary_heat_exchangers
        * safe_pow(1.0e6 * p_plant_primary_heat_mw / n_primary_heat_exchangers, exphts)
        * cmlsa
    )
    c2261 = chx + cpp
    return cpp, chx, c2261


def calculate_fuelling_system_cost(ucf1, fkind):
    """Account 2271 (M$): fuelling system. Returns c2271."""
    return fkind * (1.0e-6 * ucf1)


def calculate_nuclear_building_ventilation_cost(UCNBV, volrci, wsvol, fkind):
    """Account 2274 (M$): nuclear building ventilation, from the reactor building and warm shop volumes (m^3)."""
    return fkind * (1.0e-6 * UCNBV * safe_pow(volrci + wsvol, 0.8e0))


def calculate_instrumentation_and_control_cost(uciac, fkind):
    """Account 228 (M$): instrumentation and control."""
    return fkind * (1.0e-6 * uciac)


def calculate_maintenance_equipment_cost(ucme, fkind):
    """Account 229 (M$): maintenance equipment."""
    return fkind * (1.0e-6 * ucme)


def calculate_turbine_plant_equipment_cost_reactor(
    ucturb_blkt_coolant, p_plant_electric_gross_mw
):
    """Account 23 (M$), turbine plant, for a reactor, given the turbine unit cost by coolant type."""
    exptpe = 0.83e0
    return (
        1.0e-6
        * ucturb_blkt_coolant
        * safe_pow(p_plant_electric_gross_mw / 1200.0e0, exptpe)
    )


def calculate_turbine_plant_equipment_cost_non_reactor():
    """Account 23 (M$), turbine plant, for a non-reactor: 0.0."""
    return 0.0


def calculate_switchyard_cost_formula(UCSWYD, cmlsa_electrical_plant):
    """Account 241 (M$), switchyard, given its cost multiplier."""
    return 1.0e-6 * UCSWYD * cmlsa_electrical_plant


def calculate_transformers_cost_formula(
    UCPP, pacpmw, UCAP, p_plant_electric_base_total_mw, cmlsa_electrical_plant
):
    """Account 242 (M$), transformers, given its cost multiplier."""
    cmlsa = cmlsa_electrical_plant
    expepe = 0.9e0
    c242 = 1.0e-6 * (
        UCPP * safe_pow(pacpmw * 1.0e3, expepe)
        + UCAP * (p_plant_electric_base_total_mw * 1.0e3)
    )
    return c242 * cmlsa


def calculate_low_voltage_cost_formula(UCLV, tlvpmw, cmlsa_electrical_plant):
    """Account 243 (M$), low voltage, given its cost multiplier."""
    return 1.0e-6 * UCLV * tlvpmw * 1.0e3 / 0.8e0 * cmlsa_electrical_plant


def calculate_diesel_generators_cost_formula(UCDGEN, cmlsa_electrical_plant):
    """Account 244 (M$), diesel generators, given its cost multiplier."""
    return 1.0e-6 * UCDGEN * 4.0e0 * cmlsa_electrical_plant


def calculate_auxiliary_facility_power_cost_formula(UCAF, cmlsa_electrical_plant):
    """Account 245 (M$), auxiliary facility power, given its cost multiplier."""
    return 1.0e-6 * UCAF * cmlsa_electrical_plant


def calculate_electric_plant_equipment_cost(c241, c242, c243, c244, c245):
    """Account 24 (M$): electric plant equipment, the sum of accounts 241 to 245."""
    return c241 + c242 + c243 + c244 + c245


def calculate_misc_plant_equipment_cost_formula(ucmisc, cmlsa_misc_plant):
    """Account 25 (M$), miscellaneous plant equipment, given its cost multiplier."""
    return 1.0e-6 * ucmisc * cmlsa_misc_plant


def _heat_rejection_cost(pwrrej, uchrs, cmlsa_heat_rejection):
    return 1.0e-6 * uchrs * pwrrej / 2300.0e0 * cmlsa_heat_rejection


def calculate_heat_rejection_cost_reactor(
    p_plant_primary_heat_mw, p_plant_electric_gross_mw, uchrs, cmlsa_heat_rejection
):
    """Account 26 (M$), heat rejection, for a reactor: the primary heat not turned into electricity."""
    return _heat_rejection_cost(
        p_plant_primary_heat_mw - p_plant_electric_gross_mw,
        uchrs,
        cmlsa_heat_rejection,
    )


def calculate_heat_rejection_cost_non_reactor(
    p_fusion_total_mw, p_hcd_electric_total_mw, tfcmw, uchrs, cmlsa_heat_rejection
):
    """Account 26 (M$), heat rejection, for a non-reactor: fusion, heating and TF power are all rejected."""
    return _heat_rejection_cost(
        p_fusion_total_mw + p_hcd_electric_total_mw + tfcmw, uchrs, cmlsa_heat_rejection
    )



_UMASS = 1.660538921e-27
"""kg. Atomic mass unit, inlined to avoid a `process.*` import at module scope."""

_DEN_COPPER = 8900.0
"""kg/m^3. Copper density."""

_N_DAY_YEAR = 365.2425
"""days. Days per year."""


def _first_wall_raw(
    cmlsa_first_wall_blanket_shield, UCFWA, UCFWS, a_fw_total, UCFWPS, fkind
):
    cmlsa = cmlsa_first_wall_blanket_shield
    return fkind * (1.0e-6 * cmlsa * ((UCFWA + UCFWS) * a_fw_total + UCFWPS))


def calculate_first_wall_cost_capital(
    cmlsa_first_wall_blanket_shield, UCFWA, UCFWS, a_fw_total, UCFWPS, fkind
):
    """Account 221.1 (M$), first wall, capital. Returns (c2211, fwallcst)."""
    return _as_capital(
        _first_wall_raw(
            cmlsa_first_wall_blanket_shield, UCFWA, UCFWS, a_fw_total, UCFWPS, fkind
        )
    )


def calculate_first_wall_cost_fuel(
    cmlsa_first_wall_blanket_shield, UCFWA, UCFWS, a_fw_total, UCFWPS, fkind
):
    """Account 221.1 (M$), first wall, fuel."""
    return _as_fuel(
        _first_wall_raw(
            cmlsa_first_wall_blanket_shield, UCFWA, UCFWS, a_fw_total, UCFWPS, fkind
        )
    )


def calculate_first_wall_cost_capital_then_fuel(
    cmlsa_first_wall_blanket_shield, UCFWA, UCFWS, a_fw_total, UCFWPS, fkind
):
    """Account 221.1 (M$), first wall, capital then fuel."""
    return _as_capital_then_fuel(
        _first_wall_raw(
            cmlsa_first_wall_blanket_shield, UCFWA, UCFWS, a_fw_total, UCFWPS, fkind
        )
    )


def _blanket_cost(
    split,
    cmlsa_first_wall_blanket_shield,
    m_blkt_beryllium,
    ucblbe,
    m_blkt_li2o,
    ucblli2o,
    m_blkt_steel_total,
    ucblss,
    m_blkt_vanadium,
    ucblvd,
    fkind,
):
    """Account 221.2 (M$) body. split selects which of _as_capital, _as_fuel or _as_capital_then_fuel applies."""
    scale = fkind * cmlsa_first_wall_blanket_shield

    c22121 = scale * (1.0e-6 * m_blkt_beryllium * ucblbe)
    c22122 = scale * (1.0e-6 * m_blkt_li2o * ucblli2o)
    c22123 = scale * (1.0e-6 * m_blkt_steel_total * ucblss)
    c22124 = scale * (1.0e-6 * m_blkt_vanadium * ucblvd)
    c22125 = scale * 0.0
    c22126 = scale * 0.0
    c22127 = scale * 0.0

    c2212_raw = c22121 + c22122 + c22123 + c22124 + c22125 + c22126 + c22127
    c2212, blkcst = split(c2212_raw)
    return c22121, c22122, c22123, c22124, c22125, c22126, c22127, c2212, blkcst


def calculate_blanket_cost_capital(
    cmlsa_first_wall_blanket_shield,
    m_blkt_beryllium,
    ucblbe,
    m_blkt_li2o,
    ucblli2o,
    m_blkt_steel_total,
    ucblss,
    m_blkt_vanadium,
    ucblvd,
    fkind,
):
    """Account 221.2 (M$), blanket, capital."""
    return _blanket_cost(
        _as_capital,
        cmlsa_first_wall_blanket_shield,
        m_blkt_beryllium,
        ucblbe,
        m_blkt_li2o,
        ucblli2o,
        m_blkt_steel_total,
        ucblss,
        m_blkt_vanadium,
        ucblvd,
        fkind,
    )


def calculate_blanket_cost_fuel(
    cmlsa_first_wall_blanket_shield,
    m_blkt_beryllium,
    ucblbe,
    m_blkt_li2o,
    ucblli2o,
    m_blkt_steel_total,
    ucblss,
    m_blkt_vanadium,
    ucblvd,
    fkind,
):
    """Account 221.2 (M$), blanket, fuel."""
    return _blanket_cost(
        _as_fuel,
        cmlsa_first_wall_blanket_shield,
        m_blkt_beryllium,
        ucblbe,
        m_blkt_li2o,
        ucblli2o,
        m_blkt_steel_total,
        ucblss,
        m_blkt_vanadium,
        ucblvd,
        fkind,
    )


def calculate_blanket_cost_capital_then_fuel(
    cmlsa_first_wall_blanket_shield,
    m_blkt_beryllium,
    ucblbe,
    m_blkt_li2o,
    ucblli2o,
    m_blkt_steel_total,
    ucblss,
    m_blkt_vanadium,
    ucblvd,
    fkind,
):
    """Account 221.2 (M$), blanket, capital then fuel."""
    return _blanket_cost(
        _as_capital_then_fuel,
        cmlsa_first_wall_blanket_shield,
        m_blkt_beryllium,
        ucblbe,
        m_blkt_li2o,
        ucblli2o,
        m_blkt_steel_total,
        ucblss,
        m_blkt_vanadium,
        ucblvd,
        fkind,
    )


def calculate_shield_cost_magnetic_confinement(
    cmlsa_first_wall_blanket_shield,
    whtshld,
    ucshld,
    wpenshld,
    ucpens,
    fkind,
):
    """Account 221.3 (M$), shield, magnetic confinement. There is no inertial-fusion variant."""
    cmlsa = cmlsa_first_wall_blanket_shield
    c22131 = fkind * (1.0e-6 * whtshld * ucshld * cmlsa)
    c22132 = fkind * (1.0e-6 * wpenshld * ucpens * cmlsa)
    return c22131, c22132, c22131 + c22132


def calculate_reactor_cost(c2211, c2212, c2213, c2214, c2215):
    """Account 221 (M$): reactor, the sum of accounts 221.1 to 221.5."""
    return c2211 + c2212 + c2213 + c2214 + c2215


def calculate_tf_magnet_cost_superconducting_per_kg(
    cmlsa_magnets,
    ucsc_tf,
    m_tf_coil_superconductor,
    len_tf_coil,
    n_tf_coil_turns,
    uccu,
    m_tf_coil_copper,
    cconshtf,
    cconfix,
    n_tf_coils,
    ucwindtf,
    m_tf_coil_case,
    uccase,
    aintmass,
    UCINT,
    clgsmass,
    UCGSS,
    fkind,
):
    """Account 222.1 (M$), TF magnets, superconducting arm with $/kg costing.

    The strand cost is the superconductor mass per coil times its unit cost per kg, over the winding length. The critical current fields are not read."""
    return _tf_magnet_cost_superconducting(
        ucsc_tf * m_tf_coil_superconductor / (len_tf_coil * n_tf_coil_turns),
        cmlsa_magnets,
        len_tf_coil,
        n_tf_coil_turns,
        uccu,
        m_tf_coil_copper,
        cconshtf,
        cconfix,
        n_tf_coils,
        ucwindtf,
        m_tf_coil_case,
        uccase,
        aintmass,
        UCINT,
        clgsmass,
        UCGSS,
        fkind,
    )


def calculate_tf_magnet_cost_superconducting_per_kam(
    cmlsa_magnets,
    sc_mat_cost_0_tf,
    j_crit_str_0_tf,
    j_crit_str_tf,
    len_tf_coil,
    n_tf_coil_turns,
    uccu,
    m_tf_coil_copper,
    cconshtf,
    cconfix,
    n_tf_coils,
    ucwindtf,
    m_tf_coil_case,
    uccase,
    aintmass,
    UCINT,
    clgsmass,
    UCGSS,
    fkind,
):
    """Account 222.1 (M$), TF magnets, superconducting arm with $/kAm costing: the strand cost is scaled by critical current density. The superconductor mass is not read."""
    return _tf_magnet_cost_superconducting(
        sc_mat_cost_0_tf * j_crit_str_0_tf / j_crit_str_tf,
        cmlsa_magnets,
        len_tf_coil,
        n_tf_coil_turns,
        uccu,
        m_tf_coil_copper,
        cconshtf,
        cconfix,
        n_tf_coils,
        ucwindtf,
        m_tf_coil_case,
        uccase,
        aintmass,
        UCINT,
        clgsmass,
        UCGSS,
        fkind,
    )


def _tf_magnet_cost_superconducting(
    costtfsc,
    cmlsa_magnets,
    len_tf_coil,
    n_tf_coil_turns,
    uccu,
    m_tf_coil_copper,
    cconshtf,
    cconfix,
    n_tf_coils,
    ucwindtf,
    m_tf_coil_case,
    uccase,
    aintmass,
    UCINT,
    clgsmass,
    UCGSS,
    fkind,
):
    """Account 222.1 (M$) body shared by the two superconducting costing arms, given the strand cost per metre costtfsc."""
    cmlsa = cmlsa_magnets

    costtfcu = uccu * m_tf_coil_copper / (len_tf_coil * n_tf_coil_turns)
    ctfconpm = costtfsc + costtfcu + cconshtf + cconfix

    winding_length = n_tf_coils * len_tf_coil * n_tf_coil_turns
    c22211 = fkind * (1.0e-6 * ctfconpm * winding_length) * cmlsa
    c22212 = fkind * (1.0e-6 * ucwindtf * winding_length) * cmlsa
    c22213 = fkind * (1.0e-6 * (m_tf_coil_case * uccase) * n_tf_coils) * cmlsa
    c22214 = fkind * (1.0e-6 * aintmass * UCINT) * cmlsa
    c22215 = fkind * (1.0e-6 * clgsmass * UCGSS) * cmlsa

    c2221 = c22211 + c22212 + c22213 + c22214 + c22215
    return c22211, c22212, c22213, c22214, c22215, c2221


def _tf_magnet_cost_resistive(cmlsa_magnets, whtcp, uccpcl1, whttflgs, uccpclb, fkind):
    c_centrepost = fkind * (1.0e-6 * whtcp * uccpcl1 * cmlsa_magnets)
    c22212       = fkind * (1.0e-6 * whttflgs * uccpclb * cmlsa_magnets)
    return c_centrepost, c22212


def calculate_tf_magnet_cost_resistive_capital(cmlsa_magnets, whtcp, uccpcl1, whttflgs, uccpclb, fkind):
    """Account 222.1 (M$), resistive TF magnets, the centrepost a capital cost.
    Returns `(c22211, c22212, c2221, cpstcst)`."""
    c22211, c22212 = _tf_magnet_cost_resistive(cmlsa_magnets, whtcp, uccpcl1, whttflgs, uccpclb, fkind)
    return c22211, c22212, c22211 + c22212, 0.0


def calculate_tf_magnet_cost_resistive_fuel(cmlsa_magnets, whtcp, uccpcl1, whttflgs, uccpclb, fkind):
    """Account 222.1 (M$), resistive TF magnets of a spherical tokamak, the centrepost a fuel cost."""
    cpstcst, c22212 = _tf_magnet_cost_resistive(cmlsa_magnets, whtcp, uccpcl1, whttflgs, uccpclb, fkind)
    return 0.0, c22212, c22212, cpstcst


def calculate_tf_magnet_cost_resistive_capital_then_fuel(cmlsa_magnets, whtcp, uccpcl1, whttflgs, uccpclb, fkind):
    """Account 222.1 (M$), resistive TF magnets of a spherical tokamak, the first centrepost capital and its
    replacements fuel: counted in both."""
    c22211, c22212 = _tf_magnet_cost_resistive(cmlsa_magnets, whtcp, uccpcl1, whttflgs, uccpclb, fkind)
    return c22211, c22212, c22211 + c22212, c22211


def _n_coils(c_pf_cs_coils_peak_ma):
    """The number of PF coils plus the central solenoid, if any: the length of a per-coil array (a shape, so static under jit)."""
    return int(jnp.shape(c_pf_cs_coils_peak_ma)[0])


def _pf_strand_costs_per_kg(
    n_pf_coils_costed,
    ucsc_pf,
    fcupfsu,
    f_a_pf_coil_void,
    c_pf_cs_coils_peak_ma,
    n_pf_coil_turns,
    j_pf_coil_wp_peak,
    den_pf_conductor,
):
    """Superconductor strand cost per metre for each costed PF coil, $/kg costing. The count n_pf_coils_costed excludes the central solenoid slot when there is one."""
    n_pf_coil_turns = jnp.asarray(n_pf_coil_turns)
    f_a_pf_coil_void = jnp.asarray(f_a_pf_coil_void)
    c_pf_cs_coils_peak_ma = jnp.asarray(c_pf_cs_coils_peak_ma)
    j_pf_coil_wp_peak = jnp.asarray(j_pf_coil_wp_peak)
    return [
        ucsc_pf
        * (1.0e0 - fcupfsu)
        * (1.0e0 - f_a_pf_coil_void[i])
        * abs(c_pf_cs_coils_peak_ma[i] / n_pf_coil_turns[i])
        * 1.0e6
        / j_pf_coil_wp_peak[i]
        * den_pf_conductor
        for i in range(n_pf_coils_costed)
    ]


def calculate_pf_magnet_cost_per_kg_superconducting(
    cmlsa_magnets,
    r_pf_coil_middle,
    n_pf_coil_turns,
    cconshpf,
    ucsc_pf,
    fcupfsu,
    f_a_pf_coil_void,
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    den_pf_conductor,
    den_cs_conductor,
    uccu,
    cconfix,
    ucsc_cs,
    a_cs_cable_space,
    f_a_cs_void,
    fcuohsu,
    ucwindpf,
    uccase,
    m_pf_coil_structure_total,
    ucfnc,
    fncmass,
    fkind,
):
    """Account 222.2 (M$), superconducting PF coils and central solenoid, $/kg superconductor costing.

    The strand cost is the non-copper, non-void conductor volume per turn times density times unit cost per kg. The unit costs and densities are passed in by the caller."""
    n_cs_pf_coils = _n_coils(c_pf_cs_coils_peak_ma)
    costpfsc = _pf_strand_costs_per_kg(
        n_cs_pf_coils - 1,
        ucsc_pf,
        fcupfsu,
        f_a_pf_coil_void,
        c_pf_cs_coils_peak_ma,
        n_pf_coil_turns,
        j_pf_coil_wp_peak,
        den_pf_conductor,
    )
    costpfsc_cs = (
        ucsc_cs
        * a_cs_cable_space
        * (1 - f_a_cs_void)
        * (1 - fcuohsu)
        / jnp.asarray(n_pf_coil_turns)[n_cs_pf_coils - 1]
        * den_cs_conductor
    )
    return _pf_magnet_cost(
        costpfsc,
        costpfsc_cs,
        cconshpf,
        fcupfsu,
        cmlsa_magnets,
        r_pf_coil_middle,
        n_pf_coil_turns,
        f_a_pf_coil_void,
        c_pf_cs_coils_peak_ma,
        j_pf_coil_wp_peak,
        uccu,
        cconfix,
        ucwindpf,
        uccase,
        m_pf_coil_structure_total,
        ucfnc,
        fncmass,
        fkind,
        a_cs_cable_space=a_cs_cable_space,
        f_a_cs_void=f_a_cs_void,
        fcuohsu=fcuohsu,
    )


def calculate_pf_magnet_cost_per_kg_no_central_solenoid_superconducting(
    cmlsa_magnets,
    r_pf_coil_middle,
    n_pf_coil_turns,
    cconshpf,
    ucsc_pf,
    fcupfsu,
    f_a_pf_coil_void,
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    den_pf_conductor,
    uccu,
    cconfix,
    ucwindpf,
    uccase,
    m_pf_coil_structure_total,
    ucfnc,
    fncmass,
    fkind,
):
    """Account 222.2 (M$), superconducting PF coils and no central solenoid, $/kg costing. All n_cs_pf_coils slots are costed."""
    costpfsc = _pf_strand_costs_per_kg(
        _n_coils(c_pf_cs_coils_peak_ma),
        ucsc_pf,
        fcupfsu,
        f_a_pf_coil_void,
        c_pf_cs_coils_peak_ma,
        n_pf_coil_turns,
        j_pf_coil_wp_peak,
        den_pf_conductor,
    )
    return _pf_magnet_cost(
        costpfsc,
        None,
        cconshpf,
        fcupfsu,
        cmlsa_magnets,
        r_pf_coil_middle,
        n_pf_coil_turns,
        f_a_pf_coil_void,
        c_pf_cs_coils_peak_ma,
        j_pf_coil_wp_peak,
        uccu,
        cconfix,
        ucwindpf,
        uccase,
        m_pf_coil_structure_total,
        ucfnc,
        fncmass,
        fkind,
    )


def calculate_pf_magnet_cost_per_kg_no_central_solenoid_resistive(
    cmlsa_magnets,
    r_pf_coil_middle,
    n_pf_coil_turns,
    cconshpf,
    ucsc_pf,
    fcupfsu,
    f_a_pf_coil_void,
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    den_pf_conductor,
    uccu,
    cconfix,
    ucwindpf,
    uccase,
    m_pf_coil_structure_total,
    ucfnc,
    fncmass,
    fkind,
):
    """Account 222.2 (M$), resistive PF coils and no central solenoid: all-copper conductor, with no superconductor strand and
    no steel sheath. No machine fills a slot with it; it is kept as the recorded resistive arm. cconshpf, ucsc_pf, fcupfsu and
    den_pf_conductor are not read."""
    del cconshpf, ucsc_pf, fcupfsu, den_pf_conductor
    return _pf_magnet_cost(
        [0.0] * _n_coils(c_pf_cs_coils_peak_ma),
        None,
        0.0,
        1.0,
        cmlsa_magnets,
        r_pf_coil_middle,
        n_pf_coil_turns,
        f_a_pf_coil_void,
        c_pf_cs_coils_peak_ma,
        j_pf_coil_wp_peak,
        uccu,
        cconfix,
        ucwindpf,
        uccase,
        m_pf_coil_structure_total,
        ucfnc,
        fncmass,
        fkind,
    )


def calculate_pf_magnet_cost_per_kam_superconducting(
    cmlsa_magnets,
    r_pf_coil_middle,
    n_pf_coil_turns,
    cconshpf,
    fcupfsu,
    f_a_pf_coil_void,
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    sc_mat_cost_0_pf,
    j_crit_str_0_pf,
    j_crit_str_pf,
    uccu,
    cconfix,
    sc_mat_cost_0_cs,
    j_crit_str_0_cs,
    a_cs_cable_space,
    f_a_cs_void,
    fcuohsu,
    j_crit_str_cs,
    ucwindpf,
    uccase,
    m_pf_coil_structure_total,
    ucfnc,
    fncmass,
    fkind,
):
    """Account 222.2 (M$), superconducting PF coils and central solenoid, $/kAm costing: strand cost scaled by critical current density. Both strand costs are constant over the loop."""
    costpfsc_pf = _pf_strand_cost_per_kam(sc_mat_cost_0_pf, j_crit_str_0_pf, j_crit_str_pf)
    costpfsc_cs = _pf_strand_cost_per_kam(sc_mat_cost_0_cs, j_crit_str_0_cs, j_crit_str_cs)
    return _pf_magnet_cost(
        [costpfsc_pf] * (_n_coils(c_pf_cs_coils_peak_ma) - 1),
        costpfsc_cs,
        cconshpf,
        fcupfsu,
        cmlsa_magnets,
        r_pf_coil_middle,
        n_pf_coil_turns,
        f_a_pf_coil_void,
        c_pf_cs_coils_peak_ma,
        j_pf_coil_wp_peak,
        uccu,
        cconfix,
        ucwindpf,
        uccase,
        m_pf_coil_structure_total,
        ucfnc,
        fncmass,
        fkind,
        a_cs_cable_space=a_cs_cable_space,
        f_a_cs_void=f_a_cs_void,
        fcuohsu=fcuohsu,
    )


def calculate_pf_magnet_cost_per_kam_no_central_solenoid_superconducting(
    cmlsa_magnets,
    r_pf_coil_middle,
    n_pf_coil_turns,
    cconshpf,
    fcupfsu,
    f_a_pf_coil_void,
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    sc_mat_cost_0_pf,
    j_crit_str_0_pf,
    j_crit_str_pf,
    uccu,
    cconfix,
    ucwindpf,
    uccase,
    m_pf_coil_structure_total,
    ucfnc,
    fncmass,
    fkind,
):
    """Account 222.2 (M$), superconducting PF coils and no central solenoid, $/kAm costing."""
    costpfsc_pf = _pf_strand_cost_per_kam(sc_mat_cost_0_pf, j_crit_str_0_pf, j_crit_str_pf)
    return _pf_magnet_cost(
        [costpfsc_pf] * _n_coils(c_pf_cs_coils_peak_ma),
        None,
        cconshpf,
        fcupfsu,
        cmlsa_magnets,
        r_pf_coil_middle,
        n_pf_coil_turns,
        f_a_pf_coil_void,
        c_pf_cs_coils_peak_ma,
        j_pf_coil_wp_peak,
        uccu,
        cconfix,
        ucwindpf,
        uccase,
        m_pf_coil_structure_total,
        ucfnc,
        fncmass,
        fkind,
    )


def _pf_strand_cost_per_kam(sc_mat_cost_0_at, j_crit_str_0_at, j_crit_str):
    """Superconductor strand cost per metre for one conductor family, $/kAm costing. Used for both the PF coils and the central solenoid."""
    return sc_mat_cost_0_at * j_crit_str_0_at / j_crit_str


def _pf_magnet_cost(
    costpfsc,
    costpfsc_cs,
    costpfsh,
    f_pf_copper,
    cmlsa_magnets,
    r_pf_coil_middle,
    n_pf_coil_turns,
    f_a_pf_coil_void,
    c_pf_cs_coils_peak_ma,
    j_pf_coil_wp_peak,
    uccu,
    cconfix,
    ucwindpf,
    uccase,
    m_pf_coil_structure_total,
    ucfnc,
    fncmass,
    fkind,
    *,
    a_cs_cable_space=None,
    f_a_cs_void=None,
    fcuohsu=None,
):
    """Account 222.2 (M$) body shared by the PF and central solenoid arms, given the strand cost per metre for each PF coil (costpfsc)
    and for the central solenoid (costpfsc_cs), the steel sheath cost per metre (costpfsh) and the copper fraction of the PF
    conductor (f_pf_copper): cconshpf and fcupfsu for a superconducting cable, 0.0 and 1.0 for an all-copper one.

    costpfsc_cs is None when there is no central solenoid. The central solenoid arguments are keyword-only with no default, so a machine without one cannot pass them."""
    scale = fkind * cmlsa_magnets

    r_pf_coil_middle = jnp.asarray(r_pf_coil_middle)
    n_pf_coil_turns = jnp.asarray(n_pf_coil_turns)
    f_a_pf_coil_void = jnp.asarray(f_a_pf_coil_void)
    c_pf_cs_coils_peak_ma = jnp.asarray(c_pf_cs_coils_peak_ma)
    j_pf_coil_wp_peak = jnp.asarray(j_pf_coil_wp_peak)
    n_cs_pf_coils = _n_coils(c_pf_cs_coils_peak_ma)

    pfwndl = 0.0
    for i in range(n_cs_pf_coils):
        pfwndl += 2.0 * jnp.pi * r_pf_coil_middle[i] * n_pf_coil_turns[i]

    c22221 = 0.0
    for i in range(len(costpfsc)):
        costpfcu = (
            uccu
            * f_pf_copper
            * (1.0e0 - f_a_pf_coil_void[i])
            * abs(c_pf_cs_coils_peak_ma[i] / n_pf_coil_turns[i])
            * 1.0e6
            / j_pf_coil_wp_peak[i]
            * _DEN_COPPER
        )

        cpfconpm = costpfsc[i] + costpfcu + costpfsh + cconfix
        c22221 += (
            1.0e-6 * 2.0 * jnp.pi * r_pf_coil_middle[i] * n_pf_coil_turns[i] * cpfconpm
        )

    if costpfsc_cs is not None:
        cs = n_cs_pf_coils - 1
        costpfcu = (
            uccu
            * a_cs_cable_space
            * (1 - f_a_cs_void)
            * fcuohsu
            / n_pf_coil_turns[cs]
            * _DEN_COPPER
        )

        cpfconpm = costpfsc_cs + costpfcu + costpfsh + cconfix
        c22221 += (
            1.0e-6 * 2.0 * jnp.pi * r_pf_coil_middle[cs] * n_pf_coil_turns[cs] * cpfconpm
        )

    c22221 = scale * c22221
    c22222 = scale * (1.0e-6 * ucwindpf * pfwndl)
    c22223 = scale * (1.0e-6 * uccase * m_pf_coil_structure_total)
    c22224 = scale * (1.0e-6 * ucfnc * fncmass)

    c2222 = c22221 + c22222 + c22223 + c22224
    return c22221, c22222, c22223, c22224, c2222


def calculate_magnets_cost_magnetic_confinement(c2221, c2222, c2223):
    """Account 222 (M$), magnetic confinement: the sum of accounts 2221 to 2223."""
    return c2221 + c2222 + c2223


_POWER_INJECTION_EXPONENT = 1.0e0


def _power_injection_raw(
    ucech, p_hcd_ecrh_injected_total_mw, uc_lower_hybrid, p_hcd_lowhyb_injected_total_mw
):
    exprf = _POWER_INJECTION_EXPONENT
    c2231_raw = 1.0e-6 * ucech * (1.0e6 * p_hcd_ecrh_injected_total_mw) ** exprf
    c2232_raw = (
        1.0e-6 * uc_lower_hybrid * (1.0e6 * p_hcd_lowhyb_injected_total_mw) ** exprf
    )
    return c2231_raw, c2232_raw


def calculate_power_injection_cost_capital(
    ucech, p_hcd_ecrh_injected_total_mw, uc_lower_hybrid, p_hcd_lowhyb_injected_total_mw
):
    """Account 223 (M$), power injection, capital. The neutral-beam term c2233 is 0.0, as upstream."""
    c2231, c2232 = _power_injection_raw(
        ucech,
        p_hcd_ecrh_injected_total_mw,
        uc_lower_hybrid,
        p_hcd_lowhyb_injected_total_mw,
    )
    c2233 = 0.0
    c2234 = 0.0
    c223 = c2231 + c2232 + c2233 + c2234
    return c2231, c2232, c2233, c223, c223


def calculate_power_injection_cost_fuel(
    ucech,
    p_hcd_ecrh_injected_total_mw,
    uc_lower_hybrid,
    p_hcd_lowhyb_injected_total_mw,
    ucnbi,
    p_beam_injected_mw,
    fcdfuel,
    fkind,
):
    """Account 223 (M$), power injection, fuel: the fraction fcdfuel is fuel."""
    exprf = _POWER_INJECTION_EXPONENT
    fuel_scale = fkind * (1.0e0 - fcdfuel)
    c2231_raw, c2232_raw = _power_injection_raw(
        ucech,
        p_hcd_ecrh_injected_total_mw,
        uc_lower_hybrid,
        p_hcd_lowhyb_injected_total_mw,
    )
    c2231 = fuel_scale * c2231_raw
    c2232 = fuel_scale * c2232_raw
    c2233 = fuel_scale * (1.0e-6 * ucnbi * (1.0e6 * p_beam_injected_mw) ** exprf)
    c2234 = 0.0
    c223 = c2231 + c2232 + c2233 + c2234
    return c2231, c2232, c2233, c223, c223


def calculate_energy_storage_cost_electrowatt_option_1(p_plant_electric_net_mw, fkind):
    """Account 225.3 (M$), energy storage, ELECTROWATT option 1: an itemised sum in 1992 pounds, scaled by _energy_storage_cost_scaled."""
    return _energy_storage_cost_scaled(
        0.1e0 + 0.8e0 + 4.0e0 + 0.5e0 + 2.8e0 + 29.0e0,
        p_plant_electric_net_mw,
        fkind,
    )


def calculate_energy_storage_cost_electrowatt_option_2(p_plant_electric_net_mw, fkind):
    """Account 225.3 (M$), energy storage, ELECTROWATT option 2: an itemised sum in 1992 pounds, scaled by _energy_storage_cost_scaled."""
    return _energy_storage_cost_scaled(
        0.1e0 + 0.8e0 + 2.8e0 + 4.0e0 + 330.0e0 + 1.0e0 + 2.0e0 + 18.0e0,
        p_plant_electric_net_mw,
        fkind,
    )


def _energy_storage_cost_scaled(c2253_1992_pounds, p_plant_electric_net_mw, fkind):
    """Scales an ELECTROWATT sum with net electric power, converting 1992 pounds to 1990 dollars (5 percent a year inflation, 1.5 dollars per pound)."""
    return fkind * (c2253_1992_pounds * p_plant_electric_net_mw / 1200.0e0 * 1.36e0)


def calculate_power_conditioning_cost_magnetic_confinement(c2251, c2252, c2253):
    """Account 225 (M$), magnetic confinement: the sum of accounts 2251 to 2253."""
    return c2251 + c2252 + c2253


def calculate_auxiliary_component_cooling_cost_magnetic_confinement(
    cmlsa_heat_transport,
    UCAHTS,
    p_hcd_electric_loss_mw,
    p_cryo_plant_electric_mw,
    vachtmw,
    p_tritium_plant_electric_mw,
    fachtmw,
    fkind,
):
    """Account 2262 (M$), auxiliary component cooling, magnetic confinement. There is no inertial-fusion variant."""
    cmlsa = cmlsa_heat_transport
    exphts = 0.7e0

    cppa = (
        1.0e-6
        * UCAHTS
        * (
            safe_pow(1.0e6 * p_hcd_electric_loss_mw, exphts)
            + safe_pow(1.0e6 * p_cryo_plant_electric_mw, exphts)
            + safe_pow(1.0e6 * vachtmw, exphts)
            + safe_pow(1.0e6 * p_tritium_plant_electric_mw, exphts)
            + safe_pow(1.0e6 * fachtmw, exphts)
        )
    )
    cppa = fkind * cppa * cmlsa
    return cppa, cppa


def calculate_cryogenic_system_cost_formula(
    cmlsa_heat_transport, uccry, temp_tf_cryo, helpow, fkind
):
    """Account 2263 (M$), cryogenic system, given its cost multiplier."""
    cmlsa = cmlsa_heat_transport
    expcry = 0.67e0
    c2263 = 1.0e-6 * uccry * 4.5e0 / temp_tf_cryo * safe_pow(helpow, expcry)
    return fkind * c2263 * cmlsa


def calculate_heat_transport_system_cost(c2261, c2262, c2263):
    """Account 226 (M$): heat transport system, the sum of accounts 2261 to 2263."""
    return c2261 + c2262 + c2263


def calculate_fuel_processing_cost_magnetic_confinement(
    rndfuel,
    m_fuel_amu,
    UCFPR,
    fkind,
):
    """Account 2272 (M$), fuel processing, magnetic confinement. There is no inertial-fusion variant."""
    wtgpd = 2.0e0 * rndfuel * m_fuel_amu * _UMASS * 1000.0e0 * 86400.0e0

    c2272 = 1.0e-6 * UCFPR * (0.5e0 + 0.5e0 * safe_pow(wtgpd / 60.0e0, 0.67e0))
    return wtgpd, fkind * c2272


def calculate_atmospheric_recovery_cost(
    f_plasma_fuel_tritium, UCDTC, volrci, wsvol, fkind
):
    """Account 2273 (M$): atmospheric recovery.

    Detritiation applies only when the tritium fraction is above 1e-3; a pure D-He3 reaction needs none.

    Parameters
    ----------
    UCDTC :
        Detritiation unit cost ($/(10 m^3/min))."""
    cfrht = 1.0e5
    c2273 = jnp.where(
        f_plasma_fuel_tritium > 1.0e-3,
        1.0e-6 * UCDTC * (safe_pow(cfrht / 1.0e4, 0.6e0) * (volrci + wsvol)),
        0.0,
    )
    return fkind * c2273


def calculate_fuel_handling_cost(c2271, c2272, c2273, c2274):
    """Account 227 (M$): fuel handling, the sum of accounts 2271 to 2274."""
    return c2271 + c2272 + c2273 + c2274


def calculate_fusion_power_island_cost(
    c221, c222, c223, c224, c225, c226, c227, c228, c229
):
    """Account 22 (M$): fusion power island, the sum of accounts 221 to 229. Returns (crctcore, c22)."""
    crctcore = c221 + c222 + c223
    c22 = c221 + c222 + c223 + c224 + c225 + c226 + c227 + c228 + c229
    return crctcore, c22


def calculate_total_plant_direct_cost(c21, c22, c23, c24, c25, c26):
    """Total plant direct cost (M$): the sum of accounts 21 to 26."""
    return c21 + c22 + c23 + c24 + c25 + c26


def calculate_constructed_cost(cdirt, cindrt, ccont):
    """Constructed cost (M$): direct, indirect and contingency costs summed."""
    return cdirt + cindrt + ccont


def calculate_cost_of_electricity_conventional_aspect_ratio_capital(
    p_plant_electric_net_mw,
    f_t_plant_available,
    t_plant_pulse_burn,
    t_plant_pulse_total,
    concost,
    fcap0,
    fcr0,
    discount_rate,
    life_blkt,
    fwallcst,
    blkcst,
    cfind_lsa,
    fcap0cp,
    life_plant,
    life_div,
    divcst,
    ucoam_lsa,
    ucfuel,
    f_plasma_fuel_helium3,
    wtgpd,
    uche3,
    ucwst_lsa,
    decomf,
    dintrt,
    dtlife,
):
    """Cost of electricity, conventional aspect ratio, capital: every replacement is capital, nothing prorated."""
    return _cost_of_electricity(
        p_plant_electric_net_mw,
        f_t_plant_available,
        t_plant_pulse_burn,
        t_plant_pulse_total,
        concost,
        fcap0,
        fcr0,
        discount_rate,
        life_blkt,
        fwallcst,
        blkcst,
        cfind_lsa,
        fcap0cp,
        life_plant,
        life_div,
        divcst,
        ucoam_lsa,
        ucfuel,
        f_plasma_fuel_helium3,
        wtgpd,
        uche3,
        ucwst_lsa,
        decomf,
        dintrt,
        dtlife,
        centrepost=None,
        prorate=None,
        current_drive=None,
    )


def calculate_cost_of_electricity_conventional_aspect_ratio_fuel(
    p_plant_electric_net_mw,
    f_t_plant_available,
    t_plant_pulse_burn,
    t_plant_pulse_total,
    concost,
    fcap0,
    fcr0,
    discount_rate,
    life_blkt,
    fwallcst,
    blkcst,
    cfind_lsa,
    fcap0cp,
    life_plant,
    life_div,
    divcst,
    cdrlife_cal,
    cdcost,
    fcdfuel,
    ucoam_lsa,
    ucfuel,
    f_plasma_fuel_helium3,
    wtgpd,
    uche3,
    ucwst_lsa,
    decomf,
    dintrt,
    dtlife,
):
    """Cost of electricity, conventional aspect ratio, fuel: the fraction fcdfuel of the current drive is renewed as fuel, nothing prorated."""
    return _cost_of_electricity(
        p_plant_electric_net_mw,
        f_t_plant_available,
        t_plant_pulse_burn,
        t_plant_pulse_total,
        concost,
        fcap0,
        fcr0,
        discount_rate,
        life_blkt,
        fwallcst,
        blkcst,
        cfind_lsa,
        fcap0cp,
        life_plant,
        life_div,
        divcst,
        ucoam_lsa,
        ucfuel,
        f_plasma_fuel_helium3,
        wtgpd,
        uche3,
        ucwst_lsa,
        decomf,
        dintrt,
        dtlife,
        centrepost=None,
        prorate=None,
        current_drive=(cdrlife_cal, cdcost, fcdfuel),
    )


def calculate_cost_of_electricity_conventional_aspect_ratio_capital_then_fuel(
    p_plant_electric_net_mw,
    f_t_plant_available,
    t_plant_pulse_burn,
    t_plant_pulse_total,
    concost,
    fcap0,
    fcr0,
    discount_rate,
    life_blkt,
    fwallcst,
    blkcst,
    cfind_lsa,
    fcap0cp,
    life_blkt_fpy,
    life_plant,
    life_div,
    divcst,
    life_div_fpy,
    cdrlife_cal,
    cdcost,
    fcdfuel,
    ucoam_lsa,
    ucfuel,
    f_plasma_fuel_helium3,
    wtgpd,
    uche3,
    ucwst_lsa,
    decomf,
    dintrt,
    dtlife,
):
    """Cost of electricity, conventional aspect ratio, capital then fuel: the current drive is renewed as fuel, and each replacement is prorated over the plant life."""
    return _cost_of_electricity(
        p_plant_electric_net_mw,
        f_t_plant_available,
        t_plant_pulse_burn,
        t_plant_pulse_total,
        concost,
        fcap0,
        fcr0,
        discount_rate,
        life_blkt,
        fwallcst,
        blkcst,
        cfind_lsa,
        fcap0cp,
        life_plant,
        life_div,
        divcst,
        ucoam_lsa,
        ucfuel,
        f_plasma_fuel_helium3,
        wtgpd,
        uche3,
        ucwst_lsa,
        decomf,
        dintrt,
        dtlife,
        centrepost=None,
        prorate=(life_blkt_fpy, life_div_fpy, None),
        current_drive=(cdrlife_cal, cdcost, fcdfuel),
    )


def calculate_cost_of_electricity_spherical_tokamak_capital(
    p_plant_electric_net_mw,
    f_t_plant_available,
    t_plant_pulse_burn,
    t_plant_pulse_total,
    concost,
    fcap0,
    fcr0,
    discount_rate,
    life_blkt,
    fwallcst,
    blkcst,
    cfind_lsa,
    fcap0cp,
    life_plant,
    life_div,
    divcst,
    cplife_cal,
    cpstcst,
    ucoam_lsa,
    ucfuel,
    f_plasma_fuel_helium3,
    wtgpd,
    uche3,
    ucwst_lsa,
    decomf,
    dintrt,
    dtlife,
):
    """Cost of electricity, spherical tokamak, capital: every replacement is capital, nothing prorated."""
    return _cost_of_electricity(
        p_plant_electric_net_mw,
        f_t_plant_available,
        t_plant_pulse_burn,
        t_plant_pulse_total,
        concost,
        fcap0,
        fcr0,
        discount_rate,
        life_blkt,
        fwallcst,
        blkcst,
        cfind_lsa,
        fcap0cp,
        life_plant,
        life_div,
        divcst,
        ucoam_lsa,
        ucfuel,
        f_plasma_fuel_helium3,
        wtgpd,
        uche3,
        ucwst_lsa,
        decomf,
        dintrt,
        dtlife,
        centrepost=(cplife_cal, cpstcst),
        prorate=None,
        current_drive=None,
    )


def calculate_cost_of_electricity_spherical_tokamak_fuel(
    p_plant_electric_net_mw,
    f_t_plant_available,
    t_plant_pulse_burn,
    t_plant_pulse_total,
    concost,
    fcap0,
    fcr0,
    discount_rate,
    life_blkt,
    fwallcst,
    blkcst,
    cfind_lsa,
    fcap0cp,
    life_plant,
    life_div,
    divcst,
    cplife_cal,
    cpstcst,
    cdrlife_cal,
    cdcost,
    fcdfuel,
    ucoam_lsa,
    ucfuel,
    f_plasma_fuel_helium3,
    wtgpd,
    uche3,
    ucwst_lsa,
    decomf,
    dintrt,
    dtlife,
):
    """Cost of electricity, spherical tokamak, fuel: the fraction fcdfuel of the current drive is renewed as fuel, nothing prorated."""
    return _cost_of_electricity(
        p_plant_electric_net_mw,
        f_t_plant_available,
        t_plant_pulse_burn,
        t_plant_pulse_total,
        concost,
        fcap0,
        fcr0,
        discount_rate,
        life_blkt,
        fwallcst,
        blkcst,
        cfind_lsa,
        fcap0cp,
        life_plant,
        life_div,
        divcst,
        ucoam_lsa,
        ucfuel,
        f_plasma_fuel_helium3,
        wtgpd,
        uche3,
        ucwst_lsa,
        decomf,
        dintrt,
        dtlife,
        centrepost=(cplife_cal, cpstcst),
        prorate=None,
        current_drive=(cdrlife_cal, cdcost, fcdfuel),
    )


def calculate_cost_of_electricity_spherical_tokamak_capital_then_fuel(
    p_plant_electric_net_mw,
    f_t_plant_available,
    t_plant_pulse_burn,
    t_plant_pulse_total,
    concost,
    fcap0,
    fcr0,
    discount_rate,
    life_blkt,
    fwallcst,
    blkcst,
    cfind_lsa,
    fcap0cp,
    life_blkt_fpy,
    life_plant,
    life_div,
    divcst,
    life_div_fpy,
    cplife_cal,
    cpstcst,
    cplife,
    cdrlife_cal,
    cdcost,
    fcdfuel,
    ucoam_lsa,
    ucfuel,
    f_plasma_fuel_helium3,
    wtgpd,
    uche3,
    ucwst_lsa,
    decomf,
    dintrt,
    dtlife,
):
    """Cost of electricity, spherical tokamak, capital then fuel: the current drive is renewed as fuel, and each replacement is prorated over the plant life."""
    return _cost_of_electricity(
        p_plant_electric_net_mw,
        f_t_plant_available,
        t_plant_pulse_burn,
        t_plant_pulse_total,
        concost,
        fcap0,
        fcr0,
        discount_rate,
        life_blkt,
        fwallcst,
        blkcst,
        cfind_lsa,
        fcap0cp,
        life_plant,
        life_div,
        divcst,
        ucoam_lsa,
        ucfuel,
        f_plasma_fuel_helium3,
        wtgpd,
        uche3,
        ucwst_lsa,
        decomf,
        dintrt,
        dtlife,
        centrepost=(cplife_cal, cpstcst),
        prorate=(life_blkt_fpy, life_div_fpy, cplife),
        current_drive=(cdrlife_cal, cdcost, fcdfuel),
    )


def _cost_of_electricity(
    p_plant_electric_net_mw,
    f_t_plant_available,
    t_plant_pulse_burn,
    t_plant_pulse_total,
    concost,
    fcap0,
    fcr0,
    discount_rate,
    life_blkt,
    fwallcst,
    blkcst,
    cfind_lsa,
    fcap0cp,
    life_plant,
    life_div,
    divcst,
    ucoam_lsa,
    ucfuel,
    f_plasma_fuel_helium3,
    wtgpd,
    uche3,
    ucwst_lsa,
    decomf,
    dintrt,
    dtlife,
    *,
    centrepost,
    prorate,
    current_drive,
):
    """Cost of electricity body shared by the conventional and spherical-tokamak variants. The centrepost term is included only when centrepost is given.

    centrepost is None on the conventional arm and (cplife_cal, cpstcst) on the spherical arm. prorate is None unless capital then fuel, and current_drive is None for capital."""
    kwhpy = (
        1.0e3
        * p_plant_electric_net_mw
        * (24.0e0 * _N_DAY_YEAR)
        * f_t_plant_available
        * t_plant_pulse_burn
        / t_plant_pulse_total
    )

    moneyint = concost * (fcap0 - 1.0e0)
    capcost = concost + moneyint
    anncap = capcost * fcr0

    kwhpy = jnp.maximum(kwhpy, 1.0e-10)
    coecap = 1.0e9 * anncap / kwhpy

    feffwbl = (1.0e0 + discount_rate) ** life_blkt
    crffwbl = (feffwbl * discount_rate) / (feffwbl - 1.0e0)
    annfwbl = (fwallcst + blkcst) * (1.0e0 + cfind_lsa) * fcap0cp * crffwbl
    if prorate is not None:
        life_blkt_fpy, life_div_fpy, cplife = prorate
        annfwbl *= 1.0e0 - life_blkt_fpy / life_plant
    coefwbl = 1.0e9 * annfwbl / kwhpy

    fefdiv = (1.0e0 + discount_rate) ** life_div
    crfdiv = (fefdiv * discount_rate) / (fefdiv - 1.0e0)
    anndiv = divcst * (1.0e0 + cfind_lsa) * fcap0cp * crfdiv
    if prorate is not None:
        anndiv *= 1.0e0 - life_div_fpy / life_plant
    coediv = 1.0e9 * anndiv / kwhpy

    if centrepost is None:
        coecp = 0.0e0
    else:
        cplife_cal, cpstcst = centrepost
        fefcp = (1.0e0 + discount_rate) ** cplife_cal
        crfcp = (fefcp * discount_rate) / (fefcp - 1.0e0)
        anncp = cpstcst * (1.0e0 + cfind_lsa) * fcap0cp * crfcp
        if prorate is not None:
            anncp *= 1.0e0 - cplife / life_plant
        coecp = 1.0e9 * anncp / kwhpy

    if current_drive is None:
        anncdr = 0.0e0
    else:
        cdrlife_cal, cdcost, fcdfuel = current_drive
        fefcdr = (1.0e0 + discount_rate) ** cdrlife_cal
        crfcdr = (fefcdr * discount_rate) / (fefcdr - 1.0e0)
        anncdr = (
            cdcost * fcdfuel / (1.0e0 - fcdfuel) * (1.0e0 + cfind_lsa) * fcap0cp * crfcdr
        )
    coecdr = 1.0e9 * anncdr / kwhpy

    #  Net electric power is clamped at zero with a double where: a single clamp gives a nan gradient.
    is_negative = p_plant_electric_net_mw < 0.0
    sqrt_p_plant_electric_net_mw_1200 = jnp.where(
        is_negative,
        0.0,
        safe_sqrt(jnp.where(is_negative, 1.0, p_plant_electric_net_mw) / 1200.0e0),
    )
    annoam = ucoam_lsa * sqrt_p_plant_electric_net_mw_1200
    coeoam = 1.0e9 * annoam / kwhpy

    annfuel = (
        ucfuel * p_plant_electric_net_mw / 1200.0e0
        + 1.0e-6
        * f_plasma_fuel_helium3
        * wtgpd
        * 1.0e-3
        * uche3
        * _N_DAY_YEAR
        * f_t_plant_available
    )
    coefuel = 1.0e9 * annfuel / kwhpy

    annwst = ucwst_lsa * sqrt_p_plant_electric_net_mw_1200
    coewst = 1.0e9 * annwst / kwhpy

    anndecom = (
        decomf
        * concost
        * fcr0
        / (1.0e0 + discount_rate - dintrt) ** (life_plant - dtlife)
    )
    coedecom = 1.0e9 * anndecom / kwhpy

    coefuelt = coefwbl + coediv + coecdr + coecp + coefuel + coewst
    coe = coecap + coefuelt + coeoam + coedecom
    return moneyint, capcost, coecap, coeoam, coefuelt, coe
