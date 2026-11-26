"""Pure functions for the vacuum pumping and vacuum vessel models.

`calculate_vacuum_pumping_simple` is the simple steady-state model; `calculate_duct_target`, `duct_diameter_residual`
and `calculate_duct_shield` are the detailed duct-sizing model, whose diameter is solved in the graph. The vacuum vessel
functions are for the tokamak path.
"""

import jax
import jax.numpy as jnp

from processax.process.models.engineering.ivc_functions import dshellvol, eshellvol

# Species order: N2, D-T, He, D-T.
XMULT = (1.0, 0.423, 0.378, 0.423)

# Nominal pump speed (m^3/s) per species, for turbomolecular and compound cryopumps.
SP_TURBOMOLECULAR    = (1.95, 1.8, 1.8, 1.8)
SP_COMPOUND_CRYOPUMP = (9.0, 25.0, 5.0, 25.0)

# Cryopumps are doubled, for continuous operation with regeneration.
PUMPS_PER_UNIT_TURBOMOLECULAR = 1.0
PUMPS_PER_UNIT_CRYOPUMP       = 2.0

_BOLTZMANN_CONSTANT         = 1.38e-23         # J/K
_DUCT_SHIELD_DENSITY        = 7900.0           # kg/m^3
_DUCT_SHIELD_SOLID_FRACTION = 0.9
_UMASS                      = 1.660538921e-27  # kg


def calculate_vacuum_pumping_simple(
    molflow_plasma_fuelling_required,
    molflow_vac_pumps,
    volflow_vac_pumps_max,
    f_a_vac_pump_port_plasma_surface,
    f_volflow_vac_pumps_impedance,
    a_plasma_surface,
    n_tf_coils,
    outgasfactor,
    pres_vv_chamber_base,
    outgasindex,
    t_plant_pulse_dwell,
):
    """Combined pump count (-) for the simple steady-state model.

    The larger of an ITER-cryopump-throughput estimate and a pump-down-time estimate.

    Parameters
    ----------
    molflow_plasma_fuelling_required :
        Plasma fuelling rate (nucleus-pairs/s).
    molflow_vac_pumps :
        Pump throughput (molecules/s).
    volflow_vac_pumps_max :
        Maximum pumping speed per unit area for D-T, molecular flow.
    f_a_vac_pump_port_plasma_surface :
        Pumping-port area as a fraction of plasma surface area.
    f_volflow_vac_pumps_impedance :
        Effective pumping-speed reduction factor due to duct impedance.
    a_plasma_surface :
        Plasma surface area (m^2).
    n_tf_coils :
        Number of TF coils.
    outgasfactor :
        Outgassing prefactor (Pa m s^-1).
    pres_vv_chamber_base :
        Base pressure during dwell (Pa).
    outgasindex :
        Outgassing decay index.
    t_plant_pulse_dwell :
        Dwell time between pulses (s).
    """
    n_iter_vacuum_pumps = molflow_plasma_fuelling_required / molflow_vac_pumps

    pumpspeed = (
        volflow_vac_pumps_max
        * f_a_vac_pump_port_plasma_surface
        * f_volflow_vac_pumps_impedance
        * a_plasma_surface
        / n_tf_coils
    )

    wallarea = (a_plasma_surface / 1084.0) * 2000.0
    pumpdownspeed = (
        outgasfactor * wallarea / pres_vv_chamber_base
    ) * t_plant_pulse_dwell ** (-outgasindex)
    npumpdown = pumpdownspeed / pumpspeed

    return jnp.maximum(n_iter_vacuum_pumps, npumpdown)


# Duct sizing: the pumps and the target conductance are computed; the diameter is what solves `duct_diameter_residual`.


def calculate_duct_lengths(dr_shld_outboard, dr_tf_inboard):
    """Lengths (m) of the three duct segments: (l1, l2, l3)."""
    return dr_shld_outboard + dr_tf_inboard, dr_shld_outboard + 4.0, jnp.asarray(2.0)


def duct_conductance(diameter, l1, l2, l3, xmult_i):
    """Effective conductance (m^3/s) of a duct of diameter `diameter`; increasing and convex for positive diameters.

    Three conductance elements in series: the aperture, the first duct run (length l1, diameter
    `diameter`) and two further runs (lengths l2 and l3, diameter 1.2 * diameter).

    Parameters
    ----------
    diameter :
        Duct diameter (m).
    l1, l2, l3 :
        Duct segment lengths (m).
    xmult_i :
        Conductance-to-nitrogen multiplier of this gas species.
    """
    a1 = 0.25 * jnp.pi * diameter * diameter
    a2 = 1.44 * a1
    a3 = a2
    k1 = (4.0 / 3.0) * diameter / (l1 + (4.0 / 3.0) * diameter)
    k2 = (4.0 / 3.0) * diameter * 1.2 / (l2 + (4.0 / 3.0) * diameter * 1.2)
    k3 = (4.0 / 3.0) * diameter * 1.2 / (l3 + (4.0 / 3.0) * diameter * 1.2)
    cap = 119.0 * a1 / xmult_i
    c1 = 119.0 * a1 * k1 / xmult_i
    c2 = 119.0 * a2 * k2 / xmult_i
    c3 = 119.0 * a3 * k3 / xmult_i
    return 1.0 / (1.0 / cap + 1.0 / c1 + 1.0 / c2 + 1.0 / c3)


def duct_diameter_residual(diameter, l1, l2, l3, xmult_i, ceff_i):
    """`duct_conductance(diameter, ...) - ceff_i`; zero at the duct diameter that gives the target conductance."""
    return duct_conductance(diameter, l1, l2, l3, xmult_i) - ceff_i


def _first_fit_conductance(l1, l2, l3, xmult_i, ceff_i_init, a1max, s_i, max_outer=64):
    """The conductance to solve the duct for, fitted to the space between TF coils, and the one after the last shrink.

    Starting from the target conductance `ceff_i_init`, the target is shrunk by 10% per step until the duct
    area (0.25 pi d^2) fits within a1max. It gives up once the target falls to 1.1 s_i. The steps are capped
    at max_outer. A discrete selection, and no solve: the conductance grows with the diameter, so a duct fits
    exactly when its target is below the conductance of the duct that fills a1max.

    Parameters
    ----------
    l1, l2, l3 :
        Duct segment lengths (m).
    xmult_i :
        Conductance-to-nitrogen multiplier of this gas species.
    ceff_i_init :
        Initial target conductance (m^3/s).
    a1max :
        Maximum aperture area available between adjacent TF coils (m^2).
    s_i :
        Required pump speed of this gas species (m^3/s).
    max_outer :
        Cap on the number of 10% shrink steps.
    """
    _, ceff = jax.lax.scan(
        lambda c, _: (c * 0.9, c), ceff_i_init, None, length=max_outer
    )
    fits = ceff < duct_conductance(jnp.sqrt(4.0 * a1max / jnp.pi), l1, l2, l3, xmult_i)
    ceff_next = jnp.where(fits, ceff, ceff * 0.9)
    too_small = jnp.logical_and(jnp.logical_not(fits), ceff_next <= 1.1 * s_i)
    # argmax returns the first maximal entry; the last candidate always stops.
    stop = jnp.logical_or(
        fits, jnp.logical_or(too_small, jnp.arange(max_outer) == max_outer - 1)
    )
    k = jnp.argmax(stop)
    return ceff[k], ceff_next[k]


def _duct_target_given(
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
    sp,
    pumps_per_unit,
    pres_vv_chamber_base,
    pres_div_chamber_burn,
    outgrat_fw,
    l1,
    l2,
    l3,
):
    """Pumps (not rounded), ducts, the species that sizes the duct and the conductance that duct is solved for.

    Each gas species in turn raises the pump count and resizes the duct if the system so far is too slow for it,
    so the last species to do so sizes the duct. If none does, the target is 1e-6 m^3/s for the second species.

    Returns (pumpn, nduct, imax, ceff_used).
    """
    xmult = jnp.asarray(XMULT)
    sp = jnp.asarray(sp)

    ntf = jnp.floor(n_tf_coils)
    ndiv = n_divertors
    nduct = ntf * ndiv

    frate = gasld + qtorus * 6.64e-27
    thcsh = dr_shld_inboard / 3.0

    area = a_plasma_surface * (rminor + dsol) / rminor
    ogas = outgrat_fw * area * 10.0
    s0 = ogas / pres_vv_chamber_base

    volume = vol_plasma * (rminor + dsol) * (rminor + dsol) / (rminor * rminor)
    # log(pend / pstart) = log(100).
    s1 = volume / tpump * jnp.log(100.0)

    source = (p_fusion_total_mw * 1.0e6) * 1.47e-09
    fhe = source / (frate * 4.985e5)
    s2 = source / pres_div_chamber_burn / fhe
    s3 = (frate * 4.985e5 - source) / (pres_div_chamber_burn * (1.0 - fhe))
    s = jnp.stack([s0, s1, s2, s3])

    theta = jnp.pi / ntf
    a1max = (rmajor + rminor - ritf - thcsh / jnp.tan(theta)) ** 2 * jnp.tan(theta)

    def outer_body(i, carry):
        imax, cmax, pumpn, ceff_used = carry
        sp_i = sp[i]
        xmult_i = xmult[i]
        xmult_imax = xmult[imax]
        s_i = s[i]

        sss = nduct / (1.0 / sp_i / pumpn + (1.0 / cmax) * xmult_i / xmult_imax)

        def do_process(_):
            ccc = 2.0 * s_i / nduct
            pumpn1 = 1.0 / (sp_i * (nduct / s_i - 1.0 / ccc))
            pumpn2 = 1.01 * s_i / (sp_i * nduct)
            pumpn_new = jnp.maximum(pumpn, jnp.maximum(pumpn1, pumpn2))
            ceff_i_val = 1.0 / (nduct / s_i - 1.0 / (sp_i * pumpn_new))
            ceff_used_i, ceff_final_i = _first_fit_conductance(
                l1, l2, l3, xmult_i, ceff_i_val, a1max, s_i
            )
            return (i, ceff_final_i, pumpn_new, ceff_used_i)

        def do_skip(_):
            return (imax, cmax, pumpn, ceff_used)

        return jax.lax.cond(sss > s_i, do_skip, do_process, operand=None)

    imax, _cmax, pumpn, ceff_used = jax.lax.fori_loop(
        0, 4, outer_body, (jnp.asarray(1), jnp.asarray(0.01), jnp.asarray(1.0), jnp.asarray(1e-6))
    )

    return pumpn * nduct * pumps_per_unit, nduct, imax, ceff_used


def _derive_vacuum_locals(
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    r_shld_inboard_inner,
    dr_shld_vv_gap_inboard,
    dr_vv_inboard,
    molflow_plasma_fuelling_required,
    m_fuel_amu,
):
    """Derived vacuum locals (dsol, ritf, gasld) from the build and physics inputs.

    Returns (dsol, ritf, gasld).
    """
    dsol = 0.5 * (dr_fw_plasma_gap_inboard + dr_fw_plasma_gap_outboard)
    ritf = r_shld_inboard_inner - dr_shld_vv_gap_inboard - dr_vv_inboard
    gasld = 2.0 * molflow_plasma_fuelling_required * m_fuel_amu * _UMASS
    return dsol, ritf, gasld


def calculate_duct_target(
    sp,
    pumps_per_unit,
    tpump,
    p_fusion_total_mw,
    rmajor,
    rminor,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    a_plasma_surface,
    vol_plasma,
    dr_shld_inboard,
    r_shld_inboard_inner,
    dr_shld_vv_gap_inboard,
    dr_vv_inboard,
    n_tf_coils,
    n_divertors,
    molflow_plasma_fuelling_required,
    m_fuel_amu,
    pres_vv_chamber_base,
    pres_div_chamber_burn,
    outgrat_fw,
    l1,
    l2,
    l3,
):
    """Pump count, duct count and what the duct is solved for, with qtorus = 0.

    Returns (n_vac_pumps_high, n_vv_vacuum_ducts, xmult_i, ceff_i, diameter_start); the diameter's Newton starts at 1 m.
    """
    dsol, ritf, gasld = _derive_vacuum_locals(
        dr_fw_plasma_gap_inboard,
        dr_fw_plasma_gap_outboard,
        r_shld_inboard_inner,
        dr_shld_vv_gap_inboard,
        dr_vv_inboard,
        molflow_plasma_fuelling_required,
        m_fuel_amu,
    )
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
        0.0,
        gasld,
        sp,
        pumps_per_unit,
        pres_vv_chamber_base,
        pres_div_chamber_burn,
        outgrat_fw,
        l1,
        l2,
        l3,
    )
    return jnp.floor(pumpn + 0.5), nduct, jnp.asarray(XMULT)[imax], ceff_used, jnp.asarray(1.0)


def calculate_duct_shield(dia_vv_vacuum_ducts, l1, l2, l3):
    """Duct length scaling (m^2.4) and shield mass (kg) of the sized duct: (dlscal, m_vv_vacuum_duct_shield)."""
    dlscal = l1 * dia_vv_vacuum_ducts**1.4 + (l2 + l3) * (dia_vv_vacuum_ducts * 1.2) ** 1.4

    thdsh = 0.0  # no biological shielding
    arsh = 0.25 * jnp.pi * ((dia_vv_vacuum_ducts * 1.2 + thdsh) ** 2 - (dia_vv_vacuum_ducts * 1.2) ** 2)
    mvdsh = arsh * (l2 + l3) * _DUCT_SHIELD_DENSITY * _DUCT_SHIELD_SOLID_FRACTION

    return dlscal, mvdsh


def pumping_time_dwell(t_plant_pulse_dwell, t_plant_pulse_coil_precharge):
    """Pumping time (s) when pumping during the dwell, or the precharge if there is no dwell."""
    return jnp.where(t_plant_pulse_dwell == 0, t_plant_pulse_coil_precharge, t_plant_pulse_dwell)


def pumping_time_precharge(t_plant_pulse_coil_precharge):
    """Pumping time (s) when pumping during the precharge only."""
    return t_plant_pulse_coil_precharge


def pumping_time_dwell_and_precharge(t_plant_pulse_dwell, t_plant_pulse_coil_precharge):
    """Pumping time (s) when pumping during the dwell and the precharge."""
    return jnp.where(
        t_plant_pulse_dwell == 0,
        t_plant_pulse_coil_precharge,
        t_plant_pulse_dwell + t_plant_pulse_coil_precharge,
    )


# VacuumVessel: reached on the tokamak path only.


def calculate_vessel_half_height(
    z_tf_inside_half,
    dz_shld_vv_gap,
    dz_vv_lower,
    dz_blkt_upper,
    dz_shld_upper,
    z_plasma_xpoint_upper,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    dr_fw_inboard,
    dr_fw_outboard,
):
    """Vacuum vessel internal half-height (m), single-null divertor configuration.

    Parameters
    ----------
    z_tf_inside_half :
        TF coil internal half-height (m).
    dz_shld_vv_gap :
        Gap between shield and vacuum vessel (m).
    dz_vv_lower :
        Lower vacuum vessel thickness (m).
    dz_blkt_upper :
        Upper blanket thickness (m).
    dz_shld_upper :
        Upper shield thickness (m).
    z_plasma_xpoint_upper :
        Height of the upper plasma X-point (m).
    dr_fw_plasma_gap_inboard, dr_fw_plasma_gap_outboard :
        Inboard and outboard scrape-off gaps (m).
    dr_fw_inboard, dr_fw_outboard :
        Inboard and outboard first wall thicknesses (m).

    Returns
    -------
    :
        Vacuum vessel internal half-height (m).
    """
    z_bottom = z_tf_inside_half - dz_shld_vv_gap - dz_vv_lower

    z_top = z_plasma_xpoint_upper + 0.5 * (
        dr_fw_plasma_gap_inboard
        + dr_fw_plasma_gap_outboard
        + dr_fw_inboard
        + dr_fw_outboard
    )
    z_top = z_top + dz_blkt_upper + dz_shld_upper

    return 0.5 * (z_top + z_bottom)


def calculate_vessel_half_height_double_null(
    z_tf_inside_half,
    dz_shld_vv_gap,
    dz_vv_lower,
):
    """Vacuum vessel internal half-height (m), double-null divertor configuration.

    Parameters
    ----------
    z_tf_inside_half :
        TF coil internal half-height (m).
    dz_shld_vv_gap :
        Gap between shield and vacuum vessel (m).
    dz_vv_lower :
        Lower vacuum vessel thickness (m).

    Returns
    -------
    :
        Vacuum vessel internal half-height (m).
    """
    return z_tf_inside_half - dz_shld_vv_gap - dz_vv_lower


def calculate_elliptical_vessel_volumes(
    rmajor,
    rminor,
    triang,
    r_shld_inboard_inner,
    r_shld_outboard_outer,
    dz_vv_half,
    dr_vv_inboard,
    dr_vv_outboard,
    dz_vv_upper,
    dz_vv_lower,
):
    """Volumes (m^3) of the elliptical-cross-section vacuum vessel.

    Parameters
    ----------
    rmajor, rminor, triang :
        Plasma major radius (m), minor radius (m) and triangularity.
    r_shld_inboard_inner, r_shld_outboard_outer :
        Inner radius of the inboard shield and outer radius of the outboard shield (m).
    dz_vv_half :
        Vacuum vessel internal half-height (m).
    dr_vv_inboard, dr_vv_outboard :
        Inboard and outboard vacuum vessel thicknesses (m).
    dz_vv_upper, dz_vv_lower :
        Upper and lower vacuum vessel thicknesses (m).

    Returns
    -------
    tuple
        (vol_vv_inboard, vol_vv_outboard, vol_vv), before the fvoldw coverage factor.
    """
    r_1 = rmajor - rminor * triang
    r_2 = r_1 - r_shld_inboard_inner
    r_3 = r_shld_outboard_outer - r_1

    return eshellvol(
        rshell=r_1,
        rmini=r_2,
        rmino=r_3,
        zminor=dz_vv_half,
        drin=dr_vv_inboard,
        drout=dr_vv_outboard,
        dz=(dz_vv_upper + dz_vv_lower) / 2,
    )


def calculate_dshaped_vessel_volumes(
    r_shld_inboard_inner,
    r_shld_outboard_outer,
    dz_vv_half,
    dr_vv_inboard,
    dr_vv_outboard,
    dz_vv_upper,
    dz_vv_lower,
):
    """Volumes (m^3) of the D-shaped-cross-section vacuum vessel, for spherical tokamaks.

    Parameters
    ----------
    r_shld_inboard_inner, r_shld_outboard_outer :
        Inner radius of the inboard shield and outer radius of the outboard shield (m).
    dz_vv_half :
        Vacuum vessel internal half-height (m).
    dr_vv_inboard, dr_vv_outboard :
        Inboard and outboard vacuum vessel thicknesses (m).
    dz_vv_upper, dz_vv_lower :
        Upper and lower vacuum vessel thicknesses (m).

    Returns
    -------
    tuple
        (vol_vv_inboard, vol_vv_outboard, vol_vv), before the fvoldw coverage factor.
    """
    r_1 = r_shld_inboard_inner
    r_2 = r_shld_outboard_outer - r_1

    return dshellvol(
        rmajor=r_1,
        rminor=r_2,
        zminor=dz_vv_half,
        drin=dr_vv_inboard,
        drout=dr_vv_outboard,
        dz=(dz_vv_upper + dz_vv_lower) / 2,
    )


def calculate_vacuum_vessel_mass(vol_vv_raw, fvoldw, den_steel):
    """Vacuum vessel volume (m^3) and mass (kg) after the fvoldw coverage factor.

    Parameters
    ----------
    vol_vv_raw :
        Vacuum vessel volume before the coverage factor (m^3).
    fvoldw :
        Vacuum vessel volume coverage factor.
    den_steel :
        Steel density (kg/m^3).

    Returns
    -------
    tuple
        (vol_vv, m_vv).
    """
    vol_vv = fvoldw * vol_vv_raw
    m_vv = vol_vv * den_steel
    return vol_vv, m_vv


def calculate_vacuum_vessel_outputs(
    z_tf_inside_half,
    dz_shld_vv_gap,
    dz_vv_lower,
    dz_blkt_upper,
    dz_shld_upper,
    z_plasma_xpoint_upper,
    dr_fw_plasma_gap_inboard,
    dr_fw_plasma_gap_outboard,
    dr_fw_inboard,
    dr_fw_outboard,
    rmajor,
    rminor,
    triang,
    r_shld_inboard_inner,
    r_shld_outboard_outer,
    dr_vv_inboard,
    dr_vv_outboard,
    dz_vv_upper,
    fvoldw,
    den_steel,
):
    """Vacuum vessel half-height, volumes and mass for the single-null elliptical configuration.

    Returns (dz_vv_half, vol_vv_inboard, vol_vv_outboard, vol_vv, m_vv).
    """
    dz_vv_half = calculate_vessel_half_height(
        z_tf_inside_half=z_tf_inside_half,
        dz_shld_vv_gap=dz_shld_vv_gap,
        dz_vv_lower=dz_vv_lower,
        dz_blkt_upper=dz_blkt_upper,
        dz_shld_upper=dz_shld_upper,
        z_plasma_xpoint_upper=z_plasma_xpoint_upper,
        dr_fw_plasma_gap_inboard=dr_fw_plasma_gap_inboard,
        dr_fw_plasma_gap_outboard=dr_fw_plasma_gap_outboard,
        dr_fw_inboard=dr_fw_inboard,
        dr_fw_outboard=dr_fw_outboard,
    )

    vol_vv_inboard, vol_vv_outboard, vol_vv_raw = calculate_elliptical_vessel_volumes(
        rmajor=rmajor,
        rminor=rminor,
        triang=triang,
        r_shld_inboard_inner=r_shld_inboard_inner,
        r_shld_outboard_outer=r_shld_outboard_outer,
        dz_vv_half=dz_vv_half,
        dr_vv_inboard=dr_vv_inboard,
        dr_vv_outboard=dr_vv_outboard,
        dz_vv_upper=dz_vv_upper,
        dz_vv_lower=dz_vv_lower,
    )

    vol_vv, m_vv = calculate_vacuum_vessel_mass(vol_vv_raw, fvoldw, den_steel)

    return dz_vv_half, vol_vv_inboard, vol_vv_outboard, vol_vv, m_vv


def calculate_vacuum_vessel_outputs_double_null(
    z_tf_inside_half,
    dz_shld_vv_gap,
    dz_vv_lower,
    rmajor,
    rminor,
    triang,
    r_shld_inboard_inner,
    r_shld_outboard_outer,
    dr_vv_inboard,
    dr_vv_outboard,
    dz_vv_upper,
    fvoldw,
    den_steel,
):
    """Vacuum vessel half-height, volumes and mass for the double-null elliptical configuration.

    Returns (dz_vv_half, vol_vv_inboard, vol_vv_outboard, vol_vv, m_vv).
    """
    dz_vv_half = calculate_vessel_half_height_double_null(
        z_tf_inside_half=z_tf_inside_half,
        dz_shld_vv_gap=dz_shld_vv_gap,
        dz_vv_lower=dz_vv_lower,
    )

    vol_vv_inboard, vol_vv_outboard, vol_vv_raw = calculate_elliptical_vessel_volumes(
        rmajor=rmajor,
        rminor=rminor,
        triang=triang,
        r_shld_inboard_inner=r_shld_inboard_inner,
        r_shld_outboard_outer=r_shld_outboard_outer,
        dz_vv_half=dz_vv_half,
        dr_vv_inboard=dr_vv_inboard,
        dr_vv_outboard=dr_vv_outboard,
        dz_vv_upper=dz_vv_upper,
        dz_vv_lower=dz_vv_lower,
    )

    vol_vv, m_vv = calculate_vacuum_vessel_mass(vol_vv_raw, fvoldw, den_steel)

    return dz_vv_half, vol_vv_inboard, vol_vv_outboard, vol_vv, m_vv


def calculate_vacuum_vessel_outputs_dshaped_double_null(
    z_tf_inside_half,
    dz_shld_vv_gap,
    dz_vv_lower,
    r_shld_inboard_inner,
    r_shld_outboard_outer,
    dr_vv_inboard,
    dr_vv_outboard,
    dz_vv_upper,
    fvoldw,
    den_steel,
):
    """Vacuum vessel half-height, volumes and mass for the double-null D-shaped configuration.

    Returns (dz_vv_half, vol_vv_inboard, vol_vv_outboard, vol_vv, m_vv).
    """
    dz_vv_half = calculate_vessel_half_height_double_null(
        z_tf_inside_half=z_tf_inside_half,
        dz_shld_vv_gap=dz_shld_vv_gap,
        dz_vv_lower=dz_vv_lower,
    )

    vol_vv_inboard, vol_vv_outboard, vol_vv_raw = calculate_dshaped_vessel_volumes(
        r_shld_inboard_inner=r_shld_inboard_inner,
        r_shld_outboard_outer=r_shld_outboard_outer,
        dz_vv_half=dz_vv_half,
        dr_vv_inboard=dr_vv_inboard,
        dr_vv_outboard=dr_vv_outboard,
        dz_vv_upper=dz_vv_upper,
        dz_vv_lower=dz_vv_lower,
    )

    vol_vv, m_vv = calculate_vacuum_vessel_mass(vol_vv_raw, fvoldw, den_steel)

    return dz_vv_half, vol_vv_inboard, vol_vv_outboard, vol_vv, m_vv
