"""TF coil quench chain: material resistivity and heat capacity, hotspot current density and dump voltage."""

import jax.numpy as jnp
import numpy as np

from processax.process.models.safe_math import safe_sqrt

QUENCH_HELIUM_PRESSURE_PA = 6.0e5
"""ITER TF coolant helium pressure (Pa), fixed rather than an input. The `P` argument
of every CoolProp call in this chain."""


N_QUENCH_GAUSS_LEGENDRE_NODES = 75
"""Gauss-Legendre quadrature nodes (`np.polynomial.legendre.leggauss(75)`). A
quadrature resolution, not a model choice."""


QUENCH_GAUSS_LEGENDRE_NODES, QUENCH_GAUSS_LEGENDRE_WEIGHTS = (
    np.polynomial.legendre.leggauss(N_QUENCH_GAUSS_LEGENDRE_NODES)
)
"""Gauss-Legendre nodes and weights, built once at import from `leggauss` above."""


COPPER_DENSITY_QUENCH = 8960.0
"""Copper density (kg/m^3) used by the quench model. **Not** `constants.DEN_COPPER`
(8900.0)."""


NB3SN_DENSITY = 8040.0
"""Nb3Sn density (kg/m^3)."""


FLUENCE_MODEL_RANGE = (0.0, 1.5e23)
"""Fluence range the irradiation-resistivity fit is valid over; outside it the value
is clipped."""


_CU_CP_POLY = (1.131, -9.454, 12.99, -5.501, 0.7637)
"""NIST Monograph 177 eq. 7-1."""


_CU_MAGNETORESISTANCE_POLY = (-2.662, 0.3168, 0.6229, -0.1839, 0.01827)
"""NIST Monograph 177 eq. 8-7."""


_CU_RHO_REF = 1.553e-8
"""`p9` in both `_copper_rrr_resistivity` and `_copper_magneto_resistivity`."""


_CU_MAGNETORESISTANCE_FIELD_FLOOR = 1e-2
"""Below this field the magnetoresistance correction is skipped entirely."""


def copper_specific_heat_capacity(temperature):
    """Cryogenic copper specific heat capacity (J/(kg K)), NIST Monograph 177 eq. 7-1."""
    logt = jnp.log10(temperature)
    logcp = sum(c * logt**i for i, c in enumerate(_CU_CP_POLY))
    return 10**logcp


def copper_rrr_resistivity(temperature, rrr):
    """Copper electrical resistivity (ohm m) from temperature and RRR.

    The p4 = -1.14 sign is kept as in the source paper, which flags it as a typo.
    """
    p1 = 1.171e-17
    p2 = 4.49
    p3 = 3.841e10
    p4 = -1.14
    p5 = 50.0
    p6 = 6.428
    p7 = 0.4531
    rho_c = 0.0

    t = temperature

    # exp(-(p5/t)**p6) is 0 at t == 0 but has a nan derivative there; the double-where guard keeps the tangent finite.
    at_zero = t == 0.0
    t_safe = jnp.where(at_zero, 1.0, t)

    rho_o = _CU_RHO_REF / rrr
    numerator = p1 * t**p2
    denominator = 1.0 + p1 * p3 * t ** (p2 + p4) * jnp.exp(-((p5 / t_safe) ** p6))
    rho_i = numerator / denominator + rho_c
    rho_io = p7 * rho_i * rho_o / (rho_i + rho_o)

    return rho_o + rho_i + rho_io


def copper_irradiation_resistivity(fluence):
    """Radiation-induced copper resistivity (ohm m)."""
    c1 = 0.00283
    c2 = -0.0711
    c3 = 0.77982
    res_scale = 1e-9
    flu_scale = 1e-22

    fluence_norm = flu_scale * fluence
    return res_scale * (c1 * fluence_norm**3 + c2 * fluence_norm**2 + c3 * fluence_norm)


def copper_magneto_resistivity(resistivity, field):
    """Copper resistivity (ohm m) with the magnetoresistance correction.

    The log10 is guarded by substitution so the untaken branch carries no NaN gradient.
    """
    above_floor = field > _CU_MAGNETORESISTANCE_FIELD_FLOOR
    safe_field = jnp.where(above_floor, field, 1.0)

    x = jnp.log10(_CU_RHO_REF * safe_field / resistivity)
    a = sum(c * x**i for i, c in enumerate(_CU_MAGNETORESISTANCE_POLY))

    return jnp.where(above_floor, resistivity * (1.0 + 10**a), resistivity)


def copper_electrical_resistivity(temperature, field, rrr, fluence):
    """Copper resistivity (ohm m) including RRR, irradiation and magnetoresistance."""
    rho_rrr = copper_rrr_resistivity(temperature, rrr)
    rho_irr = copper_irradiation_resistivity(fluence)
    return copper_magneto_resistivity(rho_rrr + rho_irr, field)


def nb3sn_specific_heat_capacity(temperature):
    """Nb3Sn specific heat capacity (J/(kg K)), normal state."""
    gamma = 0.1
    beta = 0.001
    cp_300 = 210.0

    cp_low = beta * temperature**3 + gamma * temperature

    # Guarded by substitution: 1/inf is 0 at cp_low == 0 without a nan tangent.
    at_zero = cp_low == 0.0
    return jnp.where(
        at_zero, 0.0, 1.0 / (1.0 / cp_300 + 1.0 / jnp.where(at_zero, 1.0, cp_low))
    )


def quench_integrands_at_temperature(
    *, temperature, field, rrr, fluence, den_helium, cp_helium
):
    """Three per-material quench integrands (J s/(m3 ohm m K)) at one temperature.

    Helium density (kg/m3) and specific heat (J/(kg K)) at 6 bar are arguments, so the chain stays pure and traceable.
    """
    nu_cu = copper_electrical_resistivity(temperature, field, rrr, fluence)

    ihe_integrand = cp_helium * den_helium / nu_cu
    icu_integrand = (
        copper_specific_heat_capacity(temperature) * COPPER_DENSITY_QUENCH / nu_cu
    )
    isc_integrand = nb3sn_specific_heat_capacity(temperature) * NB3SN_DENSITY / nu_cu

    return ihe_integrand, icu_integrand, isc_integrand


def quench_quadrature_temperatures(*, temp_he_peak, temp_quench_max):
    """The 75 quadrature temperatures (K) at which helium properties are needed."""
    nodes = jnp.asarray(QUENCH_GAUSS_LEGENDRE_NODES)
    return 0.5 * (nodes + 1.0) * (temp_quench_max - temp_he_peak) + temp_he_peak


def quench_integrals(
    *,
    temp_he_peak,
    temp_quench_max,
    field,
    rrr,
    fluence,
    den_helium_at_nodes,
    cp_helium_at_nodes,
):
    """Three material-property integrals (i_he, i_cu, i_sc) over [temp_he_peak, temp_quench_max].

    Gauss-Legendre quadrature, vectorised. The helium arrays are evaluated at quench_quadrature_temperatures.
    """
    weights = jnp.asarray(QUENCH_GAUSS_LEGENDRE_WEIGHTS)
    temperatures = quench_quadrature_temperatures(
        temp_he_peak=temp_he_peak, temp_quench_max=temp_quench_max
    )
    dti = 0.5 * weights * (temp_quench_max - temp_he_peak)

    ihe, icu, isc = quench_integrands_at_temperature(
        temperature=temperatures,
        field=field,
        rrr=rrr,
        fluence=fluence,
        den_helium=den_helium_at_nodes,
        cp_helium=cp_helium_at_nodes,
    )
    return jnp.sum(dti * ihe), jnp.sum(dti * icu), jnp.sum(dti * isc)


def calculate_quench_protection_current_density(
    *,
    tau_discharge,
    b_peak,
    f_a_cable_copper,
    f_a_cable_space_helium,
    temp_he_peak,
    temp_quench_max,
    cu_rrr,
    t_quench_detection,
    fluence,
    den_helium_at_nodes,
    cp_helium_at_nodes,
):
    """Hotspot-criterion current density limit (A/m2) per cable cross-section.

    The fluence is clipped as in PROCESS, without its warning.
    """
    fluence = jnp.clip(fluence, *FLUENCE_MODEL_RANGE)

    i_he, i_cu, i_sc = quench_integrals(
        temp_he_peak=temp_he_peak,
        temp_quench_max=temp_quench_max,
        field=b_peak,
        rrr=cu_rrr,
        fluence=fluence,
        den_helium_at_nodes=den_helium_at_nodes,
        cp_helium_at_nodes=cp_helium_at_nodes,
    )

    f_cu_cable = (1.0 - f_a_cable_space_helium) * f_a_cable_copper
    f_sc_cable = (1.0 - f_a_cable_space_helium) * (1.0 - f_a_cable_copper)

    factor = 1.0 / (0.5 * tau_discharge + t_quench_detection)
    total_integral = (
        f_a_cable_space_helium * i_he + f_cu_cable * i_cu + f_sc_cable * i_sc
    )

    return safe_sqrt(factor * f_cu_cable * total_integral)


def j_tf_wp_quench_heat_max(
    *,
    a_tf_turn_cable_space,
    a_tf_turn,
    tau_discharge,
    b_peak,
    f_a_cable_copper,
    f_a_cable_space_helium,
    temp_he_peak,
    temp_quench_max,
    cu_rrr,
    t_quench_detection,
    fluence,
    den_helium_at_nodes,
    cp_helium_at_nodes,
):
    """Winding-pack current density limit (A/m2) from the hotspot criterion, scaled by the cable-to-turn area ratio."""
    return (
        a_tf_turn_cable_space
        / a_tf_turn
        * calculate_quench_protection_current_density(
            tau_discharge=tau_discharge,
            b_peak=b_peak,
            f_a_cable_copper=f_a_cable_copper,
            f_a_cable_space_helium=f_a_cable_space_helium,
            temp_he_peak=temp_he_peak,
            temp_quench_max=temp_quench_max,
            cu_rrr=cu_rrr,
            t_quench_detection=t_quench_detection,
            fluence=fluence,
            den_helium_at_nodes=den_helium_at_nodes,
            cp_helium_at_nodes=cp_helium_at_nodes,
        )
    )


def calculate_tf_coil_quench_heat_current_density(
    a_tf_turn_cable_space_no_void,
    a_tf_turn,
    t_tf_superconductor_quench,
    b_tf_inboard_peak_with_ripple,
    f_a_tf_turn_cable_copper,
    f_a_tf_turn_cable_space_cooling,
    tftmp,
    temp_tf_conductor_quench_max,
    rrr_tf_cu,
    t_tf_quench_detection,
    flu_tf_neutron_fast_max,
    den_helium_at_nodes,
    cp_helium_at_nodes,
):
    """Converts the static helium property tables to jnp arrays and evaluates j_tf_wp_quench_heat_max."""
    return j_tf_wp_quench_heat_max(
        a_tf_turn_cable_space=a_tf_turn_cable_space_no_void,
        a_tf_turn=a_tf_turn,
        tau_discharge=t_tf_superconductor_quench,
        b_peak=b_tf_inboard_peak_with_ripple,
        f_a_cable_copper=f_a_tf_turn_cable_copper,
        f_a_cable_space_helium=f_a_tf_turn_cable_space_cooling,
        temp_he_peak=tftmp,
        temp_quench_max=temp_tf_conductor_quench_max,
        cu_rrr=rrr_tf_cu,
        t_quench_detection=t_tf_quench_detection,
        fluence=flu_tf_neutron_fast_max,
        den_helium_at_nodes=jnp.asarray(den_helium_at_nodes),
        cp_helium_at_nodes=jnp.asarray(cp_helium_at_nodes),
    )




def tf_dump_voltage_peak(*, e_tf_coil_magnetic_stored, t_tf_quench_dump, c_tf_turn):
    """Peak discharge voltage (V) imposed on one TF coil."""
    return 2.0 * e_tf_coil_magnetic_stored / (t_tf_quench_dump * c_tf_turn)


def v_tf_coil_dump_quench_kv(
    e_tf_coil_magnetic_stored, t_tf_superconductor_quench, c_tf_turn
):
    """TF coil quench dump voltage (kV)."""
    return (
        tf_dump_voltage_peak(
            e_tf_coil_magnetic_stored=e_tf_coil_magnetic_stored,
            t_tf_quench_dump=t_tf_superconductor_quench,
            c_tf_turn=c_tf_turn,
        )
        / 1.0e3
    )
