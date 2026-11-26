"""Energy confinement time scalings, power loss across the separatrix, and the H factor."""

import jax.numpy as jnp

from processax.process.models.safe_math import safe_pow, safe_sqrt


def calculate_iter_physics_basis_elongation(vol_plasma, rmajor, rminor):
    """ITER physics basis elongation kappa_ipb."""
    return (vol_plasma / (2.0 * jnp.pi * rmajor)) / (jnp.pi * rminor**2)


def neo_alcator_confinement_time(dene20, rminor, rmajor, qstar):
    """Neo-Alcator ohmic confinement time scaling."""
    return 0.07 * dene20 * rminor * rmajor * rmajor * qstar


def mirnov_confinement_time(rminor, kappa95, cur_plasma_ma):
    """Mirnov-like H-mode confinement time scaling."""
    return 0.2 * rminor * safe_sqrt(kappa95) * cur_plasma_ma


def merezhkin_muhkovatov_confinement_time(
    rmajor, rminor, kappa95, qstar, nd_plasma_electron_line_20, afuel, ten
):
    """Merezhkin-Mukhovatov ohmic and L-mode confinement time scaling."""
    return (
        3.5e-3
        * rmajor**2.75
        * safe_pow(rminor, 0.25)
        * safe_pow(kappa95, 0.125)
        * qstar
        * nd_plasma_electron_line_20
        * safe_sqrt(afuel)
        / safe_sqrt(ten / 10.0)
    )


def shimomura_confinement_time(
    rmajor, rminor, b_plasma_toroidal_on_axis, kappa95, afuel
):
    """Shimomura optimised H-mode confinement time scaling."""
    return (
        0.045
        * rmajor
        * rminor
        * b_plasma_toroidal_on_axis
        * safe_sqrt(kappa95)
        * safe_sqrt(afuel)
    )


def kaye_goldston_confinement_time(
    kappa95,
    cur_plasma_ma,
    n20,
    rmajor,
    afuel,
    b_plasma_toroidal_on_axis,
    rminor,
    p_plasma_loss_mw,
):
    """Kaye-Goldston L-mode confinement time scaling. Known defect kept as upstream: the composite
    dispatcher passes its positional arguments in the wrong order for this signature.
    """
    return (
        0.055
        * safe_pow(kappa95, 0.28)
        * cur_plasma_ma**1.24
        * safe_pow(n20, 0.26)
        * rmajor**1.65
        * safe_sqrt(afuel / 1.5)
        / (
            safe_pow(b_plasma_toroidal_on_axis, 0.09)
            * safe_pow(rminor, 0.49)
            * safe_pow(p_plasma_loss_mw, 0.58)
        )
    )


def iter_89p_confinement_time(
    cur_plasma_ma,
    rmajor,
    rminor,
    kappa,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    afuel,
    p_plasma_loss_mw,
):
    """ITER 89-P (L-mode) confinement time scaling."""
    return (
        0.048
        * safe_pow(cur_plasma_ma, 0.85)
        * rmajor**1.2
        * safe_pow(rminor, 0.3)
        * safe_sqrt(kappa)
        * safe_pow(nd_plasma_electron_line_20, 0.1)
        * safe_pow(b_plasma_toroidal_on_axis, 0.2)
        * safe_sqrt(afuel)
        / safe_sqrt(p_plasma_loss_mw)
    )


def iter_89_0_confinement_time(
    cur_plasma_ma,
    rmajor,
    rminor,
    kappa,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    afuel,
    p_plasma_loss_mw,
):
    """ITER 89-O (L-mode) confinement time scaling."""
    term1 = (
        0.04
        * safe_pow(cur_plasma_ma, 0.5)
        * safe_pow(rmajor, 0.3)
        * safe_pow(rminor, 0.8)
        * safe_pow(kappa, 0.6)
        * safe_pow(afuel, 0.5)
    )
    term2 = (
        0.064
        * safe_pow(cur_plasma_ma, 0.8)
        * rmajor**1.6
        * safe_pow(rminor, 0.6)
        * safe_pow(kappa, 0.5)
        * safe_pow(nd_plasma_electron_line_20, 0.6)
        * safe_pow(b_plasma_toroidal_on_axis, 0.35)
        * safe_pow(afuel, 0.2)
        / p_plasma_loss_mw
    )
    return term1 + term2


def iter_89_minimum_confinement_time(cur_plasma_ma, rmajor, rminor, kappa, nd_plasma_electron_line_20,
                                     b_plasma_toroidal_on_axis, afuel, p_plasma_loss_mw):
    """The smaller of ITER 89-P and ITER 89-O."""
    args = (cur_plasma_ma, rmajor, rminor, kappa, nd_plasma_electron_line_20, b_plasma_toroidal_on_axis, afuel,
            p_plasma_loss_mw)
    return jnp.minimum(iter_89p_confinement_time(*args), iter_89_0_confinement_time(*args))


def rebut_lallia_confinement_time(
    rminor,
    rmajor,
    kappa,
    afuel,
    cur_plasma_ma,
    zeff,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
):
    """Rebut-Lallia L-mode confinement time scaling."""
    rll = safe_pow(rminor**2 * rmajor * kappa, 1.0 / 3.0)
    term1 = 1.2e-2 * cur_plasma_ma * rll**1.5 / safe_sqrt(zeff)
    term2 = (
        0.146
        * safe_pow(nd_plasma_electron_line_20, 0.75)
        * safe_sqrt(cur_plasma_ma)
        * safe_sqrt(b_plasma_toroidal_on_axis)
        * rll**2.75
        * safe_pow(zeff, 0.25)
        / p_plasma_loss_mw
    )
    return 1.65 * safe_sqrt(afuel / 2.0) * (term1 + term2)


def goldston_confinement_time(
    cur_plasma_ma, rmajor, rminor, kappa95, afuel, p_plasma_loss_mw
):
    """Goldston L-mode confinement time scaling."""
    return (
        0.037
        * cur_plasma_ma
        * rmajor**1.75
        * rminor ** (-0.37)
        * safe_sqrt(kappa95)
        * safe_sqrt(afuel / 1.5)
        / safe_sqrt(p_plasma_loss_mw)
    )


def t10_confinement_time(
    nd_plasma_electron_line_20,
    rmajor,
    qstar,
    b_plasma_toroidal_on_axis,
    rminor,
    kappa95,
    p_plasma_loss_mw,
    zeff,
    cur_plasma_ma,
):
    """T-10 L-mode confinement time scaling."""
    denfac = (
        nd_plasma_electron_line_20 * rmajor * qstar / (1.3 * b_plasma_toroidal_on_axis)
    )
    denfac = jnp.minimum(1.0, denfac)
    return (
        0.095
        * rmajor
        * rminor
        * b_plasma_toroidal_on_axis
        * safe_sqrt(kappa95)
        * denfac
        / safe_pow(p_plasma_loss_mw, 0.4)
        * safe_pow(
            zeff**2 * cur_plasma_ma**4 / (rmajor * rminor * qstar**3 * kappa95**1.5),
            0.08,
        )
    )


def jaeri_confinement_time(
    kappa95,
    rminor,
    afuel,
    n20,
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    rmajor,
    qstar,
    zeff,
    p_plasma_loss_mw,
):
    """JAERI (Odajima-Shimomura) L-mode confinement time scaling."""
    gjaeri = (
        safe_pow(zeff, 0.4)
        * safe_pow((15.0 - zeff) / 20.0, 0.6)
        * safe_pow(3.0 * qstar * (qstar + 5.0) / ((qstar + 2.0) * (qstar + 7.0)), 0.6)
    )
    return (
        0.085 * kappa95 * rminor**2 * safe_sqrt(afuel)
        + 0.069
        * safe_pow(n20, 0.6)
        * cur_plasma_ma
        * safe_pow(b_plasma_toroidal_on_axis, 0.2)
        * safe_pow(rminor, 0.4)
        * rmajor**1.6
        * safe_sqrt(afuel)
        * gjaeri
        * safe_pow(kappa95, 0.2)
        / p_plasma_loss_mw
    )


def kaye_big_confinement_time(
    rmajor,
    rminor,
    b_plasma_toroidal_on_axis,
    kappa95,
    cur_plasma_ma,
    n20,
    afuel,
    p_plasma_loss_mw,
):
    """Kaye-Big confinement time scaling, from big tokamak data only."""
    return (
        0.105
        * safe_sqrt(rmajor)
        * safe_pow(rminor, 0.8)
        * safe_pow(b_plasma_toroidal_on_axis, 0.3)
        * safe_pow(kappa95, 0.25)
        * safe_pow(cur_plasma_ma, 0.85)
        * safe_pow(n20, 0.1)
        * safe_sqrt(afuel)
        / safe_sqrt(p_plasma_loss_mw)
    )


def iter_h90_p_confinement_time(
    cur_plasma_ma,
    rmajor,
    rminor,
    kappa,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    afuel,
    p_plasma_loss_mw,
):
    """ITER H90-P H-mode confinement time scaling."""
    return (
        0.064
        * safe_pow(cur_plasma_ma, 0.87)
        * rmajor**1.82
        * rminor ** (-0.12)
        * safe_pow(kappa, 0.35)
        * safe_pow(nd_plasma_electron_line_20, 0.09)
        * safe_pow(b_plasma_toroidal_on_axis, 0.15)
        * safe_sqrt(afuel)
        / safe_sqrt(p_plasma_loss_mw)
    )


def riedel_l_confinement_time(
    cur_plasma_ma,
    rmajor,
    rminor,
    kappa95,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
):
    """Riedel L-mode confinement time scaling."""
    return (
        0.044
        * safe_pow(cur_plasma_ma, 0.93)
        * rmajor**1.37
        * rminor ** (-0.049)
        * safe_pow(kappa95, 0.588)
        * safe_pow(nd_plasma_electron_line_20, 0.078)
        * safe_pow(b_plasma_toroidal_on_axis, 0.152)
        / safe_pow(p_plasma_loss_mw, 0.537)
    )


def christiansen_confinement_time(
    cur_plasma_ma,
    rmajor,
    rminor,
    kappa95,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    afuel,
):
    """Christiansen et al. L-mode confinement time scaling."""
    return (
        0.24
        * safe_pow(cur_plasma_ma, 0.79)
        * safe_pow(rmajor, 0.56)
        * rminor**1.46
        * safe_pow(kappa95, 0.73)
        * safe_pow(nd_plasma_electron_line_20, 0.41)
        * safe_pow(b_plasma_toroidal_on_axis, 0.29)
        / (safe_pow(p_plasma_loss_mw, 0.79) * safe_pow(afuel, 0.02))
    )


def lackner_gottardi_confinement_time(
    cur_plasma_ma,
    rmajor,
    rminor,
    kappa95,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
):
    """Lackner-Gottardi L-mode confinement time scaling."""
    qhat = (
        (1.0 + kappa95**2)
        * rminor**2
        * b_plasma_toroidal_on_axis
        / (0.4 * cur_plasma_ma * rmajor)
    )
    return (
        0.12
        * safe_pow(cur_plasma_ma, 0.8)
        * rmajor**1.8
        * safe_pow(rminor, 0.4)
        * kappa95
        * (1.0 + kappa95) ** (-0.8)
        * safe_pow(nd_plasma_electron_line_20, 0.6)
        * safe_pow(qhat, 0.4)
        / safe_pow(p_plasma_loss_mw, 0.6)
    )


def neo_kaye_confinement_time(
    cur_plasma_ma,
    rmajor,
    rminor,
    kappa95,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
):
    """Neo-Kaye L-mode confinement time scaling."""
    return (
        0.063
        * cur_plasma_ma**1.12
        * rmajor**1.3
        * rminor ** (-0.04)
        * safe_pow(kappa95, 0.28)
        * safe_pow(nd_plasma_electron_line_20, 0.14)
        * safe_pow(b_plasma_toroidal_on_axis, 0.04)
        / safe_pow(p_plasma_loss_mw, 0.59)
    )


def riedel_h_confinement_time(
    cur_plasma_ma,
    rmajor,
    rminor,
    kappa95,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    afuel,
    p_plasma_loss_mw,
):
    """Riedel H-mode confinement time scaling."""
    return (
        0.1
        * safe_sqrt(afuel)
        * safe_pow(cur_plasma_ma, 0.884)
        * rmajor**1.24
        * rminor ** (-0.23)
        * safe_pow(kappa95, 0.317)
        * safe_pow(b_plasma_toroidal_on_axis, 0.207)
        * safe_pow(nd_plasma_electron_line_20, 0.105)
        / safe_pow(p_plasma_loss_mw, 0.486)
    )


def iter_h90_p_amended_confinement_time(
    cur_plasma_ma, b_plasma_toroidal_on_axis, afuel, rmajor, p_plasma_loss_mw, kappa
):
    """Amended ITER H90-P confinement time scaling."""
    return (
        0.082
        * cur_plasma_ma**1.02
        * safe_pow(b_plasma_toroidal_on_axis, 0.15)
        * safe_sqrt(afuel)
        * rmajor**1.60
        / (safe_pow(p_plasma_loss_mw, 0.47) * safe_pow(kappa, 0.19))
    )


def sudo_et_al_confinement_time(
    rmajor,
    rminor,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
):
    """Sudo et al. stellarator and heliotron confinement time scaling."""
    return (
        0.17
        * safe_pow(rmajor, 0.75)
        * rminor**2
        * safe_pow(nd_plasma_electron_line_20, 0.69)
        * safe_pow(b_plasma_toroidal_on_axis, 0.84)
        * p_plasma_loss_mw ** (-0.58)
    )


def gyro_reduced_bohm_confinement_time(
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_20,
    p_plasma_loss_mw,
    rminor,
    rmajor,
):
    """Gyro-reduced Bohm confinement time scaling."""
    return (
        0.25
        * safe_pow(b_plasma_toroidal_on_axis, 0.8)
        * safe_pow(nd_plasma_electron_line_20, 0.6)
        * p_plasma_loss_mw ** (-0.6)
        * rminor**2.4
        * safe_pow(rmajor, 0.6)
    )


def lackner_gottardi_stellarator_confinement_time(
    rmajor,
    rminor,
    nd_plasma_electron_line_20,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    q,
):
    """Lackner-Gottardi stellarator confinement time scaling."""
    return (
        0.17
        * rmajor
        * rminor**2
        * safe_pow(nd_plasma_electron_line_20, 0.6)
        * safe_pow(b_plasma_toroidal_on_axis, 0.8)
        * p_plasma_loss_mw ** (-0.6)
        * safe_pow(q, 0.4)
    )


def iter_93h_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    afuel,
    rmajor,
    nd_plasma_electron_line_20,
    aspect,
    kappa,
):
    """ITER-93H (ELM-free) confinement time scaling."""
    return (
        0.036
        * cur_plasma_ma**1.06
        * safe_pow(b_plasma_toroidal_on_axis, 0.32)
        * p_plasma_loss_mw ** (-0.67)
        * safe_pow(afuel, 0.41)
        * rmajor**1.79
        * safe_pow(nd_plasma_electron_line_20, 0.17)
        * safe_pow(aspect, 0.11)
        * safe_pow(kappa, 0.66)
    )


def iter_h97p_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    nd_plasma_electron_line_19,
    rmajor,
    aspect,
    kappa,
    afuel,
):
    """ITER H97-P (ELM-free) confinement time scaling."""
    return (
        0.031
        * safe_pow(cur_plasma_ma, 0.95)
        * safe_pow(b_plasma_toroidal_on_axis, 0.25)
        * p_plasma_loss_mw ** (-0.67)
        * safe_pow(nd_plasma_electron_line_19, 0.35)
        * rmajor**1.92
        * aspect ** (-0.08)
        * safe_pow(kappa, 0.63)
        * safe_pow(afuel, 0.42)
    )


def iter_h97p_elmy_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    nd_plasma_electron_line_19,
    rmajor,
    aspect,
    kappa,
    afuel,
):
    """ITER H97-P(y) (ELMy) confinement time scaling."""
    return (
        0.029
        * safe_pow(cur_plasma_ma, 0.90)
        * safe_pow(b_plasma_toroidal_on_axis, 0.20)
        * p_plasma_loss_mw ** (-0.66)
        * safe_pow(nd_plasma_electron_line_19, 0.40)
        * rmajor**2.03
        * aspect ** (-0.19)
        * safe_pow(kappa, 0.92)
        * safe_pow(afuel, 0.2)
    )


def iter_96p_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    kappa95,
    rmajor,
    aspect,
    nd_plasma_electron_line_19,
    afuel,
    p_plasma_loss_mw,
):
    """ITER-96P (equal to ITER-97L) L-mode confinement time scaling."""
    return (
        0.023
        * safe_pow(cur_plasma_ma, 0.96)
        * safe_pow(b_plasma_toroidal_on_axis, 0.03)
        * safe_pow(kappa95, 0.64)
        * rmajor**1.83
        * safe_pow(aspect, 0.06)
        * safe_pow(nd_plasma_electron_line_19, 0.40)
        * safe_pow(afuel, 0.20)
        * p_plasma_loss_mw ** (-0.73)
    )


def valovic_elmy_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    afuel,
    rmajor,
    rminor,
    kappa,
    p_plasma_loss_mw,
):
    """Valovic modified ELMy H-mode confinement time scaling."""
    return (
        0.067
        * safe_pow(cur_plasma_ma, 0.9)
        * safe_pow(b_plasma_toroidal_on_axis, 0.17)
        * safe_pow(nd_plasma_electron_line_19, 0.45)
        * safe_pow(afuel, 0.05)
        * rmajor**1.316
        * safe_pow(rminor, 0.79)
        * safe_pow(kappa, 0.56)
        * p_plasma_loss_mw ** (-0.68)
    )


def kaye_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    kappa,
    rmajor,
    aspect,
    nd_plasma_electron_line_19,
    afuel,
    p_plasma_loss_mw,
):
    """Kaye (PPPL, April 1998) L-mode confinement time scaling."""
    return (
        0.021
        * safe_pow(cur_plasma_ma, 0.81)
        * safe_pow(b_plasma_toroidal_on_axis, 0.14)
        * safe_pow(kappa, 0.7)
        * rmajor**2.01
        * aspect ** (-0.18)
        * safe_pow(nd_plasma_electron_line_19, 0.47)
        * safe_pow(afuel, 0.25)
        * p_plasma_loss_mw ** (-0.73)
    )


def iter_pb98py_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa,
    aspect,
    afuel,
):
    """ITERH-PB98P(y) ELMy H-mode confinement time scaling.
    The kappa argument receives the IPB-corrected elongation, as upstream.
    """
    return (
        0.0615
        * safe_pow(cur_plasma_ma, 0.9)
        * safe_pow(b_plasma_toroidal_on_axis, 0.1)
        * safe_pow(nd_plasma_electron_line_19, 0.4)
        * p_plasma_loss_mw ** (-0.66)
        * rmajor**2
        * safe_pow(kappa, 0.75)
        * aspect ** (-0.66)
        * safe_pow(afuel, 0.2)
    )


def iter_ipb98y_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa,
    aspect,
    afuel,
):
    """IPB98(y) ELMy H-mode confinement time scaling. Uses the true separatrix elongation, unlike the
    other IPB98 laws.
    """
    return (
        0.0365
        * safe_pow(cur_plasma_ma, 0.97)
        * safe_pow(b_plasma_toroidal_on_axis, 0.08)
        * safe_pow(nd_plasma_electron_line_19, 0.41)
        * p_plasma_loss_mw ** (-0.63)
        * rmajor**1.93
        * safe_pow(kappa, 0.67)
        * aspect ** (-0.23)
        * safe_pow(afuel, 0.2)
    )


def iter_ipb98y1_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa_ipb,
    aspect,
    afuel,
):
    """IPB98(y,1) ELMy H-mode confinement time scaling."""
    return (
        0.0503
        * safe_pow(cur_plasma_ma, 0.91)
        * safe_pow(b_plasma_toroidal_on_axis, 0.15)
        * safe_pow(nd_plasma_electron_line_19, 0.44)
        * p_plasma_loss_mw ** (-0.65)
        * rmajor**2.05
        * safe_pow(kappa_ipb, 0.72)
        * aspect ** (-0.57)
        * safe_pow(afuel, 0.13)
    )


def iter_ipb98y2_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa_ipb,
    aspect,
    afuel,
):
    """IPB98(y,2) ELMy H-mode confinement time scaling."""
    return (
        0.0562
        * safe_pow(cur_plasma_ma, 0.93)
        * safe_pow(b_plasma_toroidal_on_axis, 0.15)
        * safe_pow(nd_plasma_electron_line_19, 0.41)
        * p_plasma_loss_mw ** (-0.69)
        * rmajor**1.97
        * safe_pow(kappa_ipb, 0.78)
        * aspect ** (-0.58)
        * safe_pow(afuel, 0.19)
    )


def iter_ipb98y3_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa_ipb,
    aspect,
    afuel,
):
    """IPB98(y,3) ELMy H-mode confinement time scaling."""
    return (
        0.0564
        * safe_pow(cur_plasma_ma, 0.88)
        * safe_pow(b_plasma_toroidal_on_axis, 0.07)
        * safe_pow(nd_plasma_electron_line_19, 0.40)
        * p_plasma_loss_mw ** (-0.69)
        * rmajor**2.15
        * safe_pow(kappa_ipb, 0.78)
        * aspect ** (-0.64)
        * safe_pow(afuel, 0.20)
    )


def iter_ipb98y4_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa_ipb,
    aspect,
    afuel,
):
    """IPB98(y,4) ELMy H-mode confinement time scaling."""
    return (
        0.0587
        * safe_pow(cur_plasma_ma, 0.85)
        * safe_pow(b_plasma_toroidal_on_axis, 0.29)
        * safe_pow(nd_plasma_electron_line_19, 0.39)
        * p_plasma_loss_mw ** (-0.70)
        * rmajor**2.08
        * safe_pow(kappa_ipb, 0.76)
        * aspect ** (-0.69)
        * safe_pow(afuel, 0.17)
    )


def iss95_stellarator_confinement_time(
    rminor,
    rmajor,
    nd_plasma_electron_line_19,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    iotabar,
):
    """ISS95 stellarator confinement time scaling."""
    return (
        0.079
        * rminor**2.21
        * safe_pow(rmajor, 0.65)
        * safe_pow(nd_plasma_electron_line_19, 0.51)
        * safe_pow(b_plasma_toroidal_on_axis, 0.83)
        * p_plasma_loss_mw ** (-0.59)
        * safe_pow(iotabar, 0.4)
    )


def iss04_stellarator_confinement_time(
    rminor,
    rmajor,
    nd_plasma_electron_line_19,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    iotabar,
):
    """ISS04 stellarator confinement time scaling."""
    return (
        0.134
        * rminor**2.28
        * safe_pow(rmajor, 0.64)
        * safe_pow(nd_plasma_electron_line_19, 0.54)
        * safe_pow(b_plasma_toroidal_on_axis, 0.84)
        * p_plasma_loss_mw ** (-0.61)
        * safe_pow(iotabar, 0.41)
    )


def ds03_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa95,
    aspect,
    afuel,
):
    """DS03 beta-independent H-mode confinement time scaling."""
    return (
        0.028
        * safe_pow(cur_plasma_ma, 0.83)
        * safe_pow(b_plasma_toroidal_on_axis, 0.07)
        * safe_pow(nd_plasma_electron_line_19, 0.49)
        * p_plasma_loss_mw ** (-0.55)
        * rmajor**2.11
        * safe_pow(kappa95, 0.75)
        * aspect ** (-0.3)
        * safe_pow(afuel, 0.14)
    )


def murari_confinement_time(
    cur_plasma_ma,
    rmajor,
    kappa_ipb,
    nd_plasma_electron_line_19,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
):
    """Murari non-power-law H-mode confinement time scaling."""
    return (
        0.0367
        * cur_plasma_ma**1.006
        * rmajor**1.731
        * kappa_ipb**1.450
        * p_plasma_loss_mw ** (-0.735)
        * (
            safe_pow(nd_plasma_electron_line_19, 0.448)
            / (
                1.0
                + jnp.exp(
                    -9.403
                    * (nd_plasma_electron_line_19 / b_plasma_toroidal_on_axis) ** -1.365
                )
            )
        )
    )


def petty08_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa_ipb,
    aspect,
):
    """Beta-independent dimensionless Petty08 confinement time scaling."""
    return (
        0.052
        * safe_pow(cur_plasma_ma, 0.75)
        * safe_pow(b_plasma_toroidal_on_axis, 0.3)
        * safe_pow(nd_plasma_electron_line_19, 0.32)
        * p_plasma_loss_mw ** (-0.47)
        * rmajor**2.09
        * safe_pow(kappa_ipb, 0.88)
        * aspect ** (-0.84)
    )


def lang_high_density_confinement_time(
    plasma_current,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line,
    p_plasma_loss_mw,
    rmajor,
    rminor,
    q,
    qstar,
    aspect,
    afuel,
    kappa_ipb,
):
    """Lang high-density confinement time scaling."""
    qratio = q / qstar
    n_gw = 1.0e14 * plasma_current / (jnp.pi * rminor * rminor)
    nratio = nd_plasma_electron_line / n_gw
    return (
        6.94e-7
        * plasma_current**1.3678
        * safe_pow(b_plasma_toroidal_on_axis, 0.12)
        * safe_pow(nd_plasma_electron_line, 0.032236)
        * (p_plasma_loss_mw * 1.0e6) ** (-0.74)
        * rmajor**1.2345
        * safe_pow(kappa_ipb, 0.37)
        * aspect**2.48205
        * safe_pow(afuel, 0.2)
        * safe_pow(qratio, 0.77)
        * safe_pow(aspect, -0.9 * jnp.log(aspect))
        * safe_pow(nratio, -0.22 * jnp.log(nratio))
    )


def hubbard_nominal_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_20,
    p_plasma_loss_mw,
):
    """Hubbard 2017 I-mode confinement time scaling, nominal."""
    return (
        0.014
        * safe_pow(cur_plasma_ma, 0.68)
        * safe_pow(b_plasma_toroidal_on_axis, 0.77)
        * safe_pow(nd_plasma_electron_line_20, 0.02)
        * p_plasma_loss_mw ** (-0.29)
    )


def hubbard_lower_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_20,
    p_plasma_loss_mw,
):
    """Hubbard 2017 I-mode confinement time scaling, lower."""
    return (
        0.014
        * safe_pow(cur_plasma_ma, 0.60)
        * safe_pow(b_plasma_toroidal_on_axis, 0.70)
        * nd_plasma_electron_line_20 ** (-0.03)
        * p_plasma_loss_mw ** (-0.33)
    )


def hubbard_upper_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_20,
    p_plasma_loss_mw,
):
    """Hubbard 2017 I-mode confinement time scaling, upper."""
    return (
        0.014
        * safe_pow(cur_plasma_ma, 0.76)
        * safe_pow(b_plasma_toroidal_on_axis, 0.84)
        * safe_pow(nd_plasma_electron_line_20, 0.07)
        * p_plasma_loss_mw ** (-0.25)
    )


def menard_nstx_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa_ipb,
    aspect,
    afuel,
):
    """Menard NSTX ELMy H-mode confinement time scaling."""
    return (
        0.095
        * safe_pow(cur_plasma_ma, 0.57)
        * b_plasma_toroidal_on_axis**1.08
        * safe_pow(nd_plasma_electron_line_19, 0.44)
        * p_plasma_loss_mw ** (-0.73)
        * rmajor**1.97
        * safe_pow(kappa_ipb, 0.78)
        * aspect ** (-0.58)
        * safe_pow(afuel, 0.19)
    )


def menard_nstx_petty08_hybrid_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    kappa_ipb,
    aspect,
    afuel,
):
    """Blend of Petty08 (1/aspect below 0.4) and NSTX (above 0.6), linear in between.
    Continuous and differentiable in aspect.
    """
    petty = petty08_confinement_time(
        cur_plasma_ma,
        b_plasma_toroidal_on_axis,
        nd_plasma_electron_line_19,
        p_plasma_loss_mw,
        rmajor,
        kappa_ipb,
        aspect,
    )
    nstx = menard_nstx_confinement_time(
        cur_plasma_ma,
        b_plasma_toroidal_on_axis,
        nd_plasma_electron_line_19,
        p_plasma_loss_mw,
        rmajor,
        kappa_ipb,
        aspect,
        afuel,
    )
    frac = jnp.clip(((1.0 / aspect) - 0.4) / (0.6 - 0.4), 0.0, 1.0)
    return frac * nstx + (1.0 - frac) * petty


def nstx_gyro_bohm_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    rmajor,
    nd_plasma_electron_line_20,
):
    """NSTX gyro-Bohm (Buxton) confinement time scaling."""
    return (
        0.21
        * safe_pow(cur_plasma_ma, 0.54)
        * safe_pow(b_plasma_toroidal_on_axis, 0.91)
        * p_plasma_loss_mw ** (-0.38)
        * rmajor**2.14
        * nd_plasma_electron_line_20 ** (-0.05)
    )


def itpa20_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    nd_plasma_electron_line_19,
    p_plasma_loss_mw,
    rmajor,
    triang,
    kappa_ipb,
    eps,
    aion,
):
    """ITPA20 confinement time scaling."""
    return (
        0.0534
        * safe_pow(cur_plasma_ma, 0.976)
        * safe_pow(b_plasma_toroidal_on_axis, 0.218)
        * safe_pow(nd_plasma_electron_line_19, 0.2442)
        * p_plasma_loss_mw ** (-0.6687)
        * rmajor**1.710
        * safe_pow(1 + triang, 0.362)
        * safe_pow(kappa_ipb, 0.799)
        * safe_pow(eps, 0.354)
        * safe_pow(aion, 0.195)
    )


def itpa20_il_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    nd_plasma_electron_line_19,
    aion,
    rmajor,
    triang,
    kappa_ipb,
):
    """ITPA20-IL confinement time scaling."""
    return (
        0.0670
        * cur_plasma_ma**1.291
        * b_plasma_toroidal_on_axis**-0.134
        * safe_pow(nd_plasma_electron_line_19, 0.1473)
        * p_plasma_loss_mw ** (-0.6442)
        * rmajor**1.194
        * safe_pow(1 + triang, 0.560)
        * safe_pow(kappa_ipb, 0.673)
        * safe_pow(aion, 0.302)
    )


def ncst_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    nd_plasma_electron_line_19,
):
    """NCST spherical tokamak L-mode confinement time scaling."""
    return (
        0.11
        * safe_pow(cur_plasma_ma, 0.33)
        * b_plasma_toroidal_on_axis**1.03
        * p_plasma_loss_mw ** (-0.07)
        * nd_plasma_electron_line_19 ** (-0.01)
    )


def paz_soldan_nt_confinement_time(
    cur_plasma_ma,
    b_plasma_toroidal_on_axis,
    p_plasma_loss_mw,
    nd_plasma_electron_line_19,
):
    """Paz-Soldan negative-triangularity confinement time scaling. Not reachable through
    calculate_confinement_time: its enum value is shared with NCST, which matches first, as
    upstream.
    """
    return (
        0.0821
        * cur_plasma_ma**1.02
        * safe_pow(b_plasma_toroidal_on_axis, 0.11)
        * safe_pow(nd_plasma_electron_line_19, 0.51)
        * p_plasma_loss_mw ** (-0.91)
    )


def calculate_double_and_triple_product(
    nd_plasma_electrons_vol_avg, temp_plasma_electrons_vol_avg_kev, t_energy_confinement
):
    """Double product n tau_E and triple product n T tau_E. Returns (ntau, nTtau)."""
    ntau = t_energy_confinement * nd_plasma_electrons_vol_avg
    n_t_tau = ntau * temp_plasma_electrons_vol_avg_kev
    return ntau, n_t_tau


def _plasma_heating_mw(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw, p_plasma_ohmic_mw):
    return f_p_alpha_plasma_deposited * p_alpha_total_mw + p_non_alpha_charged_mw + p_plasma_ohmic_mw


def plasma_power_loss_mw_ignited_full_radiation(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw,
                                                p_plasma_ohmic_mw, pden_plasma_rad_mw, vol_plasma):
    """Power loss crossing the separatrix, ignited, less all radiation (MW)."""
    heating = _plasma_heating_mw(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw, p_plasma_ohmic_mw)
    return jnp.maximum(heating - pden_plasma_rad_mw * vol_plasma, 1.0e-3)


def plasma_power_loss_mw_ignited_core_radiation(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw,
                                                p_plasma_ohmic_mw, pden_plasma_core_rad_mw, vol_plasma):
    """Power loss crossing the separatrix, ignited, less core radiation (MW)."""
    heating = _plasma_heating_mw(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw, p_plasma_ohmic_mw)
    return jnp.maximum(heating - pden_plasma_core_rad_mw * vol_plasma, 1.0e-3)


def plasma_power_loss_mw_ignited_no_radiation(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw,
                                              p_plasma_ohmic_mw):
    """Power loss crossing the separatrix, ignited, radiation not subtracted (MW)."""
    heating = _plasma_heating_mw(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw, p_plasma_ohmic_mw)
    return jnp.maximum(heating, 1.0e-3)


def plasma_power_loss_mw_full_radiation(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw,
                                        p_plasma_ohmic_mw, p_hcd_injected_total_mw, pden_plasma_rad_mw, vol_plasma):
    """Power loss crossing the separatrix, not ignited, less all radiation (MW)."""
    heating = _plasma_heating_mw(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw, p_plasma_ohmic_mw)
    return jnp.maximum(heating + p_hcd_injected_total_mw - pden_plasma_rad_mw * vol_plasma, 1.0e-3)


def plasma_power_loss_mw_core_radiation(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw,
                                        p_plasma_ohmic_mw, p_hcd_injected_total_mw, pden_plasma_core_rad_mw, vol_plasma):
    """Power loss crossing the separatrix, not ignited, less core radiation (MW)."""
    heating = _plasma_heating_mw(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw, p_plasma_ohmic_mw)
    return jnp.maximum(heating + p_hcd_injected_total_mw - pden_plasma_core_rad_mw * vol_plasma, 1.0e-3)


def plasma_power_loss_mw_no_radiation(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw,
                                      p_plasma_ohmic_mw, p_hcd_injected_total_mw):
    """Power loss crossing the separatrix, not ignited, radiation not subtracted (MW)."""
    heating = _plasma_heating_mw(f_p_alpha_plasma_deposited, p_alpha_total_mw, p_non_alpha_charged_mw, p_plasma_ohmic_mw)
    return jnp.maximum(heating + p_hcd_injected_total_mw, 1.0e-3)


def hstar_full_radiation(hfact, p_plasma_loss_mw, pden_plasma_rad_mw, vol_plasma):
    """Radiation-corrected H factor, degraded by all radiation."""
    return hfact * safe_pow(p_plasma_loss_mw / (p_plasma_loss_mw + pden_plasma_rad_mw * vol_plasma), 0.31)


def hstar_core_radiation(hfact, p_plasma_loss_mw, pden_plasma_sync_mw, p_plasma_inner_rad_mw, vol_plasma):
    """Radiation-corrected H factor, degraded by synchrotron and inner radiation."""
    return hfact * safe_pow(
        p_plasma_loss_mw / (p_plasma_loss_mw + pden_plasma_sync_mw * vol_plasma + p_plasma_inner_rad_mw), 0.31
    )


def hstar_no_radiation(hfact):
    """Radiation-corrected H factor with radiation not subtracted: hfact."""
    return hfact


def confinement_from_scaling(t_electron_confinement, hfact, p_plasma_loss_mw, eden_plasma_ions_thermal_vol_avg,
                             eden_plasma_electrons_thermal_vol_avg, e_plasma_beta):
    """Energy confinement times and transport losses downstream of the chosen scaling law, for any law."""
    t_electron_energy_confinement = hfact * t_electron_confinement
    t_ion_energy_confinement      = t_electron_energy_confinement

    pden_ion_transport_loss_mw      = (eden_plasma_ions_thermal_vol_avg / t_ion_energy_confinement) / 1e6
    pden_electron_transport_loss_mw = (eden_plasma_electrons_thermal_vol_avg / t_electron_energy_confinement) / 1e6

    ratio = eden_plasma_ions_thermal_vol_avg / eden_plasma_electrons_thermal_vol_avg
    t_energy_confinement = (ratio + 1.0) / (ratio / t_ion_energy_confinement + 1.0 / t_electron_energy_confinement)

    t_energy_confinement_beta = (e_plasma_beta / 1e6) / p_plasma_loss_mw

    return (
        pden_electron_transport_loss_mw,
        pden_ion_transport_loss_mw,
        t_electron_energy_confinement,
        t_ion_energy_confinement,
        t_energy_confinement,
        t_energy_confinement_beta,
    )


def confinement_scaling_inputs(nd_plasma_electron_line, plasma_current):
    """Unit conversions for the scaling laws: line density in 1e19 m^-3, current in MA."""
    return nd_plasma_electron_line * 1.0e-19, plasma_current / 1.0e6
