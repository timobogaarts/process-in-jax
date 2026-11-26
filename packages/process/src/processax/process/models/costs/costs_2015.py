"""Pure cost functions from costs_2015.py: the building and land items only."""

import jax.numpy as jnp
from processax.process.models.safe_math import safe_pow


def calculate_building_costs(
    cost_factor_buildings,
    light_build_cost_per_vol,
    tok_build_cost_per_vol,
    r_cryostat_inboard,
    z_cryostat_half_inside,
    pwpnb,
    helpow,
    r_pf_coil_outer_max,
    c_tf_total,
    n_tf_coils,
    e_tf_magnetic_stored_total_gj,
    p_plant_primary_heat_mw,
    p_plant_secondary_heat_mw,
):
    """Cost of all buildings ($), items 0 to 8 of the shared cost array; item 8 is the total.

    Fixed length and branch-free. The item labels are reporting only and are not computed.

    Parameters
    ----------
    pwpnb :
        Neutral beam wall-plug power (MW).
    helpow :
        Cryoplant heat load at about 4.5 K (W).
    e_tf_magnetic_stored_total_gj :
        Total TF coil stored magnetic energy (GJ).
    p_plant_primary_heat_mw, p_plant_secondary_heat_mw :
        Heat removed from the core (MW).
    """
    f = cost_factor_buildings * jnp.ones(9)

    s_cref = jnp.zeros(9)
    s_cref = s_cref.at[0].set(129000.0e0 * light_build_cost_per_vol)
    s_cref = s_cref.at[1].set(1100000.0e0 * tok_build_cost_per_vol)
    s_cref = s_cref.at[2].set(28000.0e0 * light_build_cost_per_vol)
    s_cref = s_cref.at[3].set(130000.0e0 * light_build_cost_per_vol)
    s_cref = s_cref.at[4].set(190000.0e0 * light_build_cost_per_vol)
    s_cref = s_cref.at[5].set(110000.0e0 * light_build_cost_per_vol)
    s_cref = s_cref.at[6].set(35000.0e0 * light_build_cost_per_vol)
    s_cref = s_cref.at[7].set(51000.0e0 * light_build_cost_per_vol)

    s_k = jnp.zeros(9)
    s_k = s_k.at[1].set(
        (jnp.pi * r_cryostat_inboard**2) * 2.0e0 * z_cryostat_half_inside
    )
    s_k = s_k.at[2].set(pwpnb)
    s_k = s_k.at[3].set(helpow / 1.0e3)
    s_k = s_k.at[4].set(r_pf_coil_outer_max**2)
    s_k = s_k.at[5].set((c_tf_total / n_tf_coils) / 1.0e6)
    s_k = s_k.at[6].set(e_tf_magnetic_stored_total_gj)
    s_k = s_k.at[7].set(p_plant_primary_heat_mw + p_plant_secondary_heat_mw)

    s_kref = jnp.zeros(9)
    s_kref = s_kref.at[1].set(18712.0e0)
    s_kref = s_kref.at[2].set(120.0e0)
    s_kref = s_kref.at[3].set(61.0e0)
    s_kref = s_kref.at[4].set(12.4e0**2)
    s_kref = s_kref.at[5].set(9.1e0)
    s_kref = s_kref.at[6].set(41.0e0)
    s_kref = s_kref.at[7].set(880.0e0)

    safe_kref = jnp.where(s_kref == 0.0, 1.0, s_kref)  # noqa: RUF069
    ratio = jnp.where(s_kref == 0.0, 1.0, s_k / safe_kref)  # noqa: RUF069
    s_cost = jnp.where(
        (jnp.arange(9) == 0) | (jnp.arange(9) == 8),
        f * s_cref,
        f * s_cref * ratio,
    )
    s_cost = s_cost.at[8].set(jnp.sum(s_cost[:8]))

    return f, s_cref, s_k, s_kref, s_cost


def calculate_land_costs(
    cost_factor_land,
    r_cryostat_inboard,
    costexp,
    dh_tf_inner_bore,
    dr_tf_inner_bore,
    dr_tf_inboard,
):
    """Cost of land ($), items 9 to 12 of the shared cost array. Fixed length and branch-free.

    Item 12 is the total slot and is unused here.
    """
    iter_total_land_area = 180.0e0
    iter_key_buildings_land_area = 42.0e0
    iter_buffer_land_area = iter_total_land_area - iter_key_buildings_land_area

    f = cost_factor_land * jnp.ones(4)

    area_cryostat = jnp.pi * r_cryostat_inboard**2

    s_cref = jnp.array([
        318000.0e0,  # 9: land purchasing, $/hectare
        214.0e6,  # 10: land improvement
        150.0e6,  # 11: road improvements
        0.0e0,  # 12: total, unused
    ])
    s_k = jnp.array([
        area_cryostat,
        area_cryostat,
        jnp.maximum(dh_tf_inner_bore, dr_tf_inner_bore) + 2.0e0 * dr_tf_inboard,
        0.0e0,
    ])
    s_kref = jnp.array([638.0e0, 638.0e0, 14.0e0, 0.0e0])

    s_cost_9 = (
        f[0]
        * s_cref[0]
        * (
            iter_key_buildings_land_area * safe_pow(s_k[0] / s_kref[0], costexp)
            + iter_buffer_land_area
        )
    )
    s_cost_10 = f[1] * safe_pow(s_k[1] / s_kref[1], costexp) * s_cref[1]
    s_cost_11 = f[2] * s_cref[2] * (s_k[2] / s_kref[2]) ** costexp
    s_cost_12 = (
        s_cost_9 + s_cost_10 + s_cost_11
    )

    s_cost = jnp.stack([s_cost_9, s_cost_10, s_cost_11, s_cost_12])

    return f, s_cref, s_k, s_kref, s_cost
