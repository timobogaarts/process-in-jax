"""Resolves a parameter name to its place: `.<area>.<field>`, or `.<area>.<sub-area>.<field>` for a quantity of a sub-area (a
schema field holding an area, as `Plant` holds the areas). A parameter is read in the area it is named in if PROCESS keeps it there (or has no such field),
else in the one home `processax.schema` (plus `EXTRA_HOMES`) has it in; a name with several homes is read where `PORT_PLACES` says.
`reads=` covers the rest: a renamed read, or a quantity read at a place other than the one its name resolves to.
"""

import dataclasses
import difflib
from collections.abc import Iterable

from cottax.assemblies.jax import Shipped, absolute
from cottax.consumers.surface.interface import Locator
from cottax.core.frozen import choice
from cottax.pytree.consumers.surface import PytreeLocator
from cottax.pytree import VarPath
from jax.tree_util import GetAttrKey

from processax.schema import AREAS as SCHEMA

AREAS = (*(name for name, _ in SCHEMA), "numerics")  # `numerics` holds the figure of merit, which is no quantity of PROCESS's schema
_HOMES: dict[str, list[tuple[str, ...]]] = {}


def _gather(home: tuple[str, ...], cls) -> None:
    """Each quantity of `cls` at `home`; a sub-area's (a field without a quantity's `kind`) at `home` and that field."""
    for field in dataclasses.fields(cls):
        if "kind" not in field.metadata:
            _gather((*home, field.name), field.default_factory)
        else:
            _HOMES.setdefault(field.name, []).append(home)


for _area, _cls in SCHEMA:
    _gather((_area,), _cls)

EXTRA_HOMES = {
    "b_crit_upper_nbti": "tfcoil",
    "b_cs_limit_max": "pf_coil",
    "bcritsc": "tfcoil",
    "beta_poloidal_eps": "physics",
    "beta_poloidal_eps_max": "physics",
    "c_tf_turn_max": "tfcoil",
    "coilcurrent": "stellarator",
    "copperaoh_m2": "rebco",
    "copperaoh_m2_max": "rebco",
    "cplife_input": "costs",
    "dx_tf_wp_conductor_max": "tfcoil",
    "eta_cd_norm_hcd_primary": "current_drive",
    "f_p_beam_shine_through": "current_drive",
    "f_r_conducting_wall": "physics",
    "f_t_plant_available_min": "costs",
    "fhts": "tfcoil",
    "flu_tf_neutron_fast_peak": "fwbs",
    "fzactual": "reinke",
    "fzmin": "reinke",
    "impurity_arr_zav": "impurity_radiation",
    "j_crit_str_0_cs": "pf_coil",
    "j_crit_str_0_pf": "pf_coil",
    "j_crit_str_0_tf": "tfcoil",
    "m_impurity_amu_array": "impurity_radiation",
    "m_tf_bus": "tfcoil",
    "maxpoloidalpower": "pf_power",
    "n_beam_decay_lengths_core": "current_drive",
    "n_beam_decay_lengths_core_required": "current_drive",
    "n_iter_vacuum_pumps": "vacuum",
    "nd_beam_ions_out": "physics",
    "p_cp_coolant_pump_elec": "tfcoil",
    "p_cp_resistive_mw": "tfcoil",
    "p_cryo_plant_electric_max_mw": "heat_transport",
    "p_tf_leg_resistive_mw": "tfcoil",
    "pden_impurity_core_rad_total_mw": "impurity_radiation",
    "pden_impurity_rad_total_mw": "impurity_radiation",
    "powerht_constraint": "stellarator",
    "powerscaling_constraint": "stellarator",
    "ptfnucpm3": "fwbs",
    "q95_min": "physics",
    "radius_beam_tangency": "current_drive",
    "radius_beam_tangency_max": "current_drive",
    "radius_plasma_profile_norm": "physics",
    "rinboard": "build",
    "rminor_min": "build",
    "str_wp_max": "tfcoil",
    "t_crit_nbti": "tfcoil",
    "t_turn_tf_max": "tfcoil",
    "tcpav2": "tfcoil",
    "tcritsc": "tfcoil",
    "temp_blkt_coolant_out": "fwbs",
    "temp_cp_average": "tfcoil",
    "temp_cp_max": "tfcoil",
    "temp_cp_peak": "tfcoil",
    "temp_croco_quench": "tfcoil",
    "temp_croco_quench_max": "tfcoil",
    "temp_fw_max": "fwbs",
    "temp_fw_peak": "fwbs",
    "temp_impurity_keV_array": "impurity_radiation",
    "tf_coppera_m2_max": "superconducting_tfcoil",
    "topology": "pf_coil",
    "vs_cs_pf_total_ramp": "pf_coil",
    "wp_width_r_min": "stellarator",
}  # names the graphs read that the schema does not declare where PROCESS keeps them


def homes_of(x: str) -> tuple[tuple[str, ...], ...]:
    """The homes of the field `x`, each the attribute path that holds it (an area, or an area and its sub-area): none if the
    schema has no such field."""
    if x in EXTRA_HOMES:
        return ((EXTRA_HOMES[x],),)
    return tuple(_HOMES.get(x, ()))


def areas_of(x: str) -> tuple[str, ...]:
    """The areas that hold the field `x`, directly or in a sub-area: none if the schema has no such field."""
    return tuple(home[0] for home in homes_of(x))


def place_of(home: tuple[str, ...], x: str) -> VarPath:
    """`.<home>.<x>`."""
    return VarPath(tuple(GetAttrKey(k) for k in (*home, x)))


CONFIGURATION_TABLE = "stellarator_config"  # its fields are the table's own values, whatever the same name means elsewhere

PORT_PLACES = {
    "a_tf_wp_no_insulation": "superconducting_tfcoil",
    "a_tf_wp_with_insulation": "superconducting_tfcoil",
    "max_force_density": "tfcoil",
    "vol_plasma": "physics",
}  # the place of a name PROCESS keeps in several areas, read from any of them. A superconductor's fields, of which each coil has its
# own, are in no table: which coil is meant is a choice of the reader, so it names the place


@choice(Locator)
class Area(PytreeLocator):
    """One area of the data structure, reading a name where PROCESS keeps it: where
        `PORT_PLACES` says if it has several homes, in this area if PROCESS has it here or has no
        such field (a quantity this graph names), else in the one area PROCESS has it in."""

    area: str

    def place(self, x: str) -> VarPath:
        if x in PORT_PLACES and self.area != CONFIGURATION_TABLE:
            return place_of((PORT_PLACES[x],), x)
        homes = homes_of(x)
        local = [home for home in homes if home[0] == self.area] or [h for h in _HOMES.get(x, ()) if h[0] == self.area]
        if len(local) > 1:
            raise ValueError(f"{x!r} is a field of several sub-areas of {self.area!r} ({local}): name its place")
        here = local[0] if local else None
        if here is None and homes:
            elsewhere = homes[0] if len(homes) == 1 else None
            if elsewhere is None:
                raise ValueError(
                    f"{x!r} is a field of {areas_of(x)}, not of {self.area!r}: name its place"
                )
            return place_of(elsewhere, x)
        return place_of(here or (self.area,), x)


class _Root:
    """The areas of a `DataStructure`, each a `Scope`; an area PROCESS does not have is
    refused, with the closest it does."""

    __slots__ = ("_names",)

    def __init__(self, names):
        object.__setattr__(self, "_names", frozenset(names))

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(
                f"{name!r}: a path is built from ordinary attribute access, not a "
                f"private or dunder name"
            )
        if name not in self._names:
            close = difflib.get_close_matches(name, sorted(self._names), n=3)
            hint = f" Did you mean {', '.join(close)}?" if close else ""
            raise AttributeError(
                f"{name!r} is not an area of this data structure.{hint}"
            )
        return absolute.located(Area(name)).reading(Shipped())

    def __repr__(self):
        return f"<PROCESS data structure: {len(self._names)} areas>"


data = _Root(AREAS)

globals().update({name: getattr(data, name) for name in AREAS})


def written(names: Iterable) -> list[str]:
    """Names as they are written, sorted -- what a message lists.

    A place has no order of its own, so the spelling orders them and every message that
    lists names is deterministic.
    """
    return sorted(name.spelling for name in names)


