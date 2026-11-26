"""Write `processax.data` `process_defaults.pkl` from what can be read: `process_defaults.json` (PROCESS's defaults, and `null` at a place with none) and
the atomic tables. Run it when either changes; a test checks that the file is current.

    .venv/bin/python tools/defaults.py
"""

import json
import pickle

import numpy as np
from processax.data import path as data_path
from processax.process.models.physics.impurity_radiation import M_IMPURITY_AMU_ARRAY
from processax.process.values import typed
from processax.schema import Namespace

ELEMENTS = {("impurity_radiation", "f_nd_impurity_electron_array"), ("physics", "nd_plasma_electron_max_array")}
"""The arrays held as a tuple of scalars: `V.<area>.<field>[i]` is a place of its own, written by a node or a design variable."""


def _default(v):
    """A `{"full": v, "shape": s}` as its array, any other object as a sub-area of them."""
    if not isinstance(v, dict):
        return v
    return np.full(v["shape"], v["full"]) if "full" in v else {name: _default(x) for name, x in v.items()}


def _data_sets() -> dict:
    """`{(area, field): value}` of the values the models read but do not compute (`processax.data` `README.md`): the atomic data of the impurity species."""
    tables = np.load(data_path("atomic/impurity_tables.npz"))
    species = tables["pden_impurity_lz_nd_temp"].shape[0]
    return {
        ("impurity_radiation", "temp_impurity_keV_array"):          np.broadcast_to(tables["temp_impurity_keV"], (species, tables["temp_impurity_keV"].size)).copy(),
        ("impurity_radiation", "pden_impurity_lz_nd_temp_array"):   tables["pden_impurity_lz_nd_temp"],
        ("impurity_radiation", "impurity_arr_zav"):                 tables["impurity_arr_zav"],
        ("impurity_radiation", "m_impurity_amu_array"):             np.asarray(M_IMPURITY_AMU_ARRAY, dtype=float),
    }


def defaults() -> Namespace:
    table  = json.loads(data_path("process_defaults.json").read_text())
    values = _data_sets() | {(area, name): _default(v) for area, fields in table.items() for name, v in fields.items()}
    areas: dict[str, dict] = {}
    for (area, name), value in values.items():
        areas.setdefault(area, {})[name] = tuple(np.asarray(v, dtype=float) for v in value) if (area, name) in ELEMENTS else typed(value)
    return Namespace(**{area: Namespace(**fields) for area, fields in areas.items()})


if __name__ == "__main__":
    data_path("process_defaults.pkl").write_bytes(pickle.dumps(defaults()))
