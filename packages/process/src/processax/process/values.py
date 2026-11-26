"""One way to make the values a machine runs on, which a study does not require: any pytree holding a value at each boundary input will do.

`defaults()` is PROCESS's defaults and the atomic data as a tree, `stated` writes a machine's own over a tree it is given. Nothing else is merged:
a value at a place the tree does not have is refused, and a place without a value stays `None`, which cottax refuses if the graph reads it.
A machine states each value once: a place given in both the JSON and `inputs`, or a key repeated in one JSON object, is refused rather than resolved.
Written from JSON or Python, a value needs the type a run takes: an integer a Python `int` and an integer table nested tuples of them (static under
jit: it may size or index an array), a number an array (traced), a `dict` a sub-area of them, anything else (a table of the machine) as it is.
"""

import json
import pickle

import cottax.assemblies.jax as cx
import jax
import numpy as np
from cottax.pytree import read_at, write_at
from jax.tree_util import GetAttrKey

from processax.data import path as data_path
from processax.schema import Namespace


def defaults() -> Namespace:
    """`state.<area>.<field>` of `processax.data` `process_defaults.pkl` (written by `tools/defaults.py`)."""
    return pickle.loads(data_path("process_defaults.pkl").read_bytes())


def typed(value):
    """`value` in the type a run takes."""
    if isinstance(value, dict):
        return Namespace(**{name: typed(v) for name, v in value.items()})
    if isinstance(value, int | np.integer) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, jax.Array):
        return value
    try:
        array = np.asarray(value)
    except ValueError:  # a ragged table: not a number
        return value
    if array.dtype.kind in "iu":
        return _nested(array.tolist())
    return array if array.dtype.kind in "bfc" else value


def _nested(x):
    return tuple(map(_nested, x)) if isinstance(x, list) else x


def _once(pairs):
    """`dict(pairs)` of a JSON object, refusing a key it repeats."""
    if twice := sorted({k for k, _ in pairs if [j for j, _ in pairs].count(k) > 1}):
        raise ValueError(f"a key repeated in one JSON object: {twice}")
    return dict(pairs)


def overrides(path, inputs=None) -> dict:
    """`{segments: value}` of the JSON file `path` (`{area: {field: value}}`) and `inputs` (`{place: value}`, for a value JSON does not spell).
    A place given in both is refused."""
    read = {(GetAttrKey(area), GetAttrKey(name)): v for area, fields in json.loads(path.read_text(), object_pairs_hook=_once).items() for name, v in fields.items()}
    given = {cx.absolute.place(place).segments: value for place, value in (inputs or {}).items()}
    if twice := sorted("".join(f".{key.name}" for key in at) for at in read.keys() & given.keys()):
        raise ValueError(f"a value given in both {path.name} and the inputs: {twice}")
    return read | given


def stated(base, path, inputs=None):
    """`base` with the values of `overrides(path, inputs)` written over it. An array `base` holds as a tuple of scalars (a place per element) is
    stated as a list."""
    return write_at(base, {at: _as_held(read_at(base, at), value) for at, value in overrides(path, inputs).items()})


def _as_held(held, value):
    if isinstance(held, tuple) and isinstance(value, list) and all(hasattr(x, "dtype") for x in held):
        return tuple(np.asarray(v, dtype=float) for v in value)
    return typed(value)


def scales(path) -> Namespace:
    """`scales.<area>.<field>` of the JSON file `path` (`{area: {field: scale}}`, as `tools/scales.py` writes it), each an array."""
    return Namespace(**{area: Namespace(**{name: np.asarray(scale, dtype=float) for name, scale in fields.items()}) for area, fields in json.loads(path.read_text()).items()})
