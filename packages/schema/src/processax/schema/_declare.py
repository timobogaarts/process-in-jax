"""Declaration helpers for the schema: `built`, `operated`, `assumed`, `limit` and `count` build dataclass fields carrying metadata, `area` makes a frozen
JAX-pytree dataclass of a class, `check` verifies an instance against its jaxtyping annotations on demand."""
from __future__ import annotations

import dataclasses
import typing

import jax
from jaxtyping import Array, Float

Scalar = Float[Array, "*batch"]


def _field(*, unit: str | None, doc: str, kind: str, static: bool):
    """A field with no value until one is given (`None`): the schema says what a quantity is, a data set says its value."""
    return dataclasses.field(default=None, metadata={"unit": unit, "doc": doc, "kind": kind, "static": static})


def built(*, unit: str, doc: str):
    """A quantity fixed once the machine exists. `unit` is a pint string of `processax.schema.units`; "1" is dimensionless."""
    return _field(unit=unit, doc=doc, kind="built", static=False)


def operated(*, unit: str, doc: str):
    """A quantity that may differ per operating point."""
    return _field(unit=unit, doc=doc, kind="operated", static=False)


def assumed(*, unit: str, doc: str):
    """An economic or external assumption."""
    return _field(unit=unit, doc=doc, kind="assumed", static=False)


def limit(*, unit: str, doc: str):
    """A requirement the design is held to: a maximum or minimum allowed value, an allowable stress, a required margin."""
    return _field(unit=unit, doc=doc, kind="limit", static=False)


def count(*, doc: str):
    """A static integer (a compile key, not a pytree leaf): a number of things the machine is built with."""
    return _field(unit=None, doc=doc, kind="built", static=True)


def area(cls):
    """Frozen keyword-only dataclass registered as a pytree: non-static fields are data, static fields are metadata.
    No runtime type check at construction (JAX rebuilds pytrees with placeholder leaves); see `check`."""
    cls = dataclasses.dataclass(frozen=True, kw_only=True)(cls)
    fields = dataclasses.fields(cls)
    jax.tree_util.register_dataclass(
        cls,
        data_fields=[f.name for f in fields if not f.metadata.get("static")],
        meta_fields=[f.name for f in fields if f.metadata.get("static")],
    )
    return cls


def _is_array_annotation(annotation) -> bool:
    return hasattr(annotation, "dtype") and hasattr(annotation, "dim_str")


def check(obj, *, _path: str = "") -> None:
    """Check an area or a Plant against its jaxtyping annotations, with one shared memo so `*batch` agrees across all
    checked fields. Fields that are None are skipped. Python floats/ints are accepted and skipped (they broadcast against any batch shape).
    Raises TypeError naming the field."""
    import jaxtyping

    with jaxtyping.jaxtyped("context"):
        _check(obj, _path or type(obj).__name__)


def _check(obj, path: str) -> None:
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        where = f"{path}.{f.name}"
        if value is None:
            continue
        if "kind" not in f.metadata:            # an area of a Plant
            _check(value, where)
        elif f.metadata.get("static"):
            if not isinstance(value, typing.get_origin(f.type) or f.type):
                raise TypeError(f"{where}: expected {f.type}, got {type(value).__name__}")
        else:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                continue  # a Python number broadcasts against any batch shape; it constrains nothing
            if not isinstance(value, f.type):
                shape = getattr(value, "shape", None)
                raise TypeError(f"{where}: expected {f.type}, got {type(value).__name__} with shape {shape}")
