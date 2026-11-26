"""The comparison semantics of the reference-data suite, shared by the recorder and the tests.

This is the old live-upstream harness (`functional_process/tests/_harness`) reduced to what
needs no upstream: output flattening, the tolerance/declared-deviation comparison, the
finite-difference scheme with its error bar, and the lossless JSON encoding of sample
inputs. It imports nothing from PROCESS.
"""

import enum
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

REFERENCE_DIR = pathlib.Path(__file__).parent / "reference"

PROCESS_EPSFCN            = 1.0e-3
REFERENCE_EVALUATION_ULPS = 64.0
_MACHINE_EPS              = float(np.finfo(np.float64).eps)


# ---- output flattening ---------------------------------------------------------------


def as_array(value):
    """A scalar, array or tuple return as a flat 1-D float64 array."""
    return np.concatenate([
        np.ravel(np.asarray(leaf, dtype=float)) for leaf in jax.tree.leaves(value)
    ])


def as_traced_array(value):
    """`as_array`'s traced twin: the same leaf order, in `jnp` so `jacfwd` sees through."""
    return jnp.concatenate([
        jnp.ravel(jnp.asarray(leaf, dtype=float)) for leaf in jax.tree.leaves(value)
    ])


# ---- tolerances ----------------------------------------------------------------------


def mismatches(actual, expected, rtol, atol):
    """Indices where `actual` and `expected` disagree: `|a-e| <= atol + rtol*|e|`.

    NaN never compares equal, except that NaN against NaN agrees (the old semantics).
    """
    actual = np.atleast_1d(np.asarray(actual, dtype=float))
    expected = np.atleast_1d(np.asarray(expected, dtype=float))
    out = []
    for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
        allowed = atol + rtol * abs(e)
        error = abs(a - e)
        if np.isnan(a) != np.isnan(e) or (not np.isnan(a) and not (error <= allowed)):
            out.append((i, a, e, error, allowed))
    return tuple(out)


def check_values(actual_value, sample, tolerance):
    """Failure messages for one sample's port output against its recorded one.

    Recorded domain error: the port must be non-finite somewhere. Otherwise: same flat
    size, within the contract's effective tolerance, and entirely finite.
    """
    actual = as_array(actual_value)
    if sample["domain_error"] is not None:
        if np.all(np.isfinite(actual)):
            return [
                f"upstream rejects this point ({sample['domain_error']}) but the port "
                f"returned finite {actual}"
            ]
        return []
    expected = np.asarray(sample["expected"], dtype=float)
    if actual.shape != expected.shape:
        return [f"output size mismatch: port {actual.size}, recorded {expected.size}"]
    bad = mismatches(actual, expected, tolerance["rtol"], tolerance["atol"])
    failures = [
        f"output[{i}]: port={a!r} recorded={e!r} |diff|={err:g} allowed={allowed:g}"
        for i, a, e, err, allowed in bad
    ]
    if not np.all(np.isfinite(actual)):
        failures.append(f"non-finite output: {actual}")
    return failures


# ---- finite difference (PROCESS's scheme) --------------------------------------------


class ZeroPerturbationError(ValueError):
    """PROCESS's relative perturbation degenerates at `x == 0`."""


def central_difference(fn, x, epsfcn=PROCESS_EPSFCN):
    """Differentiate `fn` at `x` as `Evaluators.fcnvmc2` does."""
    x = float(x)
    if x == 0.0:  # noqa: RUF069
        raise ZeroPerturbationError("relative perturbation degenerates at x == 0")
    x_for = x * (1.0 + epsfcn)
    x_bac = x * (1.0 - epsfcn)
    f_for = np.atleast_1d(np.asarray(fn(x_for), dtype=float))
    f_bac = np.atleast_1d(np.asarray(fn(x_bac), dtype=float))
    return (f_for - f_bac) / (x_for - x_bac)


def fd_gradient_with_error(fn, x, epsfcn=PROCESS_EPSFCN):
    """The derivative at `x` alongside an estimate of its own error."""
    d_h = central_difference(fn, x, epsfcn)
    d_half = central_difference(fn, x, epsfcn / 2.0)
    truncation = (4.0 / 3.0) * np.abs(d_h - d_half)
    f_x = np.atleast_1d(np.asarray(fn(float(x)), dtype=float))
    roundoff = (
        REFERENCE_EVALUATION_ULPS * _MACHINE_EPS * np.abs(f_x) / (epsfcn * abs(float(x)))
    )
    return d_h, truncation + roundoff


def component_label(name, shape, index):
    """`rho` for a scalar argument, `kt[1, 7]` for an array one."""
    if shape == ():
        return name
    return f"{name}[{', '.join(str(i) for i in np.unravel_index(index, shape))}]"


def diff_argnames(kwargs, static_argnames):
    """Arguments to differentiate with respect to."""
    return tuple(k for k in kwargs if k not in static_argnames)


def jacobians(fn, kwargs, static_argnames, names=None):
    """`jacfwd` of `fn` with respect to every differentiable argument at once."""
    names = diff_argnames(kwargs, static_argnames) if names is None else tuple(names)
    if not names:
        return {}
    shapes = {name: np.shape(kwargs[name]) for name in names}

    def f(*flats):
        call = dict(kwargs)
        for name, flat in zip(names, flats, strict=True):
            call[name] = flat.reshape(shapes[name])
        return as_traced_array(fn(**call))

    flats = tuple(
        jnp.asarray(np.asarray(kwargs[name], dtype=float).ravel()) for name in names
    )
    jacs = jax.jacfwd(f, argnums=tuple(range(len(names))))(*flats)
    return {name: np.asarray(j, dtype=float) for name, j in zip(names, jacs, strict=True)}


def evaluate_along(fn, kwargs, name, component):
    """`fn` as a function of one flat component of one argument."""
    shape = np.shape(kwargs[name])
    held = np.asarray(kwargs[name], dtype=float).ravel()

    def along(value):
        perturbed = held.copy()
        perturbed[component] = value
        call = dict(kwargs)
        call[name] = perturbed.reshape(shape) if shape else float(perturbed[0])
        return as_array(fn(**call))

    return along


def jitted(fn, kwargs, static_argnames):
    """`fn` compiled with the non-static arguments traced and the static ones closed over,
    for the many evaluations of a finite difference. Falls back to `fn` if it cannot be
    traced.
    """
    static = {k: v for k, v in kwargs.items() if k in static_argnames}
    compiled = jax.jit(lambda **dyn: fn(**dyn, **static))

    def call(**call_kwargs):
        dyn = {k: v for k, v in call_kwargs.items() if k not in static_argnames}
        try:
            return compiled(**dyn)
        except Exception:  # noqa: BLE001
            return fn(**call_kwargs)

    return call


def gradient_failures(
    ad_fn, fd_fn, kwargs, static_argnames, epsfcn, safety, floor, source="finite difference",
    names=None,
):
    """Failure messages comparing `jacfwd` of `ad_fn` with the FD of `fd_fn`.

    Non-finite autodiff gradients are failures too. The tolerance per entry is
    `safety * (FD error bar) + floor * max|FD column|`, exactly the old suite's.
    """
    names = diff_argnames(kwargs, static_argnames) if names is None else tuple(names)
    jac = jacobians(ad_fn, kwargs, static_argnames, names)
    if fd_fn is ad_fn:
        fd_fn = jitted(fd_fn, kwargs, static_argnames)
    failures = []
    for name, j in jac.items():
        if not np.all(np.isfinite(j)):
            failures.append(
                f"non-finite d(output)/d({name}) = {j} at a point where the value is finite"
            )
    for name in names:
        argument = np.asarray(kwargs[name], dtype=float)
        for component, x in enumerate(argument.ravel()):
            try:
                reference, error_bar = fd_gradient_with_error(
                    evaluate_along(fd_fn, kwargs, name, component), x, epsfcn
                )
            except ZeroPerturbationError:
                continue
            label = component_label(name, argument.shape, component)
            fl = floor * float(np.max(np.abs(reference)))
            allowed = safety * error_bar + fl
            for i, (got, want, tol) in enumerate(
                zip(jac[name][:, component], reference, allowed, strict=True)
            ):
                if not abs(got - want) <= tol:
                    failures.append(
                        f"d(output[{i}])/d({label}): jacfwd={got!r} {source}={want!r} "
                        f"|diff|={abs(got - want):g} allowed={tol:g} (fd error bar "
                        f"{error_bar[i]:g} x safety {safety:g}, floor {fl:g})"
                    )
    return failures


# ---- lossless JSON of sample inputs --------------------------------------------------


def encode(value):
    """A sample value as JSON-able data, losslessly. Raises `TypeError` otherwise."""
    if isinstance(value, enum.IntEnum):
        # upstream's switch enums are IntEnums; the port takes the plain integer
        return int(value)
    if isinstance(value, np.ndarray):
        return {"~a": value.ravel().tolist(), "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return {"~np": value.item(), "dtype": str(value.dtype)}
    if isinstance(value, tuple):
        return {"~tuple": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("dict with non-str keys does not round-trip")
        return {"~dict": {k: encode(v) for k, v in value.items()}}
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    raise TypeError(f"sample value of type {type(value).__name__} does not round-trip")


def decode(value):
    """The inverse of `encode`."""
    if isinstance(value, dict):
        if "~a" in value:
            return np.array(value["~a"], dtype=np.dtype(value["dtype"])).reshape(value["shape"])
        if "~np" in value:
            return np.dtype(value["dtype"]).type(value["~np"])
        if "~tuple" in value:
            return tuple(decode(v) for v in value["~tuple"])
        if "~dict" in value:
            return {k: decode(v) for k, v in value["~dict"].items()}
        raise ValueError(f"unknown encoded value {value!r}")
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def same(a, b):
    """Exact equality of two sample values (NaN equal to NaN, type-sensitive; an IntEnum
    is its integer)."""
    a = int(a) if isinstance(a, enum.IntEnum) else a
    b = int(b) if isinstance(b, enum.IntEnum) else b
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (
            isinstance(a, np.ndarray)
            and isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
        )
    if isinstance(a, (tuple, list)):
        return (
            type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float):
        return isinstance(b, float) and (a == b or (a != a and b != b))
    return type(a) is type(b) and a == b


def load_area(path):
    """One `reference/<area>.json` file as a dict."""
    return json.loads(pathlib.Path(path).read_text())
