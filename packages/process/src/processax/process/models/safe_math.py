"""Power and square-root functions with a finite derivative at zero; values are identical to `x ** p` and `jnp.sqrt(x)`.

Negative bases still give `nan`, as the unguarded expressions do.
"""

import jax.numpy as jnp
import numpy as np
from jax import lax

__all__ = ["safe_pow", "safe_sqrt"]


def _zero_to_the(like, p):
    """`0.0 ** p`, shaped and typed like `like`. Folded to a constant when `p` is concrete."""
    try:
        exponent = float(p)
    except (TypeError, ValueError):  # a tracer: no constant to fold to
        return jnp.zeros_like(like) ** p
    with np.errstate(divide="ignore", invalid="ignore"):
        return lax.full_like(like, np.power(np.float64(0.0), np.float64(exponent)))


def safe_pow(x, p):
    """`x ** p` with a finite derivative at `x == 0`, where the value is `0.0 ** p` and the derivative is `0`."""
    x = jnp.asarray(x)
    at_zero = x == 0.0
    powered = lax.select(at_zero, lax.full_like(x, 1.0), x) ** p
    return lax.select(at_zero, _zero_to_the(powered, p), powered)


def safe_sqrt(x):
    """`jnp.sqrt(x)` with a finite derivative at `x == 0`, where the value is `0` and the derivative is `0`."""
    x = jnp.asarray(x)
    at_zero = x == 0.0
    rooted = jnp.sqrt(lax.select(at_zero, lax.full_like(x, 1.0), x))
    return lax.select(at_zero, lax.full_like(rooted, 0.0), rooted)
