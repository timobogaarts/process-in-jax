"""Wall-clock time of a call, jax results waited for."""

import statistics
import time

import jax


def timed(fn, *args, **kwargs):
    """`(result, seconds)` of `fn(*args, **kwargs)`, the result's arrays ready."""
    began = time.perf_counter()
    result = jax.block_until_ready(fn(*args, **kwargs))
    return result, time.perf_counter() - began


def median(fn, repeats) -> float:
    """The median in seconds of `repeats` calls of `fn()`."""
    return statistics.median(timed(fn)[1] for _ in range(repeats))
