"""What `pyvmcon` is handed under a cottax `Scaling`, on a small problem."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import cottax.assemblies.jax as cx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cottax.assemblies.jax import JitGraph, flat
from cottax.consumers.execution import run
from cottax.core import GraphWithValues
from cottax.core.driven import role_slots
from cottax.core.frozen import OrderedMap
from cottax.relational import programme

import processax.vmcon as vmcon

jax.config.update("jax_enable_x64", True)




M = 1.0e6


@flat.function("y1")
def _first(z, y2):
    return M * z + 0.5 * y2


@flat.function("y2")
def _second(y1):
    return 0.5 * y1


@flat.function("f")
def _merit(z, y2, w):
    return (z - 2.0) ** 2 + 0.1 * y2 / M + jnp.sum((w - jnp.array([3.0, 4.0])) ** 2)


@flat.inequality_constraint("g")
def _below(z):
    return z - 1.0


COPY   = flat.place(flat.copy("y2"))
Z      = flat.place("z")
W      = flat.place("w")
SCALES = {Z: jnp.asarray(10.0), COPY: jnp.asarray(M), W: jnp.asarray([2.0, 8.0])}
STARTS = {"z": jnp.asarray(0.5), flat.copy("y2"): jnp.asarray(M), "w": jnp.asarray([1.0, 1.0])}


def driven(driver=None):
    """The IDF of `min f`, `z` in a box and `w` an array left unbounded, driven by VMCON."""
    optimise = flat.optimise(minimise="f", design={"z": (-5.0, 5.0), "w": (None, None)}, subject_to=_below)
    return (
        cx.absolute.declare(_first, _second, _merit, _below, {"OPT": optimise})
        + flat.idf("OPT")
        + cx.Drive(
            (driver or vmcon.VmconDriver(), cx.Picard(), cx.Newton()),
            (cx.ConstrainedMinimisation(steps=True, scaled=True), cx.FixedPointIteration(steps=False), cx.RootFinding(steps=False)),
            cx.absolute.role_places,
        )
    )


def scaling_for(ran):
    """`SCALES`, and the coupling in its copy's scale."""
    ((_, top, _),) = role_slots(ran.graph, cx.Scales)
    (coupling,) = programme(ran.graph[top].condition).equalities
    return cx.Scaling(OrderedMap(SCALES), constraints=OrderedMap({coupling: SCALES[COPY]}))


def values_of(ran, scaling):
    return flat.valued(ran, {cx.Start: STARTS, cx.Scales: {"z": scaling}}).values


def solved(ran, scaling):
    return eqx.filter_jit(lambda graph, values: run(GraphWithValues(JitGraph(graph), values)))(ran.graph, values_of(ran, scaling))


@pytest.fixture
def handed(monkeypatch):
    """What `pyvmcon.solve` is called with, and its problem at its start, on the way to the real solve."""
    seen = {}
    real = vmcon.solve

    def spy(problem, start, lower, upper, **options):
        seen.update(start=np.array(start), lower=np.array(lower), upper=np.array(upper), at_start=problem(start))
        return real(problem, start, lower, upper, **options)

    monkeypatch.setattr(vmcon, "solve", spy)
    return seen


def test_vmcon_is_handed_it_all_scaled_and_answers_in_the_models_own_unknowns(handed):
    ran = driven()
    out = solved(ran, scaling_for(ran))
    assert float(out[Z]) == pytest.approx(1.0, abs=1e-6)
    assert np.asarray(out[W]) == pytest.approx([3.0, 4.0], abs=1e-5)
    assert float(out[flat.place("y2")]) == pytest.approx(2.0 / 3.0 * M, rel=1e-6)
    assert sorted(handed["start"]) == pytest.approx(sorted([0.5 / 10.0, 1.0, 1.0 / 2.0, 1.0 / 8.0]))
    # The array unknown left unbounded has an infinite bound per entry: one scalar would make the box the wrong length.
    assert handed["lower"].size == handed["upper"].size == handed["start"].size == 4
    assert handed["upper"][np.isfinite(handed["upper"])] == pytest.approx([0.5])
    assert handed["lower"][np.isfinite(handed["lower"])] == pytest.approx([-0.5])
    # The coupling at the start, y2 = 0.5 M and its copy M: over the copy's scale, 0.5 and not 5e5.
    assert np.abs(handed["at_start"].eq) == pytest.approx([0.5])
    # An inequality has no scale: z - 1 at z = 0.5, negated for VMCON.
    assert handed["at_start"].ie == pytest.approx([0.5])


def test_the_callback_sees_the_models_own_unknowns():
    trace = []
    ran = driven(vmcon.VmconDriver(callback=lambda i, result, x, convergence: trace.append(np.array(x))))
    solved(ran, scaling_for(ran))
    assert sorted(trace[-1]) == pytest.approx(sorted([1.0, 3.0, 4.0, 2.0 / 3.0 * M]), rel=1e-5)


@pytest.mark.parametrize("bad", [0.0, jnp.inf, jnp.nan])
def test_a_scale_neither_finite_nor_non_zero_is_refused(bad):
    ran = driven()
    with pytest.raises(Exception, match="a scale must be finite and non-zero"):
        solved(ran, scaling_for(ran)._replace(unknowns=OrderedMap(SCALES | {Z: jnp.asarray(bad)})))


def test_new_scale_values_do_not_retrace():
    ran = driven()
    traces = []

    @eqx.filter_jit
    def go(graph, values):
        traces.append(1)
        return run(GraphWithValues(JitGraph(graph), values))

    scaling = scaling_for(ran)
    first = go(ran.graph, values_of(ran, scaling))
    second = go(ran.graph, values_of(ran, jax.tree.map(lambda s: 2.0 * s, scaling)))
    assert len(traces) == 1
    assert float(second[Z]) == pytest.approx(float(first[Z]), abs=1e-5)


def test_a_solve_that_does_not_converge_raises():
    ran = driven(vmcon.VmconDriver(max_iter=1))
    with pytest.raises(Exception, match="VMCON|iteration"):
        solved(ran, scaling_for(ran))
