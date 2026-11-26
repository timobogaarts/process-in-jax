"""`study.scaling_of`: the `Scaling` of a machine's problem, read from its scales."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json
from pathlib import Path
from types import SimpleNamespace

import cottax.assemblies.jax as cx
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from cottax.core.driven import role_slots
from cottax.relational import Relation, programme
from processax.process import study

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"


def top_of(name, arm):
    """`(configuration, graph, the problem)` of a machine's arm, unsolved."""
    configuration = study.load(EXAMPLES / f"{name}.py")
    graph = study.arrange(configuration, arm).graph
    ((_, problem, _),) = role_slots(graph, cx.Scales)
    return configuration, graph, problem


# ---------------------------------------------------------------- reading a `Scaling`


@pytest.mark.parametrize("arm", ["IDF", "SAND"])
def test_an_equality_with_an_unknown_side_is_keyed_exactly_in_that_unknowns_scale(arm):
    """Today's row rule, on either side: a place key would reach only an unknown on the first side."""
    configuration, graph, problem = top_of("helias_5b", arm)
    condition = graph[problem].condition
    scaling = study.scaling_of(graph, problem, configuration.scales)
    assert scaling.objective is None
    assert tuple(scaling.unknowns) == condition.unknowns
    rows = {r: next((s for s in (r.lhs, r.rhs) if s in condition.unknowns), None) for r in programme(condition).equalities}
    assert any(u is not None for u in rows.values())
    assert set(scaling.constraints) == {r for r, u in rows.items() if u is not None}
    for r, scale in scaling.constraints.items():
        assert scale is scaling.unknowns[rows[r]]


def test_an_unknown_on_the_right_of_an_equality_scales_it_too(monkeypatch):
    """Every coupling of today's machines has its copy on the left; the rule does not ask."""
    configuration, graph, problem = top_of("helias_5b", "IDF")
    equalities = programme(graph[problem].condition).equalities
    flipped = tuple(Relation(r.rhs, r.lhs, r.op) for r in equalities)
    monkeypatch.setattr(study, "programme", lambda _: SimpleNamespace(equalities=flipped))
    assert set(study.scaling_of(graph, problem, configuration.scales).constraints) == {r for r in flipped if r.rhs in graph[problem].condition.unknowns}
    assert any(r.rhs in graph[problem].condition.unknowns for r in flipped)


def test_an_equality_of_no_unknown_and_an_inequality_have_no_scale():
    configuration, graph, problem = top_of("helias_5b", "MDF")
    condition = graph[problem].condition
    form = programme(condition)
    scaling = study.scaling_of(graph, problem, configuration.scales)
    assert form.equalities and form.inequalities
    assert not scaling.constraints


def test_each_unknown_reads_its_quantitys_scale_also_an_element_of_an_array():
    """A copy reads what it copies; `.<area>.<field>[12]` the entry, not the array `state` holds it in."""
    configuration, graph, problem = top_of("large_tokamak_nof", "IDF")
    written = json.loads((EXAMPLES / "large_tokamak_nof.scales.json").read_text())
    scaling = study.scaling_of(graph, problem, configuration.scales)
    element = ".impurity_radiation.f_nd_impurity_electron_array[12]"
    spelled = {study.quantity(u).spelling: (study.quantity(u).segments, scale) for u, scale in scaling.unknowns.items()}
    assert element in spelled
    assert jnp.shape(spelled[element][1]) == ()
    assert written["impurity_radiation"]["f_nd_impurity_electron_array"][12] != 1.0
    for segments, scale in spelled.values():
        found = written[segments[0].name][segments[1].name]
        assert float(scale) == (found[segments[2].idx] if len(segments) == 3 else found)


def test_scales_are_arrays_also_read_as_plain_numbers_so_new_values_do_not_recompile():
    """`filter_jit` makes anything else part of the compile key."""
    configuration, graph, problem = top_of("helias_5b", "IDF")
    plain = SimpleNamespace(**{area: SimpleNamespace(**{name: float(scale) for name, scale in vars(fields).items()}) for area, fields in vars(configuration.scales).items()})
    scaling = study.scaling_of(graph, problem, plain)
    assert jax.tree.leaves(scaling)
    assert all(eqx.is_array(leaf) for leaf in jax.tree.leaves(scaling))


@pytest.mark.parametrize("arm", ["MDF", "IDF"])
def test_a_scale_left_out_is_refused_by_name(arm):
    """A `Scaling` would leave that unknown unscaled in silence: a stale scales file is an error, as it was under the per-unknown role."""
    configuration, graph, problem = top_of("helias_5b", arm)
    with pytest.raises(ValueError, match="no scale for"):
        study.scaling_of(graph, problem, SimpleNamespace())
    physics = vars(configuration.scales.physics).copy()
    gone = physics.pop("hfact")
    assert gone is not None
    partial = SimpleNamespace(**(vars(configuration.scales) | {"physics": SimpleNamespace(**physics)}))
    with pytest.raises(ValueError, match="hfact"):
        study.scaling_of(graph, problem, partial)


def test_an_analysis_takes_no_scaling():
    """The MDA has no optimiser, so `build` gives no scales and a machine with none still runs."""
    configuration = study.load(EXAMPLES / "helias_5b.py")
    graph = study.arrange(configuration, "MDA").graph
    assert not role_slots(graph, cx.Scales)
    configuration.scales.__dict__.clear()
    study.build(configuration, "MDA")
