from pathlib import Path

import pytest
from cottax.pytree import VarPath
from jax.tree_util import GetAttrKey

from processax.process import study
from processax.process.graphs.kinds import BUILT, built_from, kind_of, summary

ROOT = Path(__file__).resolve().parents[3]


def place(*names):
    return VarPath(tuple(GetAttrKey(n) for n in names))


@pytest.fixture(scope="module")
def graph():
    return study.load(ROOT / "examples" / "helias_5b.py").declare(top=False).graph


def test_kind_of():
    assert kind_of(place("build", "dr_cs")) == "built"
    assert kind_of(place("physics", "temp_plasma_electron_vol_avg_kev")) in {"operated", "built", "assumed", "limit"}
    assert kind_of(place("constraints", "c16")) is None


def test_built_from(graph):
    rows = built_from(graph)
    assert rows
    for b in rows:
        assert kind_of(b.place) == BUILT
        assert BUILT not in b.direct.values() and BUILT not in b.transitive.values()
        assert set(b.direct) <= set(b.transitive)


def test_summary(graph):
    s = summary(graph)
    assert s.stated + s.computed == s.built
    assert s.computed == len(built_from(graph))
    assert s.direct_operated <= s.transitive_operated <= s.computed
