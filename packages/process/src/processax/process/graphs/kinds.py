"""Which `built` quantities a graph computes from quantities that are not built.

The kind of a place is the schema's (`built`, `operated`, `assumed`, `limit`; `None` for a place the schema has no field for). A
computed `built` place depends on a quantity directly (a read of its owner) and transitively (the reads of whatever computes
that, back to a boundary input or a `built` quantity, where the walk stops: they are what is asked about). A minted place (a
copy, a start, a bound) is its quantity. A problem's unknown depends on its `conditions`, the residuals it drives to zero.
"""

import dataclasses
import functools
from collections import Counter

from cottax.core import is_problem, is_requirement, mint_of, unminted
from cottax.pytree import VarPath
from jax.tree_util import GetAttrKey, SequenceKey

from processax.schema import AREAS

BUILT    = "built"
OPERATED = "operated"


def quantity(place):
    """The quantity `place` is a copy, a bound or a start of: every mint stripped."""
    while mint_of(place) is not None:
        place = unminted(place)
    return place


def whole(place):
    """The quantity of `place` with its element index dropped (`.x.a[3]` is `.x.a`): a dependency is on the array."""
    return VarPath(tuple(k for k in quantity(place).segments if not isinstance(k, SequenceKey)))


@functools.cache
def _kind(names: tuple[str, ...]) -> str | None:
    """The kind of the schema field at `.<area>(.<sub-area>)*.<field>`, else None."""
    classes = dict(AREAS)
    cls = classes.get(names[0]) if names else None
    for name in names[1:]:
        field = next((f for f in dataclasses.fields(cls) if f.name == name), None) if cls else None
        if field is None:
            return None
        if "kind" in field.metadata:
            return field.metadata["kind"]
        cls = field.default_factory
    return None


def kind_of(place) -> str | None:
    """The schema kind of the quantity at `place` (an element of an array has its array's); None if the schema has no such field."""
    names = []
    for key in quantity(place).segments:
        if isinstance(key, GetAttrKey):
            names.append(key.name)
    return _kind(tuple(names))


@dataclasses.dataclass(frozen=True)
class BuiltFrom:
    """A `built` place a node computes, and the non-built quantities it depends on, each with its kind (None: undeclared)."""

    place:      object
    owner:      object
    by_problem: bool  # a problem's unknown, determined by the solve rather than computed by a function
    direct:     dict  # quantity -> kind, the non-built reads of the owner
    transitive: dict  # quantity -> kind, every non-built quantity met back to a boundary input or a built quantity


@dataclasses.dataclass(frozen=True)
class Summary:
    """Counts over the `built` places of a graph (a place is a quantity: copies, starts and bounds are not counted)."""

    built:               int   # built places in the graph
    stated:              int   # ... that are boundary inputs
    computed:            int   # ... that a node owns
    by_problem:          int   # ... of those, a problem's unknowns
    direct_operated:     int   # computed from an operated quantity the owner reads
    transitive_operated: int   # ... from one met anywhere back (includes direct)
    direct_nonbuilt:     int   # computed from any non-built quantity the owner reads
    transitive_nonbuilt: int
    undeclared:          int   # places without a schema field met among the dependencies
    kinds:               dict  # kind -> computed built places depending on it transitively


def _reads(graph, node) -> tuple:
    d = graph[node]
    return tuple(d.conditions) if is_problem(d) else tuple(d.reads)


def _behind(graph, reads) -> dict:
    """The non-built quantities behind `reads` (whole quantity -> kind), following owners back to a boundary input; a built quantity ends a path."""
    seen = set()
    found = {}
    todo = list(reads)
    while todo:
        place = todo.pop()
        q = quantity(place)
        if (kind := kind_of(q)) == BUILT or place in seen:
            continue
        seen.add(place)
        found[whole(q)] = kind
        for p in {place, q}:
            node = graph.graph.owners.get(p)
            if node is not None and not is_requirement(graph[node]):
                todo.extend(_reads(graph, node))
    return found


def built_from(graph) -> tuple[BuiltFrom, ...]:
    """Each computed `built` place of `graph` (a NestingGraph), ordered by place: its owner and what it depends on."""
    out = []
    for place, node in sorted(graph.graph.owners.items(), key=lambda kv: str(kv[0])):
        if mint_of(place) is not None or kind_of(place) != BUILT or is_requirement(graph[node]):
            continue
        reads = _reads(graph, node)
        direct = {}
        for r in reads:
            if (k := kind_of(r)) != BUILT:
                direct[whole(r)] = k
        out.append(BuiltFrom(place, node, is_problem(graph[node]), _sorted(direct), _sorted(_behind(graph, reads))))
    return tuple(out)


def _sorted(d: dict) -> dict:
    return dict(sorted(d.items(), key=lambda kv: str(kv[0])))


def summary(graph) -> Summary:
    """The counts of `built_from(graph)` and of the `built` places the machine states."""
    computed = built_from(graph)
    stated = {quantity(p) for p in graph.graph.boundary_inputs if mint_of(p) is None and kind_of(p) == BUILT}
    owned = {b.place for b in computed}
    kinds = Counter(k for b in computed for k in set(b.transitive.values()))
    met = {q for b in computed for q, k in b.transitive.items() if k is None}
    return Summary(
        built=len(stated | owned),
        stated=len(stated - owned),
        computed=len(owned),
        by_problem=sum(b.by_problem for b in computed),
        direct_operated=sum(OPERATED in b.direct.values() for b in computed),
        transitive_operated=sum(OPERATED in b.transitive.values() for b in computed),
        direct_nonbuilt=sum(bool(b.direct) for b in computed),
        transitive_nonbuilt=sum(bool(b.transitive) for b in computed),
        undeclared=len(met),
        kinds=dict(sorted(kinds.items(), key=lambda kv: str(kv[0]))),
    )
