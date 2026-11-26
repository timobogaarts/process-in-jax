"""One configuration solved under one architecture: the machine with its cycles closed (MDA), or the problem under MDF, IDF or SAND.

Every cycle is cut by `RULE`; every problem is answered by the algorithm of its shape: Picard for a fixed point, Newton for a root
find, VMCON for an optimisation. A boundary input takes the configuration's value; a block arm starts its cut copies and couplings
at the MDA's values.
"""

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path

import cottax.assemblies.jax as cx
import equinox as eqx
import jax.numpy as jnp
from cottax.assemblies.jax import JitGraph
from cottax.consumers.declaration.interface_types import Wrapper
from cottax.consumers.execution import Inputs, Results, run
from cottax.consumers.execution.interface import DataStructure
from cottax.core import GaussSeidelMinimal, GraphWithValues, Mint, answer_for_places, comparable, mint_of, unminted
from cottax.core.driven import Start, role_slots
from cottax.pytree import VarPath
from cottax.relational import programme
from cottax.relational.consumers.declaration.declarations import Problem
from cottax.relational.consumers.execution.jax_solvers import Newton, Picard

from processax.process import values
from processax.schema import Namespace
from processax.vmcon import VmconDriver

TOP      = cx.absolute.node(cx.N["Opt"])  # where the problem is bound: the optimisation, or the root find
RULE     = GaussSeidelMinimal(18)         # every cycle: a Gauss-Seidel sweep in the order that cuts the fewest variables, searched exactly up to 18 nodes
MAX_ITER = 500                            # SQP iterations an optimising arm allows itself
ARMS     = {"MDF": cx.absolute.mdf, "IDF": cx.absolute.idf, "SAND": cx.absolute.sand}


@dataclass(frozen=True)
class Configuration:
    """One machine, its problem and its values: `state` any pytree holding a value at each boundary input, however it was made (see `values`)."""

    name:         str
    machine:      eqx.Module
    problem:      Problem
    equalities:   tuple[Wrapper, ...]
    inequalities: tuple[Wrapper, ...]
    state:        object
    merit:        Wrapper | None      = None
    scales:       object              = field(default_factory=Namespace)
    """`scales.<area>.<field>`: the typical magnitude of each quantity a solver solves for, a number or an array in the quantity's shape, held
    as the state is so that a solver's `Scale` is read from it as a `Start` is."""

    def declare(self, top: bool = True):
        """The machine, each constraint and the merit handed over loose (so each is bound at its function's name), and (`top`) the
        problem at `Opt`: what an arm solves. Without it nothing is held: what an MDA evaluates at the machine's design."""
        loose = (*self.equalities, *self.inequalities, *(() if self.merit is None else (self.merit,)))
        return cx.absolute.declare(self.machine, *loose, *(({"Opt": self.problem},) if top else ()))


def load(path) -> Configuration:
    """The configuration a module states: `machine`, `problem`, `equalities`, `inequalities`, `state`, and optionally `merit` and `scales`."""
    return _configuration(Path(path).stem, _module(path))


def _module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _configuration(name, module) -> Configuration:
    return Configuration(
        name, module.machine, module.problem, module.equalities, module.inequalities, module.state,
        getattr(module, "merit", None), getattr(module, "scales", Namespace()),
    )


def arms(c) -> tuple[str, ...]:
    """The architectures of `c`: MDA for all; MDF, IDF and SAND for an optimisation; MDF (a root find) for an evaluation."""
    return ("MDA", *ARMS) if c.problem.objectives else ("MDA", "MDF")


def audit(path) -> tuple[tuple, list, list]:
    """What is wrong with the values of the machine at `path`: the slot of each input of its design without a value (which a run would refuse); what
    it states (`values.overrides`) that nothing reads under any of its arms; and what it states that no arm reads and a node computes. The state holds
    far more than a machine states, so only what was stated can be too much. A place stated as a whole, a preset or an array, is judged whole: it is too
    much only if all of it is, as half of one cannot be stated."""
    module   = _module(path)
    c        = _configuration(Path(path).stem, module)
    stated   = [VarPath(at) for at in values.overrides(Path(path).with_suffix(".json"), getattr(module, "inputs", None))]
    missing  = cx.absolute.assess(c.declare(top=False), read_from={Inputs: c.state}).missing
    ignored, computed = None, set()
    for arm in arms(c):
        model    = arrange(c, arm)
        assessed = cx.absolute.assess(model, read_from={Inputs: c.state, **({Start: c.state} if role_slots(model.graph, Start) else {})})
        here     = {*assessed.unread, *assessed.overwritten}
        ignored  = here if ignored is None else ignored & here
        computed |= set(assessed.overwritten)
    leaves   = answer_for_places(DataStructure, model.graph).places(c.state)
    too_much = {place: inside for place in stated if (inside := [p for p in leaves if comparable(p, place)]) and ignored.issuperset(inside)}
    return (missing, [p for p, inside in too_much.items() if computed.isdisjoint(inside)], [p for p, inside in too_much.items() if not computed.isdisjoint(inside)])


class Guess(Mint):
    """A start a node computes, set aside where an arm starts from the state instead: `^guess.u`."""


def starts_from_state(graph):
    """The ops setting aside every start a node of `graph` computes (`^start.u` renamed to `^guess.u`): SAND makes the body's states
    its own unknowns, so a start computed inside the block it would start is refused, and the state's value starts it instead."""
    start = type(cx.start.mint)
    return [cx.absolute.rename(graph.graph.owners[p], {p: Guess()(unminted(p))}) for p in graph.graph.owned_variables if isinstance(mint_of(p), start)]


def quantity(place):
    """The quantity `place` is a copy, a bound or a start of: every mint stripped."""
    while (stripped := unminted(place)) != place:
        place = stripped
    return place


def arrange(c, arm, callback=None, driver=None):
    """The declaration of the machine of `c` with every cycle closed ("MDA"), or of its problem under "MDF", "IDF" or "SAND", each
    problem driven by its shape; its `graph` and the values its declaration gives. In SAND a start a node computes is set aside.
    A `driver` (one implementation, or a tuple of them) is tried before the defaults: a problem it accepts is its."""
    declared = c.declare(top=arm != "MDA")
    for op in starts_from_state(declared.graph) if arm == "SAND" else ():
        declared = declared + op
    given = driver if isinstance(driver, tuple) else () if driver is None else (driver,)
    drive = cx.Drive(
        (*given, Picard(rtol=1e-6, atol=1e-8), Newton(), VmconDriver(callback=callback, max_iter=MAX_ITER)),
        (cx.FixedPointIteration(steps=False), cx.RootFinding(steps=False), cx.ConstrainedMinimisation(steps=True, scaled=True)),
        cx.absolute.role_places,
    )
    return declared + (cx.absolute.mda(RULE) if arm == "MDA" else ARMS[arm](TOP, RULE)) + drive


def build(c, arm, mda=None, *, callback=None, driver=None):
    """`(graph, values)` of `arm`: a value at every boundary input, from the declaration or the configuration's state; a start from the
    state, or from `mda`, the MDA solved at the design, where that computed it; a `Scaling` from the configuration's scales."""
    model = arrange(c, arm, callback, driver)
    graph = model.graph
    read = {Inputs: c.state, **({Start: c.state if mda is None else mda.into(c.state)} if role_slots(graph, Start) else {})}
    scalings = {graph[problem].unknowns[0]: scaling_of(graph, problem, c.scales) for _, problem, _ in role_slots(graph, cx.Scales)}
    return graph, cx.absolute.valued(model, {cx.Scales: scalings}, read).values


def scaling_of(graph, problem, scales) -> cx.Scaling:
    """The `Scaling` of `problem`, read from `scales` as a `Start` is from the state: each unknown's at its quantity's place, and an
    equality with an unknown as a side (a coupling, `u_copy = u`) in that unknown's units. An unknown with no scale is refused: a
    `Scaling` would otherwise leave it unscaled, in silence."""
    condition = graph[problem].condition
    structure = answer_for_places(DataStructure, graph)
    at = {u: quantity(u) for u in condition.unknowns}
    read = {u: structure.read(scales, (at[u],))[at[u]] if structure.holds(scales, at[u]) else None for u in condition.unknowns}
    if missing := [u for u, scale in read.items() if scale is None]:
        raise ValueError(f"no scale for {missing!r} of {problem!r}: regenerate the machine's scales (tools/scales.py)")
    column = {u: jnp.asarray(scale) for u, scale in read.items()}
    side = lambda r: next((p for p in (r.lhs, r.rhs) if p in column), None)  # noqa: E731
    return cx.absolute.scaling(unknowns=column, constraints={r: column[side(r)] for r in programme(condition).equalities if side(r) is not None})


def solve(graph, values) -> Results:
    """`run` of `graph` at `values`, compiled once per graph (equal graphs share it, so a `callback`, compared by identity, is a new
    graph): an array is traced, anything else (an integer, a table) is part of the compile key."""
    return Results(_run(graph, values), cx.absolute, graph)


@eqx.filter_jit
def _run(graph, values):
    return run(GraphWithValues(JitGraph(graph), values))
