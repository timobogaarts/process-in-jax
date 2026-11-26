"""How the problem a solver is handed is captured: through the public driver interface, not by reaching into cottax.

A `Record` is what the drivers of one arm tell it. Each driver here holds the one study uses (VMCON, cottax's SLSQP, Newton) and tells its `Record` what it was handed before
calling it.
 * `__call__(posed, context, data)` (Newton: `solve`), the problem and its values. Under `study.solve` these are traced, so only a
   call with concrete values is kept: `replay` runs the graph un-jitted to make one.
 * `minimise(problem)`, the `HostProblem` of a host solver, wrapped to count and time the calls the solver makes into the model.
"""

import time

import cottax.assemblies.jax as cx
import jax
from cottax.consumers.execution import run
from cottax.core import GraphWithValues
from cottax.core.driven import Steps
from cottax.relational.consumers.execution.jax_solvers.optimistix import Optimistix

from processax.process import study
from processax.vmcon import VmconDriver


class Record:
    """What a driver was handed: `posed`, `context`, `data` (concrete), the `problem` of a host solver and the `steps` of Newton;
    and the calls into the model since `reset`: `calls[kind]` and `seconds[kind]` for `values` and `jacobians`."""

    def __init__(self):
        self.posed = self.context = self.data = self.problem = self.steps = None
        self.reset()

    def reset(self):
        self.calls, self.seconds = {"values": 0, "jacobians": 0}, {"values": 0.0, "jacobians": 0.0}

    def handed(self, posed, context, data):
        """Keep the arguments of a call, unless they are traced."""
        if not any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves((context, list(data.values())))):
            self.posed, self.context, self.data = posed, context, data

    def metered(self, problem, kinds):
        """`problem` with the calls of `kinds` (`values`, `jacobians`) into the model counted and timed."""
        self.problem = problem
        return Metered(problem, self, kinds)

    @property
    def model_calls(self) -> int:
        return sum(self.calls.values())

    @property
    def model_s(self) -> float:
        return sum(self.seconds.values())


class Metered:
    """A `HostProblem` as its solver sees it, the calls of `kinds` timed; everything else is the problem's."""

    def __init__(self, problem, record, kinds):
        self.problem, self.record, self.kinds = problem, record, kinds

    def __getattr__(self, name):
        attribute = getattr(self.problem, name)
        if name not in self.kinds:
            return attribute

        def call(y):
            began = time.perf_counter()
            answer = attribute(y)
            self.record.seconds[name] += time.perf_counter() - began
            self.record.calls[name] += 1
            return answer
        return call


class Minimiser(cx.HostMinimiser[cx.ConstrainedMinimiser]):
    """A host minimiser `inner` (VMCON, SLSQP) telling `record`. A level implements a name once, so it cannot extend `inner`: it
    holds it. Its `__call__` keeps what it is handed; its `minimise` hands `inner` the problem with the calls `inner` asks of the
    model (`inner.asks`) counted and timed."""

    inner:  cx.HostMinimiser
    record: Record

    reported = {Steps: int}
    provides = frozenset(reported)

    asks = property(lambda self: self.inner.asks)

    def __call__(self, posed, context, data):
        self.record.handed(posed, context, data)
        return super().__call__(posed, context, data)

    def minimise(self, problem):
        return self.inner.minimise(self.record.metered(problem, tuple(sorted(self.inner.asks))))


class Newton(Optimistix[cx.RootFinder]):
    """Newton `inner`, the problem it was handed and the steps it took kept in `record`."""

    inner:  Optimistix = None  # the fields of `Optimistix` have defaults: so must these
    record: Record     = None

    def solve(self, posed, context, data):
        self.record.handed(posed, context, data)
        solution = self.inner.solve(posed, context, data)
        if not isinstance(solution.stats["num_steps"], jax.core.Tracer):
            self.record.steps = int(solution.stats["num_steps"])
        return solution


def driver(solver, record):
    """The implementation of `solver` (`vmcon`, `slsqp`, `newton`) telling `record`: SLSQP at VMCON's tolerance and iterations, strict, so
    that a solve that does not converge raises, as VMCON's does."""
    match solver:
        case "vmcon":
            return Minimiser(VmconDriver(max_iter=study.MAX_ITER), record)
        case "slsqp":
            return Minimiser(cx.ScipyMinimize(method="SLSQP", tol=1.0e-8, max_steps=study.MAX_ITER), record)
        case "newton":
            return Newton(cx.Newton(), record)
    raise ValueError(f"no solver {solver!r}")


def replay(graph, values):
    """Run `graph` once un-jitted, so that its drivers are handed concrete values (a solve; its answer is not used)."""
    run(GraphWithValues(cx.JitGraph(graph), values))


def steps(graph, results) -> int | None:
    """The iterations the top of `graph` reports in `results`, `None` where its driver does not (Newton's under a jit)."""
    try:
        return int(results[Steps, graph[study.TOP].unknowns[0]].max())
    except KeyError:
        return None
