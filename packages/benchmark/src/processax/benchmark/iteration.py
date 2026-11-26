"""The cost of one iteration of an arm's top, warm: one evaluation of the problem its solver holds (the objective and constraints at a
design) and one Jacobian of it.

The problem is the one captured from the solver's driver (see `capture`), and the programs are built from it here as cottax's host
solvers build theirs: the unknowns in the solver's scaling, the conditions of the posed problem, read in that scaling. Each is timed
 * in a program of its own, `SERIAL` evaluations (Jacobians) chained inside one jitted scan, each at a design that depends on the
   last result, per evaluation: no dispatch (`eval_us`, `jac_us`);
 * dispatched from Python: a call of `HostProblem.values` / `.jacobians` as the solver makes it, read back to numpy; for a root find,
   which has no host problem, a call of the jitted programs (`eval_dispatched_ms`, `jac_dispatched_ms`);
and `compile_s` is the first call of the two programs (their compile). The MDA has no top: its `eval_dispatched_ms` is a warm `study.solve` of the
analysis and its `compile_s` the cold solve less that.
"""

import cottax.assemblies.jax as cx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from cottax.core.driven import Start
from cottax.relational.consumers.execution.jax_solvers.canonical_nlp import canonical, scaled, scaled_unknowns, unscaled_unknowns
from jax.flatten_util import ravel_pytree

from processax.process import study

from . import timing

COLUMNS = ("machine", "arm", "solver", "repeats", "n_flat", "eval_us", "jac_us", "eval_dispatched_ms", "jac_dispatched_ms", "compile_s")
KEY     = ("machine", "arm", "solver")
SERIAL  = 100  # evaluations chained in one program


def residuals(seen):
    """`(f, y0)` of a captured minimisation: `f(context, y)` the objectives, equalities and inequalities at `y`, one flat vector, as
    a host solver reads them: `y` in the solver's scaling, the conditions of the posed problem in it."""
    posed = seen.posed
    (scaling,) = seen.data.get(cx.Scales, (cx.Scaling(),))
    y0, unravel = ravel_pytree(scaled_unknowns(posed.condition, tuple(seen.data[Start]), scaling))

    def f(context, y):
        unknowns = unscaled_unknowns(posed.condition, unravel(y), scaling)
        form, _ = scaled(posed.condition, unknowns, posed.conditions(unknowns, context), scaling)
        return jnp.concatenate([ravel_pytree(group)[0] for group in form])
    return f, y0


def equalities(seen):
    """`(f, y0)` of a captured root find: `f(context, y)` the equality residuals at `y`, in the model's own units."""
    posed = seen.posed
    y0, unravel = ravel_pytree(tuple(seen.data[Start]))

    def f(context, y):
        unknowns = unravel(y)
        return ravel_pytree(canonical(posed.condition, unknowns, posed.conditions(unknowns, context)).equalities)[0]
    return f, y0


@eqx.filter_jit
def chained(f, context, y0):
    """`SERIAL` evaluations of `f` one after another in one program, each design fed by the result before."""
    def step(y, _):
        out = jnp.ravel(f(context, y))
        return y * (1 + 1e-12 * jnp.tanh(out).mean()), out[0]
    return jax.lax.scan(step, y0, None, length=SERIAL)[1]


def nudged(y0):
    """`y0` moved by 1e-12 more at each call: a host problem keeps its last point, so a repeated one would not be evaluated."""
    count = iter(range(1, 10**9))
    return lambda: y0 * (1 + 1e-12 * next(count))


def measure(arm, repeats) -> dict:
    """The row of a built `cases.Arm`, from the problem its driver is handed in one un-jitted run of the graph."""
    machine, solver = arm.machine, arm.solver
    row = {"machine": machine.name, "arm": arm.arm, "solver": solver, "repeats": repeats}
    if arm.arm == "MDA":
        graph, values = arm.graph, arm.values
        warm = timing.median(lambda: study.solve(graph, values), repeats)
        return {**row, "eval_dispatched_ms": 1e3 * warm, "compile_s": machine.analysis.cold_s - warm}
    record = arm.replay()
    f, y0 = (equalities if solver == "newton" else residuals)(record)
    context = record.context
    values_of, jacobian_of = eqx.filter_jit(f), eqx.filter_jit(jax.jacfwd(f, argnums=1))
    row["n_flat"] = y0.size
    compile_s = timing.timed(values_of, context, y0)[1] + timing.timed(jacobian_of, context, y0)[1]  # first calls: the compile
    for name, program in (("eval", f), ("jac", jax.jacfwd(f, argnums=1))):
        jax.block_until_ready(chained(program, context, y0))
        row[f"{name}_us"] = 1e6 * timing.median(lambda: chained(program, context, y0), repeats) / SERIAL
    if solver == "newton":
        point = nudged(y0)
        evaluate = lambda: np.asarray(values_of(context, point()))
        differentiate = lambda: np.asarray(jacobian_of(context, point()))
    else:
        point = nudged(np.asarray(record.problem.y0))
        evaluate = lambda: record.problem.values(point())
        differentiate = lambda: record.problem.jacobians(point())
    evaluate(), differentiate()
    row["eval_dispatched_ms"] = 1e3 * timing.median(evaluate, repeats)
    row["jac_dispatched_ms"] = 1e3 * timing.median(differentiate, repeats)
    return {**row, "compile_s": compile_s}
