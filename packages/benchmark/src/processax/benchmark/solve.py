"""The whole solve of an arm, from the machine's own values: what it costs to assemble, to solve cold and warm, where it ends, and
how much of that is the solver calling the model.

`assemble_s` is building the arm; a block arm starts from the analysis, so it includes that analysis built and solved cold.
`cold_s` is the first solve, compile included, and `compile_s` that less the warm median; `warm_s` the median of `repeats` more, `warm_all` all of them. On each warm solve the
calls its solver makes into the model are counted and timed (`model_calls`, `model_s`, split in `values_calls`, `jacobians_calls`): the
row keeps those of the median solve. A solve that raises (VMCON, SLSQP or Newton did not converge) is `not-converged` with the
error as `message`. `status` is `evaluated` for the MDA. `iterations` are the solver's own; Newton's, which a compiled run does not
count, is `None` here and filled by `iteration`'s un-jitted run.
"""

import jax
import numpy as np
from cottax.relational import Max

from processax.process import study
from processax.process.graphs.constraints import MERIT, held

from . import capture, timing

COLUMNS = ("machine", "arm", "solver", "assemble_s", "cold_s", "compile_s", "warm_s", "warm_all", "status", "iterations", "objf", "max_eq", "min_ie",
           "model_calls", "values_calls", "jacobians_calls", "model_s", "message")
KEY     = ("machine", "arm", "solver")


def conditions(configuration, results) -> dict:
    """The objective, the largest equality residual and the smallest inequality of a solved arm."""
    number = lambda c: float(np.asarray(results[held(c)]))  # noqa: E731
    equalities, inequalities = [number(c) for c in configuration.equalities], [number(c) for c in configuration.inequalities]
    objf = None
    if configuration.problem.objectives:
        merit = float(np.asarray(results[MERIT]))
        objf = -merit if configuration.problem.objectives[0].sense is Max else merit
    return {"objf": objf, "max_eq": max(map(abs, equalities)) if equalities else 0.0, "min_ie": min(inequalities) if inequalities else None}


def measure(arm, repeats) -> dict:
    """The row of a built `cases.Arm`. Its first solve is the compile and the solve: `compile_s` is that less the warm median."""
    machine, graph, values, record = arm.machine, arm.graph, arm.values, arm.record
    row = {"machine": machine.name, "arm": arm.arm, "solver": arm.solver, "assemble_s": arm.assemble_s}
    if arm.arm == "MDA":
        results, row["cold_s"] = machine.analysis.results, machine.analysis.cold_s
    else:
        jax.clear_caches()
        try:
            results, row["cold_s"] = timing.timed(study.solve, graph, values)
        except Exception as error:  # noqa: BLE001  # the solvers raise when they do not converge
            return {**row, "status": "not-converged", "message": " ".join(str(error).split())[:200]}
    runs = []
    for _ in range(repeats):
        if record:
            record.reset()
        results, seconds = timing.timed(study.solve, graph, values)
        runs.append((seconds, dict(record.calls) if record else {}, record.model_s if record else None))
    seconds, calls, model_s = sorted(runs, key=lambda run: run[0])[repeats // 2]
    return {**row, "status": "evaluated" if arm.arm == "MDA" else "converged", "compile_s": row["cold_s"] - seconds,
            "iterations": 0 if arm.arm == "MDA" else capture.steps(graph, results), **conditions(machine.configuration, results),
            "warm_s": seconds, "warm_all": "|".join(f"{run[0]:.4f}" for run in runs),
            "model_calls": sum(calls.values()) if calls else None, "values_calls": calls.get("values"),
            "jacobians_calls": calls.get("jacobians"), "model_s": model_s}
