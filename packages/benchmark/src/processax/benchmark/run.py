"""Measuring: a machine at a time, each in a process of its own (XLA's CPU compiler runs out of memory once enough programs have been
compiled in one), every row merged into the csvs of `out` as soon as it is taken."""

import gc
import subprocess
import sys
from pathlib import Path

import jax

from . import cases, iteration, results, solve, structure

WHAT       = ("structure", "iteration", "solve")
OPTIMISERS = {"vmcon": ("vmcon",), "slsqp": ("slsqp",), "both": ("vmcon", "slsqp")}
MODULES    = {"structure": structure, "iteration": iteration, "solve": solve}


def keep(out, what, row):
    """`row` merged into `what`'s csv in `out`, and shown."""
    module = MODULES[what]
    results.write(Path(out) / f"{what}.csv", [row], module.COLUMNS, module.KEY)
    print(what, {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items() if v is not None}, flush=True)


def machine_run(name, arms, optimisers, what, repeats, out):
    """Measure `what` of the `arms` of machine `name` in this process, under each of `optimisers`. Each arm is built once per optimiser
    and every column is read from that one graph and its one compile: the structure off the graph, the solve from the cold and warm
    solves, the iteration from the problem the driver is handed. What no optimiser answers (the MDA, an evaluation's root find) is built
    once, and the iteration is taken under the first optimiser only."""
    machine = cases.Machine(name)
    arms = [arm for arm in machine.arms if arm in arms]
    done = set()
    for optimiser in optimisers:
        for arm in arms:
            if (arm, machine.solver(arm, optimiser)) in done:
                continue
            done.add((arm, machine.solver(arm, optimiser)))
            built = cases.Arm(machine, arm, optimiser)
            if "structure" in what and optimiser == optimisers[0]:
                keep(out, "structure", structure.measure(built))
            row = solve.measure(built, repeats) if "solve" in what else None
            if "iteration" in what and optimiser == optimisers[0]:
                keep(out, "iteration", iteration.measure(built, repeats))
            if row is not None:
                if built.solver == "newton" and row["status"] == "converged":
                    row["iterations"] = built.replay().steps
                keep(out, "solve", row)
            jax.clear_caches()
            gc.collect()


def run(machines, arms, optimiser, what, repeats, out) -> int:
    """Measure `machines` (default: all of `examples/`): one in this process, several each in a process of its own. The number that failed."""
    machines = machines or cases.names()
    if len(machines) == 1:
        machine_run(machines[0], arms, OPTIMISERS[optimiser], WHAT if what == "all" else (what,), repeats, out)
        return 0
    failed = 0
    for name in machines:
        command = [sys.executable, "-m", "processax.benchmark", "run", "--machines", name, "--arms", *arms, "--optimiser", optimiser,
                   "--what", what, "--repeats", str(repeats), "--out", str(out)]
        print("==", name, flush=True)
        failed += subprocess.run(command).returncode != 0
    return failed
