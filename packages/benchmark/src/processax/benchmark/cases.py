"""The machines of `examples/` and the arms each is solved under."""

import functools
import os
from pathlib import Path

import jax

import processax.process
from processax.process import study

from . import capture, timing

ARMS  = ("MDA", "MDF", "IDF", "SAND")  # MDA for all; MDF, IDF and SAND for an optimisation; MDF (a root find) for an evaluation
ORDER = ("stellarator_helias", "helias_5b", "large_tokamak_nof", "low_aspect_ratio_DEMO", "st_regression",
         "large_tokamak_eval", "spherical_tokamak_eval")  # the paper's order; a machine not named goes last, alphabetically


def examples() -> Path:
    """The `examples/` of the checkout this package is installed from (editable), or `$PROCESSAX_EXAMPLES`."""
    if "PROCESSAX_EXAMPLES" in os.environ:
        return Path(os.environ["PROCESSAX_EXAMPLES"])
    return Path(processax.process.__file__).resolve().parents[5] / "examples"


def ordered(names) -> list[str]:
    """`names` in the paper's order."""
    return sorted(names, key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n))


def names() -> list[str]:
    """Every machine in `examples/`, in the paper's order."""
    return ordered(p.stem for p in examples().glob("*.py") if not p.stem.startswith("_"))


def solver(optimising, arm, optimiser) -> str:
    """What answers the top of `arm`: nothing for the MDA, Newton for the root find of an evaluation, else `optimiser`."""
    return "-" if arm == "MDA" else optimiser if optimising else "newton"


class Machine:
    """One machine of `examples/`, loaded, with its arms built from it; or `configuration`, a variant of it, under `name`."""

    def __init__(self, name, configuration=None):
        self.name = name
        self.configuration = configuration or study.load(examples() / f"{name}.py")
        self.optimising = bool(self.configuration.problem.objectives)

    @property
    def arms(self) -> tuple[str, ...]:
        return study.arms(self.configuration)

    def solver(self, arm, optimiser) -> str:
        return solver(self.optimising, arm, optimiser)

    def build(self, arm, driver=None):
        """`(graph, values)` of `arm`; a block arm starts from the analysis solved at the design."""
        return study.build(self.configuration, arm, None if arm == "MDA" else self.analysis.results, driver=driver)

    @functools.cached_property
    def analysis(self):
        """The MDA at the design, built and solved cold: its `graph`, `values`, `results`, and the seconds `build_s` and `cold_s`
        (compile and solve) that took."""
        (graph, values), build_s = timing.timed(study.build, self.configuration, "MDA")
        jax.clear_caches()
        results, cold_s = timing.timed(study.solve, graph, values)
        return Analysis(graph, values, results, build_s, cold_s)


class Analysis:
    def __init__(self, graph, values, results, build_s, cold_s):
        self.graph, self.values, self.results, self.build_s, self.cold_s = graph, values, results, build_s, cold_s


class Arm:
    """One arm of a machine under one optimiser, built once: everything measured of it (structure, solve, iteration) is read from this
    graph, compiled once. `record` is what its driver is handed (`capture`); the MDA has none, and is the machine's own."""

    def __init__(self, machine, arm, optimiser):
        self.machine, self.arm, self.solver = machine, arm, machine.solver(arm, optimiser)
        analysis = machine.analysis                               # solved before the clock of the arm's own build starts
        if arm == "MDA":
            self.record, self.graph, self.values, self.build_s = None, analysis.graph, analysis.values, analysis.build_s
            self.assemble_s = analysis.build_s
        else:
            self.record = capture.Record()
            (self.graph, self.values), self.build_s = timing.timed(machine.build, arm, capture.driver(self.solver, self.record))
            self.assemble_s = analysis.build_s + analysis.cold_s + self.build_s

    def replay(self):
        """Run the graph once un-jitted, if that has not been done, so that its driver is handed concrete values."""
        if self.record.posed is None:
            capture.replay(self.graph, self.values)
        return self.record
