"""VMCON (`pyvmcon`) as a cottax `HostMinimiser`: how anything is scaled, flattened or compiled is cottax's. A solve that does not converge
raises `pyvmcon`'s exception."""

import cottax.assemblies.jax as cx
import numpy as np
from cottax.assemblies.jax import ConstrainedMinimiser
from cottax.consumers.execution.interface import DriverImplementation
from cottax.core.driven import Steps
from cottax.core.frozen import choice
from pyvmcon import Result, solve
from pyvmcon.problem import AbstractProblem


class _Problem(AbstractProblem):
    """The problem as VMCON reads it: the inequalities negated (cottax says `g <= 0`, VMCON `i >= 0`)."""

    def __init__(self, problem: cx.HostProblem):
        self.problem = problem

    def __call__(self, y):
        jacobians, values = self.problem.jacobians(y), self.problem.values(y)
        return Result(
            f=values.objectives.item(),
            df=jacobians.objectives[0],
            eq=values.equalities,
            deq=jacobians.equalities,
            ie=-values.inequalities,
            die=-jacobians.inequalities,
        )

    num_equality   = property(lambda self: self.problem.num_equality)
    num_inequality = property(lambda self: self.problem.num_inequality)


@choice(DriverImplementation)
class VmconDriver(cx.HostMinimiser[ConstrainedMinimiser]):
    """PROCESS's own SQP (`pyvmcon`) answering an optimisation, fed `jax.jacfwd`, on the problem in its `Scaling`."""

    max_iter:             int          = 100
    tolerance:            float        = 1.0e-8  # `pyvmcon`'s epsilon
    inequality_tolerance: float | None = 1.0e-8  # PROCESS's extra stopping condition: every inequality holds to within this
    callback:             object       = None    # f(iteration, result, x, convergence_parameter), `x` the model's own unknowns, flat; compared by identity, so a new one is a new graph

    reported = {Steps: int}
    provides = frozenset(reported)
    asks     = frozenset({"jacobians"})  # VMCON wants both at every point, and the Jacobian's program gives both

    def minimise(self, problem: cx.HostProblem) -> tuple[np.ndarray, dict]:
        steps = [0]

        def counted(i, result, y, convergence):
            steps[0] += 1
            if self.callback is not None:
                self.callback(i, result, problem.unknowns(y), convergence)

        y, *_ = solve(
            _Problem(problem),
            problem.y0,
            problem.lower,
            problem.upper,
            max_iter=self.max_iter,
            epsilon=self.tolerance,
            qsp_options={"solver": "CLARABEL"},
            callback=counted,
            additional_convergence=None if self.inequality_tolerance is None else lambda result, *_: bool(np.all(result.ie >= -self.inequality_tolerance)),
        )
        return y, {Steps: steps[0]}
