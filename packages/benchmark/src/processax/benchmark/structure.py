"""What an arm makes of a machine: the optimiser's unknowns and conditions, and the nodes and nested solves inside its cycle.

`n` is the unknowns of the top; `m_eq`, `m_ineq` its equalities and inequalities (bounds not counted). `block_nodes` counts the
interior of the `Solve` around the top (the top is the optimiser, or the root find of an evaluation), recursively: every node run in it
is one, every nested solve is one and its interior; the top's own node is not. The MDA has no top: its block is the whole graph.
`nested_solves` are the solves inside that interior.
"""

from cottax.assemblies.jax import JitGraph
from cottax.core.maths.steps import Run, Solve
from cottax.relational import programme

from processax.process import study

COLUMNS = ("machine", "arm", "kind", "graph_nodes", "n", "m_eq", "m_ineq", "block_nodes", "nested_solves")
KEY     = ("machine", "arm")


def interior(steps):
    """`(nodes, solves)` of the stepped graph `steps`, nested solves included."""
    nodes = solves = 0
    for step in steps.steps:
        nodes += 1
        if not isinstance(step, Run):
            inside = interior(step.interior)
            nodes, solves = nodes + inside[0], solves + 1 + inside[1]
    return nodes, solves


def measure(arm) -> dict:
    """The row of a built `cases.Arm`, read off its graph: no compile."""
    machine, graph = arm.machine, arm.graph
    stepped = JitGraph(graph)
    row = {"machine": machine.name, "arm": arm.arm, "kind": "optimise" if machine.optimising else "evaluate",
           "graph_nodes": len(graph.nodes), "n": 0, "m_eq": 0, "m_ineq": 0}
    if arm.arm == "MDA":
        nodes, solves = interior(stepped)
    else:
        top = graph[study.TOP]
        form = programme(top.condition)
        (around,) = [step for step in stepped.steps if isinstance(step, Solve) and step.problem == study.TOP]
        nodes, solves = interior(around.interior)
        row.update(n=len(top.unknowns), m_eq=len(form.equalities), m_ineq=len(form.inequalities))
    return {**row, "block_nodes": nodes, "nested_solves": solves}
