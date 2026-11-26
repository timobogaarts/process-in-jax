"""One-off: write `examples/<name>.scales.json`, the scale of every quantity a machine's optimisation solves for.

    python tools/scales.py [name ...]      (default: every example whose problem is an optimisation)

The file is keyed like the machine JSON, `{area: {field: scale}}`; the scale of an element of an array is the array in the quantity's
shape, 1 elsewhere.

A scale is the typical magnitude a solver works in (`x / scale`, PROCESS's `x0`). Here it is the value each unknown starts at in
the MDF, IDF and SAND arms: the machine's own value for a design variable, the MDA's for a coupling or a cut copy, and 1 where
that is zero. A solve reads the file; nothing else works a scale out. A quantity must start alike in every arm that solves for it.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import cottax.assemblies.jax as cx
from cottax.consumers.execution import Inputs
from cottax.core.driven import Start, role_slots
from cottax.pytree import read_at

from processax.process import study

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ARMS     = ("MDF", "IDF", "SAND")
FLOOR    = 1e-12  # a start this small is no magnitude: the scale is 1


def starts_of(configuration, env, arm) -> dict:
    """`{area: {field: start}}` of the unknowns of `arm`'s top, scale-free: an element at its index of an array of ones."""
    model = study.arrange(configuration, arm)
    top = model.graph[study.TOP]
    values = cx.absolute.valued(model, {cx.Scales: {top.unknowns[0]: cx.Scaling()}}, {Inputs: configuration.state, Start: env.into(configuration.state)}).values
    areas: dict = {}
    for place, problem, u in role_slots(model.graph, Start):
        if problem != study.TOP:
            continue
        segments = study.quantity(u).segments
        area, field = segments[0].name, segments[1].name
        start = np.asarray(values[place], dtype=float)
        if len(segments) == 2:
            areas.setdefault(area, {})[field] = start
        else:
            held = areas.setdefault(area, {}).setdefault(field, np.ones(np.shape(read_at(configuration.state, segments[:2]))))
            held[segments[2].idx] = start
    return areas


def scales_of(name) -> dict:
    configuration = study.load(EXAMPLES / f"{name}.py")
    env = study.solve(*study.build(configuration, "MDA"))
    scales: dict = {}
    for arm in ARMS:
        for area, fields in starts_of(configuration, env, arm).items():
            for field, start in fields.items():
                scale = np.where(np.abs(start) > FLOOR, start, 1.0)
                held = scales.setdefault(area, {})
                if field in held and not np.array_equal(held[field], scale):
                    raise ValueError(f"{name}: .{area}.{field} starts differently in {arm}")
                held[field] = scale
    return {area: {field: scale.tolist() for field, scale in fields.items()} for area, fields in scales.items()}


def main(names) -> None:
    for name in names or [p.stem for p in sorted(EXAMPLES.glob("*.py")) if study.load(p).problem.objectives]:
        (EXAMPLES / f"{name}.scales.json").write_text(json.dumps(scales_of(name), indent=1) + "\n")
        print(name)


if __name__ == "__main__":
    main(sys.argv[1:])
