"""Each machine of `examples/`, solved cold, against `machines_pin.txt`.

`test_mda` evaluates every machine at its own design (the MDA) and checks its objective, largest equality residual and smallest
inequality. `test_arms` (marked `slow`; run with `-m slow`) solves every arm the pin has a row for: MDA, then MDF, IDF and SAND.
"""

import json
import math
import os
import shutil

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest
from cottax.relational import Max

from processax.process import study, values
from processax.process.graphs.constraints import MERIT, held

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
COLUMNS  = ("machine", "arm", "status", "iterations", "objf", "max_eq", "min_ie")


def read_pin() -> dict:
    """`{(machine, arm): {column: value}}`; `-` is `None`."""
    pin = {}
    for line in (Path(__file__).with_name("machines_pin.txt")).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            row = dict(zip(COLUMNS, line.split(), strict=True))
            for key in ("objf", "max_eq", "min_ie"):
                row[key] = None if row[key] == "-" else float(row[key])
            pin[row["machine"], row["arm"]] = row
    return pin


PIN      = read_pin()
MACHINES = list(dict.fromkeys(name for name, _ in PIN))
ENV: dict = {}  # the one machine's MDA: holding every machine's compiled programs at once has crashed XLA


def conditions(configuration, out) -> dict:
    """`objf`, `max_eq` and `min_ie` off a run's values."""
    number = lambda c: float(np.asarray(out[held(c)]))  # noqa: E731
    equalities = [number(c) for c in configuration.equalities]
    inequalities = [number(c) for c in configuration.inequalities]
    objf = None
    if configuration.problem.objectives:
        merit = float(np.asarray(out[MERIT]))
        objf = -merit if configuration.problem.objectives[0].sense is Max else merit
    return {"objf": objf, "max_eq": max(map(abs, equalities)) if equalities else 0.0, "min_ie": min(inequalities) if inequalities else None}


def solve(name, arm):
    """The answer of `arm` for machine `name`: `status` and, for an MDA, `objf`, `max_eq` and `min_ie`; else `objf`."""
    configuration = study.load(EXAMPLES / f"{name}.py")
    if name not in ENV:
        ENV.clear()
        jax.clear_caches()
        ENV[name] = study.solve(*study.build(configuration, "MDA"))
    if arm == "MDA":
        ENV[name].into(configuration.state)  # every place a run writes is one the state's pytree reaches
        return {"status": "evaluated", **conditions(configuration, ENV[name])}
    trace: list = []  # the objective at each iterate of VMCON
    graph, inputs = study.build(configuration, arm, ENV[name], callback=lambda i, result, x, convergence: trace.append(float(np.asarray(result.f))))
    try:
        out = study.solve(graph, inputs)
    except eqx.EquinoxRuntimeError:  # cottax's Newton raises when it does not converge: the row says so
        if configuration.problem.objectives:
            raise
        return {"status": "not-converged", "objf": None}
    return {"status": "converged", **conditions(configuration, out), **({"objf": trace[-1]} if trace else {})}


def check(name, arm):
    got, pinned = solve(name, arm), PIN[name, arm]
    assert got["status"] == pinned["status"], (got, pinned)
    for key in ("objf", "max_eq", "min_ie") if arm == "MDA" else ("objf",):
        same = got[key] is None if pinned[key] is None else got[key] is not None and math.isclose(got[key], pinned[key], rel_tol=1e-6, abs_tol=1e-12)
        assert same, (key, got[key], pinned[key])


@pytest.mark.parametrize("name", MACHINES)
def test_a_machine_states_what_it_runs_on(name):
    """Nothing a graph reads is left without a value, and nothing stated goes unread under every arm."""
    assert study.audit(EXAMPLES / f"{name}.py") == ((), [], [])


def test_what_a_machine_states_for_nothing_is_found(tmp_path):
    """A value nothing reads, and one a node computes, written into a machine's file."""
    for suffix in (".py", ".json", ".scales.json"):
        shutil.copy(EXAMPLES / f"helias_5b{suffix}", tmp_path / f"helias_5b{suffix}")
    file = tmp_path / "helias_5b.json"
    stated = json.loads(file.read_text())
    stated.setdefault("build", {})["dz_shld_upper"] = 1.0
    stated.setdefault("fwbs", {})["qnuc"] = 1.0
    file.write_text(json.dumps(stated))
    missing, unread, overwritten = study.audit(tmp_path / "helias_5b.py")
    assert (missing, [str(p) for p in unread], [str(p) for p in overwritten]) == ((), [".build.dz_shld_upper"], [".fwbs.qnuc"])


def test_a_value_at_no_place_is_refused(tmp_path):
    (tmp_path / "typo.json").write_text('{"physics": {"hfactt": 1.0}}')
    with pytest.raises(AttributeError, match="hfactt"):
        values.stated(values.defaults(), tmp_path / "typo.json")


def test_a_value_given_twice_is_refused(tmp_path):
    from cottax.assemblies.jax import V

    (tmp_path / "twice.json").write_text('{"physics": {"hfact": 1.0}}')
    with pytest.raises(ValueError, match=r"\.physics\.hfact"):
        values.overrides(tmp_path / "twice.json", {V.physics.hfact: 1.2})
    (tmp_path / "repeated.json").write_text('{"physics": {"hfact": 1.0, "hfact": 1.2}}')
    with pytest.raises(ValueError, match="repeated.*hfact"):
        values.overrides(tmp_path / "repeated.json")


def test_defaults_are_current():
    """`process_defaults.pkl` is what `tools/defaults.py` makes of the readable data."""
    import importlib.util
    import pickle

    spec = importlib.util.spec_from_file_location("defaults_tool", EXAMPLES.parent / "tools" / "defaults.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    fresh, held = jax.tree_util.tree_flatten_with_path(tool.defaults())[0], jax.tree_util.tree_flatten_with_path(values.defaults())[0]
    assert [path for path, _ in fresh] == [path for path, _ in held]
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(fresh, held, strict=True))


@pytest.mark.parametrize("name", MACHINES)
def test_mda(name):
    check(name, "MDA")


@pytest.mark.slow
@pytest.mark.parametrize(("name", "arm"), list(PIN), ids=[f"{n}-{a}" for n, a in PIN])
def test_arms(name, arm):
    check(name, arm)


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.py")), ids=lambda p: p.stem)
def test_quench_helium_is_the_machines(path):
    """A machine states the quench helium computed for its own helium and maximum quench temperatures, and states none if there is no such value."""
    from processax.process.models.tfcoil import quench_helium

    tfcoil = study.load(path).state.tfcoil
    temperatures = (float(tfcoil.tftmp), float(tfcoil.temp_tf_conductor_quench_max))
    names = [name for name, pair in quench_helium.TEMPERATURES.items() if pair == temperatures]
    stated = getattr(tfcoil, "quench_helium", None)
    assert stated is (getattr(quench_helium, names[0]) if names else None)


def _superconductor_variants():
    """`{id(node): (coil, model)}` of the variant nodes that model one superconductor: the coil from the name's prefix (`CS`, `PF`,
    else the TF coils), the model (a `superconductors_data` name) from the critical-surface model the name spells."""
    import importlib
    import re

    from processax.process.models.stellarator.coils.superconductors import SuperconductorModel

    spelled = {model.name.replace("_", "").lower(): model.name for model in SuperconductorModel}
    modules = ("tfcoil.superconducting", "tfcoil.croco", "pfcoil.superconductor", "stellarator.coils.calculate")
    out = {}
    for module in modules:
        for name, node in vars(importlib.import_module(f"processax.process.graphs.{module}")).items():
            model = next((m for s, m in spelled.items() if s in name.lower()), None)
            if model is not None and hasattr(node, "fn"):
                coil = "cs_superconductor" if name.startswith("CS") else "superconductor"
                out[id(node)] = (("pf_coil" if re.match("CS|PF", name) else "tfcoil", coil), model)
    return out


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.py")), ids=lambda p: p.stem)
def test_superconductors_are_the_machines(path):
    """Each superconductor a machine states is the one whose critical surface its nodes model."""
    from processax.process.models import superconductors_data

    configuration = study.load(path)
    variants = _superconductor_variants()
    used = set()

    def walk(x):
        if id(x) in variants:
            used.add(variants[id(x)])
        elif hasattr(x, "__dataclass_fields__"):
            for field in x.__dataclass_fields__:
                walk(getattr(x, field, None))
        elif isinstance(x, tuple | list):
            for y in x:
                walk(y)

    walk(configuration.machine)
    assert used, "no superconductor variant found"
    for (area, coil), model in used:
        assert getattr(getattr(configuration.state, area), coil) is getattr(superconductors_data, model), (area, coil, model)
