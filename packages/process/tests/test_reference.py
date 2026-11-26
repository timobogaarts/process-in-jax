"""The reference-data suite of `processax.process`.

One generic module. `reference/*.json` holds, for every contract of the old live-upstream
suite and every one of its samples, the inputs and what upstream PROCESS returned
(`reference/record.py` makes them; upstream is not needed to run this). Per contract:

* `test_values` -- the port against the recorded upstream outputs at the contract's
  tolerance (or declared-deviation bound); a recorded domain error means the port must be
  non-finite there; outputs must be finite otherwise.
* `test_gradients` (marked `gradients`; run with `-m gradients`) -- autodiff of the port against central finite differences of the port
  (PROCESS's relative-step scheme and error bar, the old `gradient_safety`/`gradient_floor`);
  the autodiff gradient must be finite.
* iterative contracts: `test_residual_small`, `test_residual_no_worse_than_upstream`.
* contracts with a declared deviation: `test_declared_deviation_is_real`.
* `test_reference_data_is_complete` -- the structural test.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import pathlib
import sys

import equinox as eqx
import functools
import importlib
import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import refcheck  # noqa: E402
from processax.process.models.pfcoil import REFERENCE_TOPOLOGY, SPHERICAL_TOKAMAK_TOPOLOGY  # noqa: E402

EXPECTED_UPSTREAM_COMMIT = "fd8fb6b2f278aa65385a6e9b36d588a0c4c3d536"
"""The ~/PROCESS commit the data was recorded at. Re-recording is a deliberate change:
record, then update this constant and the counts below."""

EXPECTED_CONTRACTS = 812
EXPECTED_SAMPLES   = 2970

CONTRACTS = {}
AREAS     = {}
for _path in sorted(refcheck.REFERENCE_DIR.glob("*.json")):
    if _path.name == "fixtures.json":
        continue
    _data = refcheck.load_area(_path)
    AREAS[_path.name] = _data["meta"]
    for _key, _rec in _data["contracts"].items():
        CONTRACTS[_key] = _rec

IDS       = sorted(CONTRACTS)
TIER1     = [k for k in IDS if CONTRACTS[k]["tier"] == 1]
TIER2     = [k for k in IDS if CONTRACTS[k]["tier"] == 2]
GRADIENT  = [k for k in TIER1 if CONTRACTS[k]["gradient_tests"]]
DEVIATING = [k for k in TIER1 if CONTRACTS[k]["declared_deviation"] is not None]


def _import(path):
    """`module:qualname` -> object; `adapters:name` is `tests/adapters.py`."""
    module, _, qual = path.partition(":")
    obj = importlib.import_module(module)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


_PF  = "processax.process.models.pfcoil."
_REF = {"topology": REFERENCE_TOPOLOGY}
LAYOUT = {
    _PF + "fields:calculate_cs_peak_fields":                                _REF,
    _PF + "fields:calculate_pf_coil_peak_fields":                           _REF,
    _PF + "geometry:place_cs_filaments":                                    _REF,
    _PF + "geometry:calculate_pf_coil_group_positions":                     {**_REF, "rref": None,
                                                                             "r_pf_outside_tf_is_constant": False},
    _PF + "inductance:calculate_pf_cs_plasma_inductances":                  _REF,
    _PF + "inductance:calculate_pf_plasma_inductances_no_central_solenoid": {"topology": SPHERICAL_TOKAMAK_TOPOLOGY},
    _PF + "masses:calculate_pf_coil_masses":                                _REF,
    _PF + "volt_seconds:calculate_pf_cs_volt_seconds":                      _REF,
    "processax.process.models.power.pf_coil_power:calculate_pf_coil_power_supplies": _REF,
}
"""The PF-coil layout each port's upstream test was written for, as the arguments that state it. A recording holds
numbers and arrays, not a `PFCoilTopology`, so the layout is stated here, per port, rather than as a default on the
function. The group positions also take the reference placement: no generally placed group (no `rref`), and the
outside-TF groups on the D-shaped TF curve."""


def _port(rec):
    fn = _import(rec["port"])
    if rec["port"] in LAYOUT:
        fn = functools.partial(fn, **LAYOUT[rec["port"]])
    if "observe" in rec:  # upstream recorded only these of the function's outputs
        full, keep = fn, tuple(rec["observe"])
        fn = functools.wraps(full)(lambda *a, **k: tuple(full(*a, **k)[i] for i in keep))
    return eqx.filter_jit(fn) if rec["tier"] == 2 else fn


def _kwargs(sample):
    return {k: refcheck.decode(v) for k, v in sample["kwargs"].items()}


def _report(failures_by_sample):
    return "\n".join(f"[{sid}] {msg}" for sid, msgs in failures_by_sample for msg in msgs)


@pytest.mark.parametrize("key", IDS)
def test_values(key):
    """Every sample: the port agrees with the recorded upstream output."""
    rec = CONTRACTS[key]
    port = _port(rec)
    failures = []
    for sample in rec["samples"]:
        if "known_failing" in sample:
            continue  # fails against upstream already in the old suite: test_known_old_failure
        out = port(**_kwargs(sample))
        if rec["tier"] == 2:
            # iterative: no value agreement by construction (see the residual tests)
            value = refcheck.as_array(out)
            msgs = [] if np.all(np.isfinite(value)) else [f"non-finite output: {value}"]
        else:
            msgs = refcheck.check_values(out, sample, rec["tolerance"])
        if msgs:
            failures.append((sample["id"], msgs))
    assert not failures, (
        f"{len(failures)}/{len(rec['samples'])} samples disagree "
        f"(rtol={rec['tolerance']['rtol']:g} atol={rec['tolerance']['atol']:g}):\n"
        + _report(failures)
    )


KNOWN = [(k, s["id"]) for k in TIER1 for s in CONTRACTS[k]["samples"] if "known_failing" in s]


@pytest.mark.xfail(strict=True, reason="disagreed with upstream already in the old suite")
@pytest.mark.parametrize(("key", "sample_id"), KNOWN)
def test_known_old_failure(key, sample_id):
    """Samples that failed value agreement in the old suite, kept visible: if the port
    ever agrees, this XPASSes (strict) and the flag must be removed on re-recording."""
    rec = CONTRACTS[key]
    sample = next(s for s in rec["samples"] if s["id"] == sample_id)
    msgs = refcheck.check_values(_port(rec)(**_kwargs(sample)), sample, rec["tolerance"])
    assert not msgs, "; ".join(msgs)


@pytest.mark.gradients
@pytest.mark.parametrize("key", GRADIENT)
def test_gradients(key):
    """Autodiff of the port matches central finite differences of the port."""
    rec = CONTRACTS[key]
    port = _port(rec)
    failures = []
    for sample in rec["samples"]:
        if sample["domain_error"] is not None:
            continue  # outside upstream's domain: nothing to differentiate
        msgs = refcheck.gradient_failures(
            port,
            port,
            _kwargs(sample),
            tuple(rec["static_argnames"]),
            rec["epsfcn"],
            rec["gradient_safety"],
            rec["gradient_floor"],
            source="port_fd",
            names=sample.get("diff_argnames"),
        )
        if msgs:
            failures.append((sample["id"], msgs))
    assert not failures, (
        f"gradient mismatch vs finite difference of the port (epsfcn={rec['epsfcn']:g}):\n"
        + _report(failures)
    )


@pytest.mark.parametrize("key", DEVIATING)
def test_declared_deviation_is_real(key):
    """A declared deviation is exercised: some sample disagrees at the base tolerance."""
    rec = CONTRACTS[key]
    assert rec["declared_deviation"]["reason"].strip(), "a declared deviation must say why"
    assert rec["declared_deviation"]["record"].strip(), "a declared deviation must cite a record"
    port = _port(rec)
    base = rec["value_tolerance"]
    for sample in rec["samples"]:
        if sample["domain_error"] is not None:
            continue
        actual = refcheck.as_array(port(**_kwargs(sample)))
        expected = np.asarray(sample["expected"], dtype=float)
        if actual.shape == expected.shape and refcheck.mismatches(
            actual, expected, base["rtol"], base["atol"]
        ):
            return
    pytest.fail(
        f"{key} declares a deviation ({rec['declared_deviation']['reason']}) but no sample "
        f"disagrees with upstream by more than rtol={base['rtol']:g} atol={base['atol']:g}: "
        f"a declared deviation never exercised is a loosened tolerance wearing a label"
    )


@pytest.mark.parametrize("key", TIER2)
def test_residual_small(key):
    """The port's answer solves the unit's defining equations."""
    rec = CONTRACTS[key]
    port, residual = _port(rec), _import(rec["residual"])
    tol = rec["residual_tolerance"]
    failures = []
    for sample in rec["samples"]:
        kwargs = _kwargs(sample)
        res = refcheck.as_array(residual(port(**kwargs), **kwargs))
        if refcheck.mismatches(res, np.zeros_like(res), tol["rtol"], tol["atol"]):
            failures.append((sample["id"], [f"residual not small (atol={tol['atol']:g}): {res}"]))
    assert not failures, _report(failures)


@pytest.mark.parametrize("key", TIER2)
def test_residual_no_worse_than_upstream(key):
    """The port is at least as converged as upstream was at its own stopping point."""
    rec = CONTRACTS[key]
    port, residual = _port(rec), _import(rec["residual"])
    failures = []
    for sample in rec["samples"]:
        kwargs = _kwargs(sample)
        ours = np.linalg.norm(refcheck.as_array(residual(port(**kwargs), **kwargs)))
        theirs = np.linalg.norm(np.asarray(sample["residual"], dtype=float))
        if not ours <= theirs * (1 + 1e-9):
            failures.append(
                (sample["id"], [f"port residual {ours:g} is worse than upstream's {theirs:g}"])
            )
    assert not failures, _report(failures)


def test_reference_data_is_complete():
    """Every contract has an importable port, a tolerance and the pinned upstream commit."""
    assert len(CONTRACTS) == EXPECTED_CONTRACTS, (
        f"{len(CONTRACTS)} contracts recorded, {EXPECTED_CONTRACTS} expected"
    )
    for name, meta in AREAS.items():
        assert meta["upstream_commit"] == EXPECTED_UPSTREAM_COMMIT, name
    assert (refcheck.REFERENCE_DIR / "fixtures.json").is_file()
    problems = []
    for key, rec in CONTRACTS.items():
        if rec["upstream_commit"] != EXPECTED_UPSTREAM_COMMIT:
            problems.append(f"{key}: recorded at {rec['upstream_commit']}")
        old = rec["old_id"].replace(".py::", "::")
        if key != old and not key.startswith(old + "::"):  # a converted contract: `<old>::<function>-><outputs>`
            problems.append(f"{key}: old_id {rec['old_id']}")
        try:
            fn = _import(rec["port"])
            assert callable(fn)
            if rec["tier"] == 2:
                assert callable(_import(rec["residual"]))
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{key}: port {rec['port']} does not import: {exc!r}")
        tol = rec["tolerance"] if rec["tier"] == 1 else rec["residual_tolerance"]
        if not (tol["rtol"] >= 0 and tol["atol"] >= 0 and tol["reason"].strip()):
            problems.append(f"{key}: bad tolerance {tol}")
        if rec["tier"] == 1 and not (
            rec["epsfcn"] > 0 and rec["gradient_safety"] > 0 and rec["gradient_floor"] >= 0
        ):
            problems.append(f"{key}: bad gradient settings")
        if not rec["samples"]:
            problems.append(f"{key}: no samples")
        for s in rec["samples"]:
            if (s["expected"] is None) == (s["domain_error"] is None) and rec["tier"] == 1:
                problems.append(f"{key} {s['id']}: neither or both of expected/domain_error")
            if rec["tier"] == 2 and "residual" not in s:
                problems.append(f"{key} {s['id']}: no recorded residual")
    assert not problems, "\n".join(problems)
    assert sum(len(r["samples"]) for r in CONTRACTS.values()) == EXPECTED_SAMPLES
