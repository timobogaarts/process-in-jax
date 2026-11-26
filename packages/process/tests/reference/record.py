"""Record the reference data of the `processax.process` test suite from upstream PROCESS.

NOT collected by pytest. Run from the PROCESS checkout, which supplies both `process`
(upstream) and `functional_process` (the old live-contract suite):

    cd ~/PROCESS
    JAX_PLATFORMS=cpu ~/processax/.venv/bin/python \
        ~/processax/packages/process/tests/reference/record.py [options]

For every old contract (`functional_process/tests/models/**`, `PortContract` subclasses) and
every sample (file samples plus the default seed-0 fuzz draw, as the old conftest
parametrised them) it calls upstream's `reference(**kwargs)` and stores the inputs, the
outputs (flat float64, exactly as the old `_as_array` flattened them) or a domain-error flag
and, for the iterative contracts, upstream's residual. Per contract it stores the port as an
importable path in `processax.process` terms (or an adapter in `tests/adapters.py`) and the
old tolerance / declared deviation / gradient settings.

Safety: before writing, the OLD port is evaluated on every sample and checked against the
freshly recorded values with the old value-agreement semantics; the recorder refuses to write
if a contract not listed in `--known-failures` fails. The old gradient agreement (port AD vs
upstream finite difference) is run as a one-off report (`--no-gradients` skips it).
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
import copy
import datetime
import importlib
import inspect
import json
import multiprocessing as mp
import pathlib
import subprocess
import sys
import time
import traceback

HERE  = pathlib.Path(__file__).resolve().parent
TESTS = HERE.parent
sys.path.insert(0, str(TESTS))

import numpy as np  # noqa: E402

import refcheck  # noqa: E402

UPSTREAM           = pathlib.Path("~/PROCESS").expanduser()
MODELS_ROOT        = UPSTREAM / "functional_process" / "tests" / "models"
OLD_MODELS         = "functional_process.models"
NEW_MODELS         = "processax.process.models"
DEFAULT_FUZZ_COUNT = 1
DEFAULT_FUZZ_SEED  = 0

ADAPTER_NAMES = {
    # old `ported` that is a method / closure -> its name in `tests/adapters.py`
    "TestAvail2": "ported_avail_2",
    "TestAvailSt": "ported_avail_st",
    "TestTemperatureMarginIterNb3sn": "ported_margin_iter_nb3sn",
    "TestTemperatureMarginWstNb3sn": "ported_margin_wst_nb3sn",
    "TestTemperatureMarginOldLubellNbti": "ported_margin_old_lubell_nbti",
}
RESIDUAL_ADAPTERS = {
    "TestSolveDuctDiameter": "residual_duct_diameter",
    "TestVacuumPumpingOld": "residual_vacuum_pumping_old",
    "TestVacuumPumpingOldFromFields": "residual_vacuum_pumping_old",
    "TestWindingPackTotalSize": "residual_winding_pack_total_size",
    "TestIntersect": "residual_intersect",
}


# ---- enumerating the old contracts ---------------------------------------------------


def contract_ids():
    """`[(module name, class name, old id)]` of every old `PortContract` test class."""
    from functional_process.tests._harness.contracts import PortContract  # noqa: PLC0415

    out = []
    for f in sorted(MODELS_ROOT.rglob("test_*.py")):
        rel = f.relative_to(MODELS_ROOT)
        module = "functional_process.tests.models." + ".".join(rel.with_suffix("").parts)
        m = importlib.import_module(module)
        for name, cls in vars(m).items():
            if (
                inspect.isclass(cls)
                and issubclass(cls, PortContract)
                and name.startswith("Test")
                and cls.__module__ == module
            ):
                out.append((module, name, f"{rel.as_posix()}::{name}"))
    return out


def all_samples(cls):
    """The samples the old conftest parametrised `cls` with (file/legacy + default fuzz)."""
    from functional_process.tests._harness.fuzz_domain import bounds_for  # noqa: PLC0415
    from functional_process.tests._harness.sampling import fuzz_samples  # noqa: PLC0415

    samples = list(getattr(cls, "samples", ()))
    declared = getattr(cls, "fuzz_bounds", None) or {}
    fixed = getattr(cls, "fuzz_fixed", None) or {}
    if getattr(cls, "fuzz", False):
        names = dict.fromkeys(
            list(declared) + [k for s in samples for k in s.kwargs if k not in fixed]
        )
    else:
        names = dict.fromkeys(declared)
    if names and DEFAULT_FUZZ_COUNT:
        samples += fuzz_samples(
            bounds_for(names, declared),
            DEFAULT_FUZZ_COUNT,
            DEFAULT_FUZZ_SEED,
            fixed=getattr(cls, "fuzz_fixed", None),
        )
    return samples


# ---- port paths ----------------------------------------------------------------------


def unwrap(fn):
    """The function under a staticmethod / `eqx.filter_jit` / `jax.jit` wrapper."""
    if isinstance(fn, staticmethod):
        fn = fn.__func__
    for _ in range(5):
        inner = getattr(fn, "__wrapped__", None) or getattr(fn, "_fun", None)
        if inner is None:
            break
        fn = inner
    return fn


def port_path(fn, cls_name, adapter_map, adapters):
    """`module:qualname` of the new-package function equivalent to the old port `fn`."""
    fn = unwrap(fn)
    module = getattr(fn, "__module__", "") or ""
    if module.startswith(OLD_MODELS + ".") and fn.__qualname__ == fn.__name__:
        return f"{NEW_MODELS}{module[len(OLD_MODELS):]}:{fn.__qualname__}"
    name = adapter_map.get(cls_name, fn.__name__)
    if not hasattr(adapters, name):
        raise LookupError(f"{cls_name}: no adapter {name!r} in tests/adapters.py ({module}.{fn.__qualname__})")
    return f"adapters:{name}"


def resolves(path):
    """Whether `path` imports in the new package (None if so, else the error)."""
    module, _, qual = path.partition(":")
    try:
        obj = importlib.import_module(module)
        for part in qual.split("."):
            obj = getattr(obj, part)
        if not callable(obj):
            return "not callable"
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def tol_dict(tol):
    return {"rtol": float(tol.rtol), "atol": float(tol.atol), "reason": tol.reason}


# ---- one contract --------------------------------------------------------------------


def record_contract(task):
    """Worker: record one contract. Returns `(record, report)`."""
    module, name, old_id, with_gradients, commit, is_known = task
    t0 = time.time()
    report = {"old_id": old_id, "failures": [], "gradient": None, "errors": [], "fixtures": {}}
    try:
        return _record_contract(module, name, old_id, with_gradients, commit, is_known, report, t0)
    except Exception:  # noqa: BLE001
        report["errors"].append("recorder crashed: " + traceback.format_exc())
        report["seconds"] = time.time() - t0
        return None, report


def _record_contract(module, name, old_id, with_gradients, commit, is_known, report, t0):
    import adapters  # noqa: PLC0415
    from functional_process.tests._harness.contracts import Tier1Contract, Tier2Contract  # noqa: PLC0415

    cls = getattr(importlib.import_module(module), name)
    tier = 1 if issubclass(cls, Tier1Contract) else 2 if issubclass(cls, Tier2Contract) else 0
    reference, ported = cls.reference, cls.ported
    static = tuple(cls.static_argnames)

    path = port_path(cls.__dict__.get("ported", ported), name, ADAPTER_NAMES, adapters)
    unresolved = resolves(path)
    if unresolved:
        report["errors"].append(f"port {path} does not resolve in the new package: {unresolved}")

    rec = {
        "old_id": old_id,
        "tier": tier,
        "port": path,
        "static_argnames": list(static),
        "upstream_commit": commit,
    }
    if tier == 1:
        deviation = cls.declared_deviation
        base = cls.value_tolerance
        effective = base if deviation is None else deviation.bound
        rec.update(
            value_tolerance=tol_dict(base),
            tolerance=tol_dict(effective),
            declared_deviation=None
            if deviation is None
            else {"reason": deviation.reason, "record": deviation.record},
            epsfcn=float(cls.epsfcn),
            gradient_safety=float(cls.gradient_safety),
            gradient_floor=float(cls.gradient_floor),
            gradient_tests=True,
            domain_errors=[
                f"{e.__module__}.{e.__qualname__}" for e in cls.reference_domain_errors
            ],
        )
        domain_errors = tuple(cls.reference_domain_errors)
    else:
        res_path = port_path(cls.residual, name, RESIDUAL_ADAPTERS, adapters)
        res_unresolved = resolves(res_path)
        if res_unresolved:
            report["errors"].append(f"residual {res_path} does not resolve: {res_unresolved}")
        rec.update(
            residual=res_path,
            residual_tolerance=tol_dict(cls.residual_tolerance),
            gradient_tests=False,
            domain_errors=[],
        )
        domain_errors = ()

    samples_out = []
    gradient_total = gradient_bad = gradient_err = 0
    for sample in all_samples(cls):
        kwargs = dict(sample.kwargs)
        enc = {k: refcheck.encode(v) for k, v in kwargs.items()}
        decoded = {k: refcheck.decode(json.loads(json.dumps(v))) for k, v in enc.items()}
        for k, v in kwargs.items():
            if not refcheck.same(decoded[k], v):
                raise ValueError(f"{old_id} {sample.id}: input {k!r} does not round-trip")
        srec = {
            "id": sample.id,
            "kwargs": enc,
            "expected": None,
            "domain_error": None,
        }

        if tier == 1:
            names = tuple(cls.diff_argnames(sample))
            if names != refcheck.diff_argnames(kwargs, static):
                srec["diff_argnames"] = list(names)  # a per-sample override of the default
        # --- upstream
        try:
            expected = refcheck.as_array(reference(**copy.deepcopy(kwargs)))
            srec["expected"] = expected.tolist()
        except domain_errors as exc:
            srec["domain_error"] = f"{type(exc).__name__}: {exc}"[:300]
        except Exception as exc:  # noqa: BLE001
            report["failures"].append(
                (sample.id, "reference-error", f"{type(exc).__name__}: {str(exc)[:300]}")
            )
            continue

        if tier == 2:
            try:
                ref_solution = reference(**copy.deepcopy(kwargs))
                srec["residual"] = refcheck.as_array(
                    cls.residual(ref_solution, **copy.deepcopy(kwargs))
                ).tolist()
            except Exception as exc:  # noqa: BLE001
                report["failures"].append(
                    (sample.id, "reference-residual-error", f"{type(exc).__name__}: {str(exc)[:300]}")
                )
                continue

        # --- fixtures the port side cannot compute any more
        if name == "TestJTfWpQuenchHeatMax":
            from functional_process.models.tfcoil.quench import (  # noqa: PLC0415
                helium_properties_at_quench_nodes,
            )

            den, cp = helium_properties_at_quench_nodes(
                temp_he_peak=kwargs["temp_he_peak"], temp_quench_max=kwargs["temp_quench_max"]
            )
            key = f"{kwargs['temp_he_peak']!r}|{kwargs['temp_quench_max']!r}"
            report["fixtures"].setdefault("helium_properties_at_quench_nodes", {})[key] = {
                "den": [float(v) for v in den],
                "cp": [float(v) for v in cp],
            }

        samples_out.append(srec)

        # --- SAFETY: the OLD port against what was just recorded, old semantics
        try:
            if tier == 1:
                actual = ported(**copy.deepcopy(kwargs))
                fails = refcheck.check_values(actual, srec, rec["tolerance"])
                if fails:
                    report["failures"].append((sample.id, "value", "; ".join(fails[:4])))
                    if is_known:
                        srec["known_failing"] = fails[0][:200]
            else:
                solution = ported(**copy.deepcopy(kwargs))
                res = refcheck.as_array(cls.residual(solution, **copy.deepcopy(kwargs)))
                bad = refcheck.mismatches(
                    res, np.zeros_like(res), cls.residual_tolerance.rtol, cls.residual_tolerance.atol
                )
                if bad:
                    report["failures"].append((sample.id, "residual-small", f"{res}"))
                ref_norm = np.linalg.norm(np.asarray(srec["residual"]))
                if not np.linalg.norm(res) <= ref_norm * (1 + 1e-9):
                    report["failures"].append(
                        (sample.id, "residual-no-worse", f"{np.linalg.norm(res):g} > {ref_norm:g}")
                    )
        except Exception as exc:  # noqa: BLE001
            report["failures"].append((sample.id, "port-error", f"{type(exc).__name__}: {str(exc)[:300]}"))
            continue

        # --- one-off: old gradient agreement, port AD vs upstream FD
        if with_gradients and tier == 1 and srec["domain_error"] is None:
            gradient_total += 1
            try:
                fails = refcheck.gradient_failures(
                    ported, reference, kwargs, static, cls.epsfcn,
                    cls.gradient_safety, cls.gradient_floor, source="process_fd",
                    names=srec.get("diff_argnames"),
                )
                if fails:
                    gradient_bad += 1
                    report["failures"].append((sample.id, "gradient", fails[0][:300]))
            except Exception as exc:  # noqa: BLE001
                gradient_err += 1
                report["failures"].append((sample.id, "gradient-error", f"{type(exc).__name__}: {str(exc)[:200]}"))

    rec["samples"] = samples_out
    report["gradient"] = (gradient_total, gradient_bad, gradient_err)
    report["n_samples"] = len(samples_out)
    report["seconds"] = time.time() - t0
    return rec, report


# ---- writing -------------------------------------------------------------------------


def area_of(old_id):
    parts = old_id.split("::")[0].split("/")
    return parts[0] if len(parts) > 1 else "plant"


def dump_area(path, meta, contracts):
    """One JSON file: meta, then one contract per entry, one sample per line."""
    lines = ['{"meta": ' + json.dumps(meta) + ',', '"contracts": {']
    items = []
    for cid, rec in contracts.items():
        head = {k: v for k, v in rec.items() if k != "samples"}
        text = json.dumps({"id": cid, **head})[:-1]
        sam = ",\n".join(json.dumps(s, separators=(",", ":")) for s in rec["samples"])
        items.append(json.dumps(cid) + ": " + text + ', "samples": [\n' + sam + "\n]}")
    lines.append(",\n".join(items))
    lines.append("}}")
    pathlib.Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--area", default=None,
                    help="record only this area (physics, tfcoil, ..., plant); writes only its file")
    ap.add_argument("--only", default=None, help="substring of the old id; writes nothing")
    ap.add_argument("--no-gradients", action="store_true")
    ap.add_argument("--known-failures", default=None,
                    help="JSON list of old ids that fail in the old suite (they do not block writing)")
    args = ap.parse_args()

    if pathlib.Path.cwd().resolve() != UPSTREAM.resolve():
        sys.exit("run from ~/PROCESS (upstream and functional_process import from there)")
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--porcelain"], text=True).strip()
    if dirty:
        print("WARNING: upstream working tree is dirty:\n" + dirty[:500])

    ids = contract_ids()
    if args.only:
        ids = [i for i in ids if args.only in i[2]]
    if args.area:
        ids = [i for i in ids if area_of(i[2]) == args.area]
    print(f"{len(ids)} contracts; upstream {commit}")
    known = set(json.loads(pathlib.Path(args.known_failures).read_text())) if args.known_failures else set()
    tasks = [(m, n, i, not args.no_gradients, commit, i in known) for m, n, i in ids]

    t0 = time.time()
    results = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.jobs) as pool:
        for k, (rec, report) in enumerate(pool.imap_unordered(record_contract, tasks), 1):
            results.append((rec, report))
            flag = "" if not (report["failures"] or report["errors"]) else "  <-- " + (
                report["errors"][0][:80] if report["errors"] else report["failures"][0][1])
            print(f"[{k}/{len(tasks)}] {report['old_id']} {report.get('n_samples', '-')} samples "
                  f"{report['seconds']:.1f}s{flag}", flush=True)

    blocking, crashed = [], []
    gradient_summary = {"checked": 0, "bad": 0, "error": 0, "contracts_bad": []}
    for rec, report in results:
        for e in report["errors"]:
            crashed.append((report["old_id"], e))
        for sid, kind, msg in report["failures"]:
            if kind.startswith("gradient"):
                continue
            if report["old_id"] not in known:
                blocking.append((report["old_id"], sid, kind, msg))
        t, b, e = report["gradient"] or (0, 0, 0)
        gradient_summary["checked"] += t
        gradient_summary["bad"] += b
        gradient_summary["error"] += e
        if b or e:
            gradient_summary["contracts_bad"].append((report["old_id"], t, b, e))

    print("\n=== summary ===")
    print(f"contracts recorded: {sum(r is not None for r, _ in results)} / {len(tasks)}")
    print(f"samples recorded: {sum(len(r['samples']) for r, _ in results if r)}")
    print(f"one-off gradient agreement (old semantics, port AD vs upstream FD): "
          f"{gradient_summary['checked']} samples checked, {gradient_summary['bad']} disagree, "
          f"{gradient_summary['error']} errored")
    for cid, t, b, e in sorted(gradient_summary["contracts_bad"]):
        print(f"   {cid}: {b}/{t} disagree, {e} error")
    for rec, report in results:
        for sid, kind, msg in report["failures"]:
            if kind.startswith("gradient"):
                print(f"   [{kind}] {report['old_id']} {sid}: {msg[:200]}")
    for cid, e in crashed:
        print(f"ERROR {cid}: {e[:400]}")
    for item in blocking:
        print("BLOCKING (would fail the old suite, not in known failures):", item)
    print(f"elapsed {time.time() - t0:.0f}s")

    if args.only:
        print("--only given: nothing written")
        return
    if blocking or crashed:
        sys.exit("REFUSING TO WRITE: see ERROR / BLOCKING lines above")

    out = pathlib.Path(args.out)
    meta = {
        "upstream_commit": commit,
        "recorded": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "fuzz": {"count": DEFAULT_FUZZ_COUNT, "seed": DEFAULT_FUZZ_SEED},
        "recorder": "tests/reference/record.py",
    }
    by_area = {}
    for rec, report in sorted(((r, p) for r, p in results if r), key=lambda x: x[0]["old_id"]):
        rec = dict(rec)
        if report["old_id"] in known:
            rec["known_failing_in_old_suite"] = True
        by_area.setdefault(area_of(rec["old_id"]), {})[contract_key(rec["old_id"])] = rec
    if not args.area:
        for stale in out.glob("*.json"):
            if stale.name != "fixtures.json":
                stale.unlink()
    for area, contracts in by_area.items():
        dump_area(out / f"{area}.json", meta, contracts)
    fixtures = {}
    old_fixtures = out / "fixtures.json"
    if old_fixtures.is_file():
        fixtures = json.loads(old_fixtures.read_text())
    for _, report in results:
        for k, v in report["fixtures"].items():
            fixtures.setdefault(k, {}).update(v)
    (out / "fixtures.json").write_text(json.dumps(fixtures, indent=1) + "\n")
    print(f"wrote {len(by_area)} area files + fixtures.json to {out}")


def contract_key(old_id):
    """`physics/test_physics.py::TestX` -> `physics/test_physics::TestX`."""
    return old_id.replace(".py::", "::")


if __name__ == "__main__":
    main()
