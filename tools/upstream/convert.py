"""Turn upstream-shaped reference contracts into contracts of processax's own functions.

An upstream contract records `run()`-shaped composites: upstream's inputs (switches among them) and a tuple of outputs.
A split (`splits.py`) names those outputs and says which of our functions each sample is evidence for: per call, the
function, where each argument comes from (an input, a named output, a derived value or a constant) and which named
outputs it returns, and the switch values the call applies under. Each call becomes a contract
`<old key>::<function>-><outputs>` whose samples are the old ones it applies to, with our argument names and expected values; the
old contract is removed. Values are not recomputed: the expected values are upstream's.

The leaf structure of an old contract's output (to cut the flat expected array into named outputs) comes from its old
port, evaluated once per contract on its first sample, so run this while the old port (an adapter) still exists:

    JAX_PLATFORMS=cpu ~/processax/.venv/bin/python ~/processax/tools/upstream/convert.py [contract keys...]
"""
from __future__ import annotations

import importlib
import inspect
import json
import pathlib
import sys

import jax
import numpy as np

REPO  = pathlib.Path(__file__).resolve().parents[2]
TESTS = REPO / "packages/process/tests"
sys.path[:0] = [str(TESTS), str(pathlib.Path(__file__).parent)]

import refcheck  # noqa: E402
from splits import SPLITS  # noqa: E402

for _area in sorted(pathlib.Path(__file__).parent.glob("splits_*.py")):  # per-area split modules
    SPLITS.update(importlib.import_module(_area.stem).SPLITS)


def _import(path):
    module, _, qual = path.partition(":")
    obj = importlib.import_module(module)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


def _sizes(port, kwargs):
    """Leaf sizes of each top-level output of `port`."""
    out = port(**kwargs)
    out = out if isinstance(out, tuple) else (out,)
    return [sum(np.size(leaf) for leaf in jax.tree.leaves(o)) for o in out]


def _named(expected, names, sizes):
    assert len(names) == len(sizes), (names, sizes)
    flat, out, i = np.asarray(expected, dtype=float), {}, 0
    for name, n in zip(names, sizes):
        out[name] = flat[i:i + n] if n != 1 else float(flat[i])
        i += n
    assert i == flat.size, (i, flat.size)
    return out


def _value(src, env):
    if callable(src):
        return src(env)
    if isinstance(src, str):
        return env[src]
    return src  # a constant


def convert(key, rec):
    split   = SPLITS[key]
    kwargs0 = {k: refcheck.decode(v) for k, v in rec["samples"][0]["kwargs"].items()}
    sizes   = _sizes(_import(rec["port"]), kwargs0)
    if "observe" in rec:  # the recorded outputs are these of the port's
        sizes = [sizes[i] for i in rec["observe"]]
    new     = {}
    for call in split.calls:
        fn       = call.fn
        name     = fn.rpartition(":")[2]
        params   = list(inspect.signature(_import(fn)).parameters)
        samples  = []
        for s in rec["samples"]:
            inputs = {k: refcheck.decode(v) for k, v in s["kwargs"].items()}
            if any(inputs[k] not in (v if hasattr(v, "__contains__") else (v,)) for k, v in call.when.items()):
                continue
            env = dict(inputs)
            if s["domain_error"] is None:
                env.update(_named(s["expected"], split.outputs, sizes))
            if s["domain_error"] is None:
                for k, f in split.derived.items():
                    env[k] = f(env)
            try:
                kwargs = {p: _value(call.args.get(p, p), env) for p in params}
            except KeyError:
                continue  # a domain-error sample whose arguments are outputs: no evidence for this call
            expected = None if s["domain_error"] is not None else [
                float(x) for o in call.out for x in np.ravel(env[o])]
            samples.append({**s, "kwargs": {k: refcheck.encode(v) for k, v in kwargs.items()},
                            "expected": expected})
        if samples:
            # integer arguments (counts, upstream switches used as indices) are static, as the old ports' were
            static = [p for p in params if all(isinstance(refcheck.decode(s["kwargs"][p]), (int, np.integer))
                                               for s in samples)]
            cid = f"{key}::{name}->{','.join(call.out)}" + "".join(f"[{k}={v}]" for k, v in call.when.items())
            # a contract of a converted contract is keyed under the recorded test, not under the old function
            cid = rec["old_id"].replace(".py::", "::") + "::" + cid.rsplit("::", 1)[1]
            new[cid] = {**{k: v for k, v in rec.items() if k != "observe"}, "id": cid, "port": fn,
                        "static_argnames": static, "samples": samples}
            if call.residual:
                new[cid] = _iterative(new[cid], call)
    return new


ITERATIVE_TOLERANCE = {"rtol": 0.0, "atol": 1e-8, "reason": "absolute, physical: a converged driver should zero its own residual"}


def _iterative(rec, call):
    """`rec` as an iterative contract: a solve checked on its defining equation; each sample records the equation at upstream's answer."""
    residual = _import(call.residual)
    samples  = []
    for s in rec["samples"]:
        kwargs = {k: refcheck.decode(v) for k, v in s["kwargs"].items()}
        solution = s["expected"][0] if len(s["expected"]) == 1 else np.asarray(s["expected"])
        samples.append({**s, "residual": [float(x) for x in np.ravel(residual(solution, **kwargs))]})
    head = {k: v for k, v in rec.items() if k not in ("tolerance", "value_tolerance", "epsfcn", "gradient_safety", "gradient_floor", "declared_deviation")}
    return {**head, "tier": 2, "residual": call.residual, "residual_tolerance": ITERATIVE_TOLERANCE, "gradient_tests": False, "samples": samples}


def main(keys):
    for path in sorted((TESTS / "reference").glob("*.json")):
        if path.name == "fixtures.json":
            continue
        data = json.loads(path.read_text())
        todo = [k for k in data["contracts"] if k in SPLITS and (not keys or k in keys)]
        if not todo:
            continue
        for key in todo:
            rec = data["contracts"][key] if SPLITS[key].keep else data["contracts"].pop(key)
            new = convert(key, rec)
            for cid, r in new.items():  # the same function recorded under two old contracts: one contract, all samples
                if cid in data["contracts"]:
                    data["contracts"][cid]["samples"] += r["samples"]
                else:
                    data["contracts"][cid] = r
            print(f"{key}: {len(new)} contracts, {sum(len(r['samples']) for r in new.values())} samples")
        dump_area(path, data["meta"], data["contracts"])


def dump_area(path, meta, contracts):
    """One JSON file as `reference/record.py` writes it: meta, one contract per entry, one sample per line."""
    lines = ['{"meta": ' + json.dumps(meta) + ',', '"contracts": {']
    items = []
    for cid, rec in contracts.items():
        head = {k: v for k, v in rec.items() if k != "samples"}
        text = json.dumps({"id": cid, **head})[:-1]
        sam  = ",\n".join(json.dumps(s, separators=(",", ":")) for s in rec["samples"])
        items.append(json.dumps(cid) + ": " + text + ', "samples": [\n' + sam + "\n]}")
    lines.append(",\n".join(items))
    lines.append("}}")
    pathlib.Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
