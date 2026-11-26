"""Column alignment of declaration blocks: `python tools/align.py [--check] [paths...]` (default: packages/).

A declaration is a one-line assignment directly in a module or class body: `name: annotation = value`, `name: annotation`
or `name = value`. A block is a run of them on consecutive lines (a blank line, a comment line or a docstring ends it). In a
block the names (with `:`), the annotations, the `=` and the trailing comments each start in one column; when every value
is a call with keyword arguments only (the schema's `built(unit=..., doc=...)`), each keyword gets its own column too.
Formatters such as black undo this: do not run one over the packages.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path


def _decl(node, lines):
    """(name, annotation, value, comment) of a one-line declaration, else None."""
    if node.lineno != node.end_lineno:
        return None
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        target, ann, value = node.target, node.annotation, node.value
    elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        target, ann, value = node.targets[0], None, node.value
    else:
        return None
    line = lines[node.lineno - 1]
    seg = lambda n: line.encode()[n.col_offset:n.end_col_offset].decode()  # noqa: E731
    rest = line.encode()[node.end_col_offset:].decode().strip()
    if rest and not rest.startswith("#"):
        return None                                   # e.g. `a = 1; b = 2`
    return target.id, seg(ann) if ann is not None else None, seg(value) if value is not None else None, rest




def _render(block, lines):
    """Aligned text of a block: [(node, (name, ann, value, comment))]."""
    has_ann = any(d[1] is not None for _, d in block)
    w_name = max(len(d[0]) + (1 if has_ann else 0) for _, d in block)
    w_ann = max((len(d[1]) for _, d in block if d[1] is not None), default=0)
    values = [d[2] for _, d in block]
    calls = [_kw_call(n.value) for n, _ in block]
    if all(v is not None for v in values) and all(c is not None for c in calls) and len(block) > 1:
        values = _kw_columns(calls, lines, block)
    codes = []
    for (node, (name, ann, _, _)), value in zip(block, values):
        indent = lines[node.lineno - 1][: node.col_offset]
        head = (name + ":" if has_ann else name).ljust(w_name)
        if has_ann:
            head += " " + (ann or "").ljust(w_ann)
        codes.append(indent + (head + " = " + value if value is not None else head).rstrip())
    w_code = max(len(c) for c, (_, d) in zip(codes, block) if d[3]) if any(d[3] for _, d in block) else 0
    return [(c.ljust(w_code) + "  " + d[3] if d[3] else c) + "\n" for c, (_, d) in zip(codes, block)]


def _kw_call(node):
    if isinstance(node, ast.Call) and not node.args and node.keywords and all(k.arg for k in node.keywords):
        return node
    return None


def _kw_columns(calls, lines, block):
    def seg(n, line):
        return line.encode()[n.col_offset:n.end_col_offset].decode()
    rows = []
    for call, (node, _) in zip(calls, block):
        line = lines[node.lineno - 1]
        rows.append((seg(call.func, line) + "(", [(k.arg, seg(k, line)) for k in call.keywords]))
    keys = []
    for _, kws in rows:
        for k, _ in kws:
            if k not in keys:
                keys.append(k)
    order = {k: i for i, k in enumerate(keys)}
    if any([order[k] for k, _ in kws] != sorted(order[k] for k, _ in kws) for _, kws in rows):
        return [seg(c, lines[n.lineno - 1]) for c, (n, _) in zip(calls, block)]   # keywords in different orders: leave
    w_call = max(len(f) for f, _ in rows)
    w_key = {k: max(len(s) + 1 for _, kws in rows for kk, s in kws if kk == k) for k in keys}   # +1: the comma
    out = []
    for func, kws in rows:
        by = dict(kws)
        last = kws[-1][0]
        cells = [(by[k] + ("," if k != last else "")).ljust(w_key[k]) if k in by else " " * w_key[k] for k in keys]
        out.append((func.ljust(w_call) + " " + " ".join(cells)).rstrip() + ")")
    return out


def align(text: str) -> str:
    lines = text.splitlines(True)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    bodies = [tree.body] + [n.body for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    edits = {}
    for body in bodies:
        block = []
        def flush():
            if len(block) > 1:
                for (node, _), new in zip(block, _render(block, lines)):
                    edits[node.lineno - 1] = new
            block.clear()
        for node in body:
            d = _decl(node, lines)
            if d is None or (block and (node.lineno != block[-1][0].lineno + 1
                                        or node.col_offset != block[-1][0].col_offset
                                        or (d[1] is None) != (block[-1][1][1] is None))):
                flush()
            if d is not None:
                block.append((node, d))
        flush()
    return "".join(edits.get(i, line) for i, line in enumerate(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    files = sorted(p for x in (a.paths or [root / "packages"]) for p in (Path(x).rglob("*.py") if Path(x).is_dir() else [Path(x)]))
    bad = []
    for f in files:
        old = f.read_text()
        new = align(old)
        if new != old:
            bad.append(f)
            if not a.check:
                f.write_text(new)
    for f in bad:
        print(("unaligned: " if a.check else "aligned: ") + str(f))
    return 1 if (a.check and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
