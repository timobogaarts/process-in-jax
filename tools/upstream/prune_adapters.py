"""Delete adapters no reference contract ports to any more, then the imports adapters.py no longer uses."""
import ast, json, pathlib
T     = pathlib.Path.home() / "processax/packages/process/tests"
ports = set()
for p in (T / "reference").glob("*.json"):
    if p.name != "fixtures.json":
        for r in json.loads(p.read_text())["contracts"].values():
            ports |= {v.split(":")[1] for v in r.values() if isinstance(v, str) and v.startswith("adapters:")}
path = T / "adapters.py"
while True:
    src = path.read_text(); tree = ast.parse(src); lines = src.splitlines(keepends=True)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    # a top-level def is kept if a contract ports to it or another kept def / module code uses it
    defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    refs = {}
    for name, n in defs.items():
        refs[name] = {m.id for m in ast.walk(n) if isinstance(m, ast.Name)} - {name}
    other = set()
    for n in tree.body:
        if not isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            other |= {m.id for m in ast.walk(n) if isinstance(m, ast.Name)}
    keep, stack = set(), [d for d in defs if d in ports or d in other]
    while stack:
        d = stack.pop()
        if d in keep: continue
        keep.add(d); stack += [r for r in refs[d] if r in defs]
    drop = [defs[d] for d in defs if d not in keep]
    alive = set()
    for d in keep: alive |= {m.id for m in ast.walk(defs[d]) if isinstance(m, ast.Name)} | {m.attr for m in ast.walk(defs[d]) if isinstance(m, ast.Attribute)}
    alive |= other
    imps = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("processax")
            and all((a.asname or a.name) not in alive for a in n.names)]
    cut = drop + imps
    if not cut: break
    kill = set()
    for n in cut:
        start = (n.decorator_list[0].lineno if getattr(n, "decorator_list", None) else n.lineno) - 1
        kill |= set(range(start, n.end_lineno))
    out = "".join(l for i, l in enumerate(lines) if i not in kill)
    import re
    out = re.sub(r"\n{4,}", "\n\n\n", out)
    path.write_text(out)
    print("dropped", [getattr(n, "name", None) or n.names[0].name for n in cut][:12], len(cut))
