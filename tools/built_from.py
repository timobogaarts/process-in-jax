"""Which built quantities each machine computes from non-built ones: `python tools/built_from.py [name ...]` (default: every machine of examples/).

For the bare declared graph, with the counts of the MDA arm's cut graph beside it (cuts only add copies, so they should not differ).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(names: list[str]) -> None:
    from processax.process import study
    from processax.process.graphs.kinds import built_from, summary

    names = names or sorted(p.stem for p in (ROOT / "examples").glob("*.py"))
    for name in names:
        c = study.load(ROOT / "examples" / f"{name}.py")
        bare = c.declare(top=False).graph
        rows, counts = built_from(bare), summary(bare)
        cut = summary(study.arrange(c, "MDA").graph)
        print(f"== {name}")
        print(f"built {counts.built}: stated {counts.stated}, computed {counts.computed} ({counts.by_problem} by a problem)")
        print(f"computed from operated: directly {counts.direct_operated}, transitively {counts.transitive_operated}")
        print(f"computed from non-built: directly {counts.direct_nonbuilt}, transitively {counts.transitive_nonbuilt}; by kind {counts.kinds}")
        print(f"undeclared places met: {counts.undeclared}")
        print("MDA cut graph: " + ("same counts" if cut == counts else f"DIFFERS: {cut}"))
        by_owner: dict = {}
        for b in rows:
            by_owner.setdefault(b.owner, []).append(b)
        print("  owner: built places | operated reads | other non-built reads by kind")
        for owner, group in sorted(by_owner.items(), key=lambda kv: str(kv[1][0].place)):
            if not any(b.direct for b in group):
                continue
            operated = sorted({str(q) for b in group for q, k in b.direct.items() if k == "operated"})
            others = Counter(k or "undeclared" for q, k in {q: k for b in group for q, k in b.direct.items()}.items() if k != "operated")
            print(f"  {owner}: {', '.join(str(b.place) for b in group)} | {', '.join(operated) or '-'} | {dict(others)}")
        undeclared = sorted({str(q) for b in rows for q, k in b.transitive.items() if k is None})
        print(f"  undeclared met: {', '.join(undeclared)}")

if __name__ == "__main__":
    main(sys.argv[1:])
