"""`processax-benchmark run ...` measures, `processax-benchmark table` writes the tables; also `python -m processax.benchmark`."""

import argparse
import sys
from pathlib import Path

from . import cases, run, table


def default_out() -> Path:
    return cases.examples().parent / "packages" / "benchmark" / "results"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="processax-benchmark", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run", help="measure the machines, arms and solvers asked for, a process per machine")
    r.add_argument("--machines", nargs="+", metavar="NAME", help="machines of examples/ (default: all)")
    r.add_argument("--arms", nargs="+", choices=cases.ARMS, default=list(cases.ARMS), help="default: all an arm of the machine has")
    r.add_argument("--optimiser", choices=tuple(run.OPTIMISERS), default="both", help="the optimiser of an optimisation (default: both)")
    r.add_argument("--what", choices=(*run.WHAT, "all"), default="all")
    r.add_argument("--repeats", type=int, default=5, help="warm calls to take the median of")
    r.add_argument("--out", type=Path, default=default_out(), help="where the csvs are (default: packages/benchmark/results)")
    t = commands.add_parser("table", help="write table.md, architectures_table.tex and comparison.md from the csvs")
    t.add_argument("--out", type=Path, default=default_out(), help="where the csvs are, and the tables go")
    t.add_argument("--pin", type=Path, help="the machines' pin (default: that of the process package's tests)")
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.command == "table":
        print(table.write(args.out, args.pin))
        return 0
    failed = run.run(args.machines, args.arms, args.optimiser, args.what, args.repeats, args.out)
    if failed:
        print(f"{failed} machine(s) failed", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
