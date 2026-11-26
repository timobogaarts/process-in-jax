"""The tables of a run: `table.md` (everything measured, the paper's PROCESS rows beside it), `architectures_table.tex` (the paper's
table in its own layout) and `comparison.md` (against the paper's cottax rows and against the pin of `processax.process`' tests).

Times are in ms to two significant figures, an objective to four, an iteration count ticked (converged) or crossed. The paper's rows
are data of the package (`data/`); the measured ones are read back from the csvs of a run.
"""

import math
from importlib import resources
from pathlib import Path

import processax.process

from . import cases, provenance, results

PAPER_PROCESS = "paper_process_rows.csv"
PAPER_COTTAX  = "paper_cottax_rows.csv"
PIN           = "machines_pin.txt"

TEX_HEAD = [r"\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}",
            r"\begin{tabular}{l@{\hspace{6pt}\vrule width 0.8pt\hspace{6pt}}rrrr@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}rr@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}rrrrrr@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}r}",
            r"\toprule",
            r"\rule{0pt}{2.4ex} & & & & & \multicolumn{2}{c@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}}{iterations} & \multicolumn{6}{c@{\hspace{4pt}\vrule width 0.2pt\hspace{4pt}}}{wall time (ms)} & \\",
            r"Optimization arm & $n$ & $m_\mathrm{eq}$ & $m_\mathrm{ineq}$ & nodes & VMCON & SLSQP & eval & jac & VMCON & model & SLSQP & model & $f^*$ \\[0.3ex]",
            r"\midrule"]
TEX_EVALUATION = [r"\midrule\midrule",
                  r"\rule{0pt}{2.4ex}Evaluation arm & $n$ & $m_\mathrm{eq}$ & $m_\mathrm{ineq}$ & nodes & Newton & Powell & eval & jac & Newton & model & Powell & \multicolumn{1}{r@{\hspace{8.2pt}}}{model} & \\[0.3ex]",
                  r"\midrule"]
TEX_TAIL = [r"\bottomrule", r"\end{tabular}"]
LAST     = r"\multicolumn{1}{r@{\hspace{8.2pt}}}"  # the evaluation block's last column, set apart from the empty one after it


# ---- reading what there is -------------------------------------------------------------------------------------------

def package_data(name) -> list[dict]:
    return results.read(resources.files(__package__) / "data" / name)


def pin_path() -> Path:
    """The pin of the machines' tests, next to the process package in the checkout it is installed from."""
    return Path(processax.process.__file__).resolve().parents[3] / "tests" / PIN


def read_pin(path) -> dict:
    """`{(machine, arm): {column: text}}` of the pin."""
    pin = {}
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            row = dict(zip(("machine", "arm", "status", "iterations", "objf", "max_eq", "min_ie"), line.split(), strict=True))
            pin[row["machine"], row["arm"]] = row
    return pin


class Run:
    """The csvs of a run, by key: `structure[machine, arm]`, `iteration[machine, arm, solver]`, `solve[machine, arm, solver]`."""

    def __init__(self, out):
        by = lambda name, key: {tuple(r[k] for k in key): r for r in results.read(Path(out) / f"{name}.csv")}  # noqa: E731
        self.structure = by("structure", ("machine", "arm"))
        self.iteration = by("iteration", ("machine", "arm", "solver"))
        self.solve = by("solve", ("machine", "arm", "solver"))
        self.machines = cases.ordered({m for m, _ in self.structure})

    def kind(self, machine) -> str:
        return next(r["kind"] for (m, _), r in self.structure.items() if m == machine)

    def arms(self, machine) -> list[str]:
        return [a for a in cases.ARMS if (machine, a) in self.structure]

    def iterated(self, machine, arm) -> dict:
        """The iteration row of an arm: of the first solver that has one."""
        return next((self.iteration[machine, arm, s] for s in ("vmcon", "newton", "slsqp", "-") if (machine, arm, s) in self.iteration), {})

    def solved(self, machine, arm, solver) -> dict:
        return self.solve.get((machine, arm, "newton" if self.kind(machine) == "evaluate" and arm != "MDA" else solver), {})


# ---- numbers ------------------------------------------------------------------------------------------------------------

def number(text):
    """`text` as a float, `None` for a blank, `nan` or a dash."""
    try:
        x = float(text)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def sig(text, digits=2) -> str:
    """`text` to `digits` significant figures as a plain decimal (1234 is 1200, 0.0702 is 0.070); `--` for none."""
    x = number(text)
    if x is None:
        return "--"
    if x == 0:
        return "0"
    x = float(f"{x:.{digits}g}")
    return f"{x:.{max(0, digits - 1 - math.floor(math.log10(abs(x))))}f}"


def ms(seconds) -> str:
    x = number(seconds)
    return "--" if x is None else sig(1e3 * x)


def micro(microseconds) -> str:
    """Microseconds as ms."""
    x = number(microseconds)
    return "--" if x is None else sig(1e-3 * x)


def tick(row, tex=True) -> str:
    """An iteration count with its tick (or cross), `--` where the arm was not solved by this solver."""
    if not row or row.get("status") == "evaluated":
        return "--"
    ok = row["status"] == "converged"
    count = row.get("iterations") or "?"
    return (r"\checkmark\ " if ok else r"$\times$\ ") + count if tex else f"{'ok' if ok else 'FAIL'} {count}"


def coincide(run, machine) -> bool:
    """Whether IDF is SAND here: the same sizes, and the same iterations and objective under every solver."""
    same = lambda a, b: all(a.get(k) == b.get(k) for k in ("n", "m_eq", "m_ineq", "block_nodes", "nested_solves"))  # noqa: E731
    if not (machine, "IDF") in run.structure or not same(run.structure[machine, "IDF"], run.structure[machine, "SAND"]):
        return False
    solvers = {s for m, a, s in run.solve if m == machine and a == "SAND"}
    return all(sig(run.solve[machine, "IDF", s].get("objf"), 4) == sig(run.solve[machine, "SAND", s].get("objf"), 4)
               and run.solve[machine, "IDF", s].get("iterations") == run.solve[machine, "SAND", s].get("iterations")
               for s in solvers if (machine, "IDF", s) in run.solve)


# ---- the paper's layout --------------------------------------------------------------------------------------------------

def tex_rows(run, machine) -> list[str]:
    """The lines of `machine`'s block: its name, a row per arm, then the PROCESS row of the paper."""
    optimising = run.kind(machine) == "optimise"
    name = rf"\rule{{0pt}}{{2.4ex}}\texttt{{{machine.replace('_', chr(92) + '_')}}}"
    lines = [name + " &" * (13 if optimising else 12) + (" \\\\" if optimising else rf" {LAST}{{}} & \\")]
    process = next((r for r in package_data(PAPER_PROCESS) if r["machine"] == machine), None)
    arms = [a for a in run.arms(machine) if a != "MDA" and not (a == "IDF" and coincide(run, machine))]
    for arm in arms:
        s, i = run.structure[machine, arm], run.iterated(machine, arm)
        vmcon, slsqp = run.solved(machine, arm, "vmcon"), run.solved(machine, arm, "slsqp")
        if optimising:
            cells = [s["n"], s["m_eq"], s["m_ineq"], s["block_nodes"], tick(vmcon), tick(slsqp), micro(i.get("eval_us")), micro(i.get("jac_us")),
                     ms(vmcon.get("warm_s")), ms(vmcon.get("model_s")), ms(slsqp.get("warm_s")), ms(slsqp.get("model_s")), sig(vmcon.get("objf"), 4)]
            lines.append(" & ".join([f"cottax {arm}", *cells]) + " \\\\")
        else:
            newton = run.solved(machine, arm, "newton")
            cells = [s["n"], s["m_eq"], s["m_ineq"], s["block_nodes"], tick(newton), "--", micro(i.get("eval_us")), micro(i.get("jac_us")),
                     ms(newton.get("warm_s")), "--", "--", rf"{LAST}{{--}}"]
            lines.append(" & ".join([f"cottax {arm}", *cells]) + " & \\\\")
    if process:
        p = process
        mark = lambda x: x if x == "--" else r"\checkmark\ " + x  # noqa: E731
        cells = [p["n"], p["m_eq"], p["m_ineq"], p["nodes"], mark(p["first_it"]), mark(p["second_it"]), p["eval_ms"], p["jac_ms"], p["first_ms"],
                 p["first_model_ms"], p["second_ms"], p["second_model_ms"]]
        if optimising:
            lines.append(" & ".join(["PROCESS", *cells, p["f"]]) + r" \\[0.3ex]")
        else:
            cells[-1] = rf"{LAST}{{{cells[-1]}}}"
            lines.append(" & ".join(["PROCESS", *cells]) + r" & \\[0.3ex]")
    else:
        lines[-1] = lines[-1].removesuffix(" \\\\") + r" \\[0.3ex]"
    return lines


def tex(run) -> str:
    """The paper's table: the optimisations, then the evaluations, as measured, each block closed by its PROCESS row."""
    blocks = {kind: [m for m in run.machines if run.kind(m) == kind] for kind in ("optimise", "evaluate")}

    def section(machines):
        out = []
        for position, machine in enumerate(machines):
            out += ([r"\midrule"] if position else []) + tex_rows(run, machine)
        return out
    lines = [f"% processax-benchmark {provenance.line()[2:]}", *TEX_HEAD, *section(blocks["optimise"])]
    if blocks["evaluate"]:
        lines += [*TEX_EVALUATION, *section(blocks["evaluate"])]
    return "\n".join([*lines, *TEX_TAIL]) + "\n"


# ---- markdown ------------------------------------------------------------------------------------------------------------

MD_HEAD = ["machine", "arm", "n", "m_eq", "m_ineq", "block nodes", "nested solves", "VMCON it", "SLSQP it", "eval ms", "jac ms",
           "eval ms disp.", "jac ms disp.", "compile s", "assemble s", "cold s", "VMCON ms", "VMCON model ms", "VMCON model calls",
           "SLSQP ms", "SLSQP model ms", "SLSQP model calls (values+jac)", "f* VMCON", "f* SLSQP", "max_eq", "min_ie"]


def md_table(run) -> str:
    lines = ["| " + " | ".join(MD_HEAD) + " |", "|" + "---|" * len(MD_HEAD)]
    processes = package_data(PAPER_PROCESS)
    for machine in run.machines:
        for arm in run.arms(machine):
            s, i = run.structure[machine, arm], run.iterated(machine, arm)
            v, q = run.solved(machine, arm, "vmcon"), run.solved(machine, arm, "slsqp")
            first = v or q
            mda = arm == "MDA"
            calls = lambda r: f"{r['model_calls']} ({r['values_calls']}+{r['jacobians_calls']})" if r.get("model_calls") else "--"  # noqa: E731
            lines.append("| " + " | ".join([
                machine, arm, s["n"], s["m_eq"], s["m_ineq"], s["block_nodes"], s["nested_solves"],
                tick(v, False), tick(q, False), micro(i.get("eval_us")), micro(i.get("jac_us")),
                sig(i.get("eval_dispatched_ms")), sig(i.get("jac_dispatched_ms")), sig(i.get("compile_s")),
                sig(first.get("assemble_s")), sig(first.get("cold_s")),
                ms(v.get("warm_s")), ms(v.get("model_s")), v.get("model_calls") or "--",
                ms(q.get("warm_s")), ms(q.get("model_s")), calls(q),
                sig(v.get("objf"), 4), sig(q.get("objf"), 4),
                f"{number(first.get('max_eq')):.2g}" if number(first.get("max_eq")) is not None else "--",
                sig(first.get("min_ie"), 3)]) + " |")
        process = next((r for r in processes if r["machine"] == machine), None)
        if process:
            p = process
            lines.append("| " + " | ".join([machine, "PROCESS (paper)", p["n"], p["m_eq"], p["m_ineq"], "--", "--", p["first_it"], p["second_it"], p["eval_ms"],
                                            p["jac_ms"], "--", "--", "--", "--", "--", p["first_ms"], p["first_model_ms"], "--", p["second_ms"],
                                            p["second_model_ms"], "--", p["f"] or "--", "--", "--", "--"]) + " |")
    return "\n".join(lines) + "\n"


# ---- comparisons -----------------------------------------------------------------------------------------------------

def ratio(now, then) -> str:
    """How many times `now` is `then`, for two times in ms."""
    a, b = number(now), number(then)
    return "--" if a is None or b is None or b == 0 else sig(a / b)


def paper_comparison(run) -> str:
    """Each cottax row of the paper against the same row now: sizes, iterations and the objective as the paper prints them are
    compared exactly; times as a ratio of now to then (another machine, another package: indicative)."""
    head = ["machine", "arm", "n,m_eq,m_ineq", "VMCON it", "SLSQP it", "f*", "nodes", "eval ms", "jac ms", "VMCON ms", "VMCON model ms",
            "SLSQP ms", "SLSQP model ms"]
    lines = ["Each cell: paper / now. Exact: sizes, iterations, f* to the paper's four figures. Indicative: nodes (the package has changed) and times (ratio now/paper in the last row of each arm).", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    differ = []
    for row in package_data(PAPER_COTTAX):
        machine, arm = row["machine"], row["arm"]
        if (machine, arm) not in run.structure:
            continue
        s, i = run.structure[machine, arm], run.iterated(machine, arm)
        optimising = run.kind(machine) == "optimise"
        v = run.solved(machine, arm, "vmcon" if optimising else "newton")
        q = run.solved(machine, arm, "slsqp") if optimising else {}
        now = {"size": f"{s['n']},{s['m_eq']},{s['m_ineq']}", "first": v.get("iterations") or "?", "second": q.get("iterations") or "--",
               "f": sig(v.get("objf"), 4) if optimising else "--", "nodes": s["block_nodes"], "eval": micro(i.get("eval_us")), "jac": micro(i.get("jac_us")),
               "first_ms": ms(v.get("warm_s")), "first_model": ms(v.get("model_s")), "second_ms": ms(q.get("warm_s")), "second_model": ms(q.get("model_s"))}
        then = {"size": f"{row['n']},{row['m_eq']},{row['m_ineq']}", "first": row["first_it"], "second": row["second_it"], "f": row["f"] or "--",
                "nodes": row["nodes"], "eval": row["eval_ms"], "jac": row["jac_ms"], "first_ms": row["first_ms"], "first_model": row["first_model_ms"],
                "second_ms": row["second_ms"], "second_model": row["second_model_ms"]}
        exact = [k for k in ("size", "first", "second", "f") if str(then[k]) != str(now[k])]
        if exact:
            differ.append(f"{machine} {arm}: {', '.join(f'{k} {then[k]} / {now[k]}' for k in exact)}")
        flag = lambda k: f"{then[k]} / {now[k]}" + (" **differs**" if k in exact else "")  # noqa: E731
        lines.append("| " + " | ".join([machine, arm, *(flag(k) for k in ("size", "first", "second", "f")),
                                         f"{then['nodes']} / {now['nodes']}", *(f"{then[k]} / {now[k]}" for k in ("eval", "jac", "first_ms", "first_model", "second_ms", "second_model"))]) + " |")
        lines.append("| | | | | | | | " + " | ".join(ratio(now[k], then[k]) for k in ("eval", "jac", "first_ms", "first_model", "second_ms", "second_model")) + " |")
    return "\n".join(lines + ["", "Exact disagreements: " + ("none." if not differ else "; ".join(differ) + ".")]) + "\n"


def pin_comparison(run, pin) -> str:
    """Each row of the pin against the VMCON (MDA: the analysis) row now: status and objective are what the pin asserts, the rest is context."""
    close = lambda a, b: (a is None and b is None) or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12))  # noqa: E731
    head = ["machine", "arm", "status", "iterations", "objf", "max_eq", "min_ie", "verdict"]
    lines = ["Each cell: pin / now. The pin asserts status and objf (relative 1e-6); the others are context.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (machine, arm), p in pin.items():
        r = run.solve.get((machine, arm, "-" if arm == "MDA" else "newton" if run.structure.get((machine, arm), {}).get("kind") == "evaluate" else "vmcon"))
        if r is None:
            lines.append(f"| {machine} | {arm} | not run | | | | | MISSING |")
            continue
        value = lambda k: None if p[k] == "-" else float(p[k])  # noqa: E731
        asserted = r["status"] == p["status"] and close(value("objf"), number(r.get("objf")))
        context = [k for k in ("max_eq", "min_ie") if not close(value(k), number(r.get(k)))] + (["iterations"] if str(p["iterations"]) != str(r.get("iterations")) else [])
        verdict = ("ok" if asserted else "**DISAGREES**") + (f"; context differs: {', '.join(context)}" if context else "")
        lines.append(f"| {machine} | {arm} | {p['status']} / {r['status']} | {p['iterations']} / {r.get('iterations')} | {sig(p['objf'], 6)} / {sig(r.get('objf'), 6)} | "
                     f"{sig(p['max_eq'], 2)} / {sig(r.get('max_eq'), 2)} | {sig(p['min_ie'], 3)} / {sig(r.get('min_ie'), 3)} | {verdict} |")
    return "\n".join(lines) + "\n"


def write(out, pin=None):
    """`table.md`, `architectures_table.tex` and `comparison.md` in `out`, from the csvs there."""
    out = Path(out)
    run = Run(out)
    if not run.machines:
        raise SystemExit(f"no results in {out}: run `processax-benchmark run` first")
    (out / "table.md").write_text(md_table(run))
    (out / "architectures_table.tex").write_text(tex(run))
    pin = Path(pin) if pin else pin_path()
    pinned = pin_comparison(run, read_pin(pin)) if pin.exists() else f"No pin at {pin}.\n"
    (out / "comparison.md").write_text("# Against the paper's cottax rows\n\n" + paper_comparison(run) + f"\n# Against {PIN}\n\n" + pinned)
    return out
