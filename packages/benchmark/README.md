# processax-benchmark

The cottax half of the paper's architecture table (`graph_paper/listings/process_cases/architectures_table.tex`), measured on whatever
machine has the packages installed: every machine of `examples/`, every arm (MDA; MDF, IDF and SAND for an optimisation; MDF, the
root find, for an evaluation), under VMCON and SLSQP. The PROCESS rows are not measured: they are the paper's own numbers
(`data/paper_process_rows.csv`, Snellius, 2026-10-06), printed beside ours.

## Install

```
cd ~/processax
.venv/bin/pip install pyvmcon==2.4.2          # brings clarabel, VMCON's QP solver
.venv/bin/pip install -e packages/data -e packages/vmcon -e packages/benchmark
```

`processax-process` and `cottax` must be importable (as for the tests). Without the installs, `PYTHONPATH=packages/data/src:packages/vmcon/src:packages/benchmark/src`
over an environment that has `pyvmcon` does the same. The environment is set by `import processax.benchmark` unless you set it:
`JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false`.

## Use

```
processax-benchmark run [--machines NAME ...] [--arms MDA MDF IDF SAND] [--optimiser vmcon|slsqp|both]
                        [--what structure|iteration|solve|all] [--repeats 5] [--out DIR]
processax-benchmark table [--out DIR] [--pin FILE]
processax-benchmark chained [--frames baseline centroid rmf] [--repeats 5] [--out DIR]
processax-benchmark coupled [--variants stated computed] [--repeats 5] [--out DIR]
```

(also `python -m processax.benchmark`). `run` with several machines (the default is all) starts a process per machine, because XLA's
CPU compiler runs out of memory once enough programs have been compiled in one; with one machine it runs in the calling process. Rows
are merged by key into `structure.csv`, `iteration.csv` and `solve.csv` in `--out` (default `packages/benchmark/results/`) as they are
taken, so a run can be repeated for one machine or arm. Each csv starts with one `#` line: date, host, CPU, `nproc`, the commits of
processax and cottax (`dirty` when their trees differ; results are not counted). Each arm is built once per optimiser and compiled once: every column is read from that graph and its cold solve, so the full run takes tens of minutes (two machines, helias_5b and large_tokamak_nof, with both optimisers: 815 s on a Ryzen 7 3700X). Do not use jax's persistent compilation cache for a timed run (it makes `compile_s` meaningless); for repeated development runs `JAX_COMPILATION_CACHE_DIR=...` is an option.
`table` writes in the same directory `table.md`, `architectures_table.tex` and `comparison.md`.

## What is measured

 * `structure.csv`: `n`, `m_eq`, `m_ineq` of the arm's top (bounds not counted); `block_nodes`, the nodes of the interior of the solve
   around the top (the optimiser, or the root find), recursively, without the top's own node; `nested_solves` inside it; `graph_nodes`.
   The MDA has no top: its block is the whole graph.
 * `iteration.csv`: one evaluation and one Jacobian of the problem the solver holds. `eval_us`, `jac_us`: in a program of their own,
   100 chained in one jitted scan, per evaluation. `eval_dispatched_ms`, `jac_dispatched_ms`: one call from Python as the solver makes it
   (`HostProblem.values`/`.jacobians`, read back to numpy; a root find: the jitted programs). `compile_s`: both programs. For the MDA,
   a warm `study.solve` and its compile. An iteration is measured under the first optimiser given.
 * `solve.csv`: `assemble_s` (a block arm includes the analysis built and solved cold), `cold_s` (first solve, compile included),
   `warm_s` (median of `--repeats`), `status` (`converged`, `not-converged` with the solver's error as `message`, `evaluated` for the MDA),
   `iterations` (the solver's; Newton's counted in an un-jitted run), `objf`, `max_eq`, `min_ie`, and on the median warm solve the calls
   into the model (`model_calls`, `model_s`; VMCON asks for Jacobians only, SLSQP for values and Jacobians).

## How the problem is captured

Nothing in cottax or in `study` is patched. `study.arrange(c, arm, callback=None, driver=None)` takes the implementation to try before its
defaults, and `capture.py` hands it one that holds the usual driver (VMCON, cottax's `ScipyMinimize` SLSQP at VMCON's tolerance, Newton) and
tells a `Record` what it is handed: `posed`, `context`, `data` from `__call__` (Newton: `solve`), and the `HostProblem` from `minimise`, wrapped
to count and time the calls into the model. Under `study.solve` those are traced, so one un-jitted run of the graph (`capture.replay`) gives
concrete ones; the programs of `iteration.py` are built from them with cottax's `scaled`, `scaled_unknowns`, `unscaled_unknowns` and
`canonical`, as its host solvers build theirs.

## Reading the table

`comparison.md` sets a run against the paper's cottax rows (`data/paper_cottax_rows.csv`, from the older `functional_process` package):
sizes, iterations and objectives should agree exactly, node counts and times are indicative (another package, another machine). It also
sets the VMCON rows against `packages/process/tests/machines_pin.txt`: status and objective are what the pin asserts. IDF is left out of
`architectures_table.tex` where it coincides with SAND (same sizes, iterations and objective under every solver).

