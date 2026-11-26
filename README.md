# processax
PROCESS in JAX using cottax for coupling. 

## Layout

```
packages/schema/     processax.schema      the plant's quantities: name, unit, shape, kind (built/operated/assumed/limit)
packages/process/    processax.process     PROCESS's models in JAX: pure functions (models) and their cottax nodes (graphs)
packages/data/       processax.data        data sets: values the models read but do not compute
packages/vmcon/      processax.vmcon       VMCON (pyvmcon) as a cottax driver, in scaled coordinates; imports nothing of processax
```

The schema was generated once from PROCESS and its JAX port; the area modules are now ordinary source. The generator,
its decisions, the audits and a proposed renaming (`tools/audit/rename_map.jsonl`) live on the branch `proposals/naming`.

## Dev setup

```
python3.12 -m venv .venv
# cottax is pinned to the commit this snapshot was tested against
.venv/bin/pip install "cottax @ git+https://github.com/timobogaarts/cottax@6d24405"
.venv/bin/pip install -e packages/data -e packages/vmcon -e "packages/schema[test]" -e "packages/process[test]" -e "packages/benchmark[test]"
JAX_PLATFORMS=cpu .venv/bin/python -m pytest packages/*/tests tests -q
.venv/bin/python tools/align.py        # align declarations (black and ruff format would undo it: do not run them)
```
