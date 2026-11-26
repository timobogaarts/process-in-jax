"""The compiled programs of a test run persist between runs: JAX keys each on its lowered program, the versions and the compile options, so a change
recompiles. Tests only: `processax-benchmark` measures compile times and runs without it."""
from pathlib import Path

import jax
import pytest

jax.config.update("jax_compilation_cache_dir", str(Path.home() / ".cache" / "processax" / "jax"))

OPT_IN = {
    "slow": "solves every arm of every machine; run with -m slow",
    "gradients": "differentiates every contract (minutes each); run with -m gradients",
}


def pytest_configure(config):
    for name, why in OPT_IN.items():
        config.addinivalue_line("markers", f"{name}: {why}")


def pytest_collection_modifyitems(config, items):
    selected = config.getoption("-m")
    for name, why in OPT_IN.items():
        if name in selected:
            continue
        skip = pytest.mark.skip(reason=f"{name}: {why}")
        for item in items:
            if name in item.keywords:
                item.add_marker(skip)
