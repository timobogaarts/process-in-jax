import pkgutil
import subprocess
import sys

import processax.process


def test_every_module_imports_without_upstream_process():
    """No module of the package needs upstream PROCESS: each imports with `process` blocked."""
    names = [m.name for m in pkgutil.walk_packages(processax.process.__path__, "processax.process.")]
    code = "import sys; sys.modules['process'] = None\nimport importlib\nfor n in %r: importlib.import_module(n)" % names
    subprocess.run([sys.executable, "-c", code], check=True, env={"JAX_PLATFORMS": "cpu"})
    assert len(names) > 100
