"""Where a measurement was taken: host, CPU, and the commits of processax and cottax (`dirty` when their working trees differ)."""

import datetime
import os
import platform
import subprocess
from pathlib import Path

import cottax

import processax.process

RESULTS = "packages/benchmark/results"  # a run writes here, so it does not make the tree dirty


def git(root, *args) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


def commit(root) -> str:
    """The short commit at `root` and ` dirty` where its tree has uncommitted changes (new files included, results not); `unknown` off git."""
    try:
        top = git(root, "rev-parse", "--show-toplevel")
        changes = git(top, "status", "--porcelain", "--", ".", f":(exclude){RESULTS}")
        return git(top, "rev-parse", "--short", "HEAD") + (" dirty" if changes else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def line() -> str:
    """The one `#` line every result file starts with."""
    return (f"# {datetime.date.today()}, {platform.node()} ({cpu_model()}, nproc {os.cpu_count()}), "
            f"processax {commit(Path(processax.process.__file__).parent)}, cottax {commit(Path(cottax.__file__).parent)}")
