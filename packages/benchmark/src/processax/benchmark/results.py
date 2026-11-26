"""The csv files of a run: one `#` provenance line, a header, then one row per key, merged with what the file already holds."""

import csv
from pathlib import Path

from . import provenance


def read(path) -> list[dict]:
    """The rows of a csv at `path` (all text), `[]` if there is none; `#` lines are comments."""
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def write(path, rows, columns, key, comment=None):
    """`rows` merged into the csv at `path`: a row replaces the held row with the same `key` columns, the others stay. The
    provenance is that of the latest write, and `comment` (default: this host's) its first line."""
    path = Path(path)
    held = {tuple(r[k] for k in key): r for r in read(path)}
    held.update({tuple(str(r[k]) for k in key): r for r in rows})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write((provenance.line() if comment is None else comment) + "\n")
        writer = csv.DictWriter(f, fieldnames=columns, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(held.values())
