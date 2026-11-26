"""Data sets: values the models read but do not compute (see README.md). One door: `path("atomic/impurity_tables.npz")`."""
from importlib.resources import files
from pathlib import Path


def path(name: str) -> Path:
    """The file `name` (a path relative to this package) of the data set."""
    return Path(str(files("processax.data").joinpath(name)))
