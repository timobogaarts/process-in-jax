"""Report any input of each machine of `examples/` left without a value, and what it states that no arm reads (`study.audit`).

    .venv/bin/python tools/audit.py [name ...]
"""

import sys
from pathlib import Path

from processax.process import study

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def main(names):
    for name in names or sorted(path.stem for path in EXAMPLES.glob("*.py")):
        missing, unread, overwritten = study.audit(EXAMPLES / f"{name}.py")
        print(f"{name}: {len(missing)} without a value, {len(unread)} stated that nothing reads, {len(overwritten)} stated that a node computes")
        for slot in missing:
            print(f"  {slot.how}")
        for place in unread:
            print(f"  {place}")
        for place in overwritten:
            print(f"  {place}  (computed)")


if __name__ == "__main__":
    main(sys.argv[1:])
