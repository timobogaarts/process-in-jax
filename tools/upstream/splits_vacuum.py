"""Vacuum contracts (see `splits.py`)."""
from splits import Call, Split

SPLITS = {
    "test_vacuum::TestSolveDuctDiameter": Split(  # the model has the residual, not a solve of it: a test's Newton answers it
        outputs=("d_duct",),
        calls=(Call("adapters:solve_duct_diameter", ("d_duct",)),),
    ),
}
