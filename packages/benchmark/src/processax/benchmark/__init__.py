"""The cottax half of the paper's architecture table, measured on whatever machine runs it.

Importing the package fixes the environment the numbers are taken in (CPU, 64-bit floats, no preallocation) unless the caller set it.
"""

import os

for _name, _value in (("JAX_PLATFORMS", "cpu"), ("JAX_ENABLE_X64", "1"), ("XLA_PYTHON_CLIENT_PREALLOCATE", "false")):
    os.environ.setdefault(_name, _value)
