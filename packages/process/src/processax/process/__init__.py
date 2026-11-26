"""PROCESS's models in JAX: `models` (pure functions), and `graphs` (their cottax nodes and the machine assembly). Float64 is switched on at import: PROCESS's values need it, and it must be on before any
array exists."""
import jax

jax.config.update("jax_enable_x64", True)
