"""A tree of values read by attribute."""
from types import SimpleNamespace

import jax


@jax.tree_util.register_pytree_with_keys_class
class Namespace(SimpleNamespace):
    """`SimpleNamespace` as a pytree keyed by attribute name, so that a run's values are written back into it."""

    def tree_flatten_with_keys(self):
        names = tuple(vars(self))
        return [(jax.tree_util.GetAttrKey(name), vars(self)[name]) for name in names], names

    @classmethod
    def tree_unflatten(cls, names, children):
        return cls(**dict(zip(names, children, strict=True)))
