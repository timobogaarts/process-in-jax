import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

import processax.schema as S
from processax.schema import AREAS, Plant, check

REPO = Path(__file__).resolve().parents[3]


def test_every_quantity_has_a_unit_and_a_doc():
    from processax.schema import units

    def walk(name, cls):
        for f in dataclasses.fields(cls):
            if "kind" not in f.metadata:  # a sub-area
                walk(f"{name}.{f.name}", f.default_factory)
                continue
            assert f.metadata["doc"], (name, f.name)
            if not f.metadata["static"]:
                units.parse(f.metadata["unit"])

    for name, cls in AREAS:
        walk(name, cls)


def test_a_part_is_a_sub_area_its_quantities_leaves_of():
    costs = S.Costs()
    assert isinstance(costs.safety_assurance, S.SafetyAssurance)
    stated = dataclasses.replace(costs, safety_assurance=S.SafetyAssurance(cmlsa_magnets=jnp.asarray(0.9)))
    paths = [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_flatten_with_path(stated)[0]]
    assert paths == [".safety_assurance.cmlsa_magnets"]


def test_plant_builds_and_static_not_leaves():
    p = Plant()
    assert [name for name, _ in AREAS] == [f.name for f in dataclasses.fields(Plant)]
    statics = [(n, f.name) for n, c in AREAS for f in dataclasses.fields(c) if f.metadata.get("static")]
    assert statics
    leaves = jax.tree_util.tree_leaves(p)
    assert all(not isinstance(x, int) or isinstance(x, bool) is False for x in leaves)
    n, fname = statics[0]
    assert len(jax.tree_util.tree_leaves(getattr(p, n))) == len(jax.tree_util.tree_leaves(dataclasses.replace(getattr(p, n))))
    # static values are metadata: they appear in the treedef, not the leaves
    assert str(getattr(getattr(p, n), fname)) in str(jax.tree_util.tree_structure(p)) or getattr(getattr(p, n), fname) is None


def _plant(rmajor=8.0, aspect=3.0, rminor=2.5):
    return Plant(physics=S.Physics(rmajor=jnp.asarray(rmajor), aspect=jnp.asarray(aspect), rminor=jnp.asarray(rminor)))


def test_jit():
    f = jax.jit(lambda p: p.physics.rmajor * 2.0 + p.physics.aspect)
    assert float(f(_plant())) == pytest.approx(19.0)


def test_vmap_and_grad():
    batched = _plant(jnp.arange(1.0, 5.0), jnp.full(4, 3.0), jnp.full(4, 2.5))
    out = jax.vmap(lambda p: p.physics.rmajor * p.physics.aspect)(batched)    # unset fields are None: nothing else to map
    assert out.shape == (4,)
    # in_axes as a pytree prefix batching only one field
    one = dataclasses.replace(_plant(), physics=dataclasses.replace(_plant().physics, rmajor=jnp.arange(1.0, 5.0)))
    axes = jax.tree_util.tree_map(lambda _: None, one)
    axes = dataclasses.replace(axes, physics=dataclasses.replace(axes.physics, rmajor=0))
    out = jax.vmap(lambda p: p.physics.rmajor * p.physics.aspect, in_axes=(axes,))(one)
    assert out.shape == (4,)
    g = jax.grad(lambda p: p.physics.rmajor ** 2 * p.physics.aspect)(_plant())
    assert isinstance(g, Plant)
    assert float(g.physics.rmajor) == pytest.approx(2 * 8.0 * 3.0)


def test_check():
    ok = S.Physics(rmajor=jnp.asarray(8.0), aspect=jnp.asarray(3.0))
    check(ok)
    check(S.Physics(rmajor=jnp.ones(4), aspect=jnp.ones(4)))
    check(S.Physics())  # every field unset
    check(Plant())
    with pytest.raises(TypeError, match="aspect|rmajor"):
        check(S.Physics(rmajor=jnp.ones(4), aspect=jnp.ones(5)))
    with pytest.raises(TypeError, match="rmajor"):
        check(S.Physics(rmajor="x"))


def test_layout():
    assert not list(REPO.glob("packages/*/src/processax/__init__.py"))
    import processax

    assert not hasattr(processax, "__file__") or processax.__file__ is None
