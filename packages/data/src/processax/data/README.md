# Data sets

Values the models read but do not compute: the package `processax.data`, each file read through `processax.data.path(name)`.

```
atomic/impurity_tables.npz     L_z(T_e), <Z>(T_e) and the temperature grid of the 14 impurity species (from PROCESS's
                               lz_non_corona_14_elements tables): the impurity_radiation area's atomic data
stellarator_config/*.json      the five stellarator presets of PROCESS (istell 1-5: Helias 5b/4/3, W7-X 30/50): values of
                               the schema's stellarator_config area, as PROCESS keys them
```
process_defaults.json          PROCESS's dataclass defaults, `{area: {field: value}}` (`{"full": v, "shape": s}` is a constant array)
process_defaults.pkl           the same with the atomic data, as the typed tree `processax.process.values.defaults()` reads; written by `tools/defaults.py`
quench_helium.json             helium density and specific heat at the TF quench integral's 75 nodes, keyed `"tftmp|temp_tf_conductor_quench_max"`; read by
                               `models/tfcoil/quench_helium.py`, whose values a machine states at `.tfcoil.quench_helium`
                               (CoolProp, computed before a run): `4.75|150.0` is `packages/process/tests/reference/fixtures.json`'s,
                               `20.0|150.0` was computed with the old repo's `helium_properties_at_quench_nodes` (CoolProp 8.0.0)
stellarator_config/stellarator_helias.json   the `istell == 6` machine file of `examples/stellarator_helias`
