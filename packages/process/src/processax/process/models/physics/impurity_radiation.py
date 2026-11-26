"""Impurity radiation helpers: average ionic charge <Z>(T_e) and the species index lookup."""


import jax.numpy as jnp

N_IMPURITIES = 14
"""Species in the impurity arrays (`impurity_radiation_variables.N_IMPURITIES`)."""

IMPURITY_LABELS = (
    "H_", "He", "Be", "C_", "N_", "O_", "Ne", "Si", "Ar", "Fe", "Ni", "Kr", "Xe", "W_",
)  # fmt: skip
"""`impurity_arr_label`, in `initialise_imprad`'s own fixed order -- the order every
other table on this page is indexed by. Equal to `imp_label`'s dataclass default, which
is what `initialise_imprad` copies it from."""

M_IMPURITY_AMU_ARRAY = (
    1.00782503223,
    4.002602,
    9.0121831,
    12.0096,
    14.00643,
    15.99903,
    20.1797,
    28.084,
    39.948,
    55.845,
    58.6934,
    83.798,
    131.293,
    183.84,
)
"""Atomic mass (amu) of each impurity species, in `IMPURITY_LABELS` order."""


def calculate_average_charge_at_temp(
    temp_electron_kev, temp_impurity_kev, impurity_arr_zav
):
    """Average ionic charge <Z>(T_e) of one species, interpolated linearly in Z over log T_e. Values
    outside the table clamp to its ends.
    """
    return jnp.interp(
        jnp.log(temp_electron_kev),
        jnp.log(temp_impurity_kev),
        impurity_arr_zav,
    )


def element2index(element, impurity_arr_label):
    """Index (0 to 13) of a species label in impurity_arr_label.
    Raises ValueError if element is not a species label.
    """
    labels = [str(label) for label in impurity_arr_label]
    try:
        return labels.index(str(element))
    except ValueError as exc:
        raise ValueError(
            f"element {element!r} is not found in impurity_arr_label"
        ) from exc
