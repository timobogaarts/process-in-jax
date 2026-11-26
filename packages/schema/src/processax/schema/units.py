"""Pint registry for the schema's unit strings. Import lazily: pint is an optional dependency."""
import pint

ureg = pint.UnitRegistry()
ureg.define("USD = [currency]")
ureg.define("MUSD = 1e6 * USD")
ureg.define("mill = 1e-3 * USD")
ureg.define("gamma_cd = 1e20 * A / (W * m**2)")   # normalised current-drive efficiency: I R n_e20 / P


def parse(text: str) -> pint.Unit:
    """The unit named by `text` in the schema registry (raises on an unknown unit)."""
    return ureg.Unit(text)
