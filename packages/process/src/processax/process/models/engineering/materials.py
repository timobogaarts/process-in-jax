"""EUROFER97 thermal conductivity: the cubic fit for the first-wall material, used only by `fw_temp`, which is not implemented."""

__all__ = ["eurofer97_thermal_conductivity"]


def eurofer97_thermal_conductivity(*, temp, fw_th_conductivity):
    """Thermal conductivity (W/m/K) of EUROFER97 at temperature `temp` (K), scaled so that it equals `fw_th_conductivity` at 293 K.

    Valid to about 800 K. There is no guard, as in PROCESS.
    """
    return (
        (5.4308 + 0.13565 * temp - 0.00023862 * temp**2 + 1.3393e-7 * temp**3)
        * fw_th_conductivity
        / 28.34
    )
