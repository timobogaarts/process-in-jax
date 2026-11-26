"""PF and CS superconductor properties."""

import cottax.assemblies.jax as cx
import equinox as eqx
from cottax.assemblies.jax import Explicit, Implicit, V

from processax.process.graphs.paths import pf_coil
from processax.process.models.pfcoil.fields import pf_strand_critical_current_density_last_coil
from processax.process.models.pfcoil.superconductor import (
    cs_current_sharing_residuals_iter_nb3sn,
    cs_current_sharing_residuals_wst_nb3sn,
    cs_current_sharing_starts_iter_nb3sn,
    cs_current_sharing_starts_wst_nb3sn,
    cs_superconductor_current_density,
    cs_temperature_margin,
    calculate_cs_critical_current_densities_iter_nb3sn,
    calculate_cs_critical_current_densities_wst_nb3sn,
    calculate_pf_strand_critical_current_density_hazelton_zhai_rebco_topology,
)


_CS_CRITICAL_CURRENT_DENSITIES = (
    "j_cs_critical_flat_top_end",
    "j_cs_critical_pulse_start",
    "j_cs_conductor_critical_flat_top_end",
    "j_cs_conductor_critical_pulse_start",
    "j_crit_str_cs",
)


# CS critical current density: ITER or WST Nb3Sn.
CSCriticalCurrentDensitiesIterNb3Sn = pf_coil.function(
    calculate_cs_critical_current_densities_iter_nb3sn,
    *_CS_CRITICAL_CURRENT_DENSITIES,
)


CSCriticalCurrentDensitiesWstNb3Sn = pf_coil.function(
    calculate_cs_critical_current_densities_wst_nb3sn,
    *_CS_CRITICAL_CURRENT_DENSITIES,
)


# CS temperature margin: ITER or WST Nb3Sn.
CSSuperconductorCurrentDensity    = pf_coil.function(cs_superconductor_current_density, "j_cs_superconductor")
CSTemperatureMarginCurrentSharing = pf_coil.function(cs_temperature_margin, "temp_cs_superconductor_margin")


class CSTemperatureMargin(eqx.Module):
    """The CS's temperature margin on one critical surface: the current-sharing temperatures it holds at the operating current, at the flat-top end and at the pulse start, where their root find starts, and the margin."""

    start:           Explicit
    current_sharing: Implicit
    current_density: Explicit = CSSuperconductorCurrentDensity
    margin:          Explicit = CSTemperatureMarginCurrentSharing


_CS_CURRENT_SHARING = ("temp_cs_current_sharing_flat_top_end", "temp_cs_current_sharing_pulse_start")
_CS_STARTS          = (cx.start(V.pf_coil.temp_cs_current_sharing_flat_top_end), cx.start(V.pf_coil.temp_cs_current_sharing_pulse_start))


CSTemperatureMarginIterNb3Sn = CSTemperatureMargin(
    start=pf_coil.function(cs_current_sharing_starts_iter_nb3sn, *_CS_STARTS),
    current_sharing=pf_coil.residual(cs_current_sharing_residuals_iter_nb3sn, *_CS_CURRENT_SHARING),
)


CSTemperatureMarginWstNb3Sn = CSTemperatureMargin(
    start=pf_coil.function(cs_current_sharing_starts_wst_nb3sn, *_CS_STARTS),
    current_sharing=pf_coil.residual(cs_current_sharing_residuals_wst_nb3sn, *_CS_CURRENT_SHARING),
)


# PF strand critical current density, one variant per critical surface.
PFStrandCriticalCurrentDensity = pf_coil.function(
    pf_strand_critical_current_density_last_coil,
    "j_crit_str_pf",
    reads={
        "b_pf_coil_peak": V.pf_coil.b_pf_coil_peak.pf,
        "bpf2": V.pf_coil.bpf2.pf,
        "temp_pf_peak_field": V.tfcoil.tftmp,
    },
)


PFStrandCriticalCurrentDensityHazeltonZhaiRebco = pf_coil.function(
    calculate_pf_strand_critical_current_density_hazelton_zhai_rebco_topology,
    "j_crit_str_pf",
    reads={
        "b_pf_coil_peak": V.pf_coil.b_pf_coil_peak.pf,
        "bpf2": V.pf_coil.bpf2.pf,
    },
)


# Not owned here: `.pf_coil.j_pf_wp_critical` and the PF critical-density array (PROCESS only prints it).
