"""Trainable-parameter bookkeeping.

Parameters are **grouped**: one scalar per (population, quantity) pair rather than one per
cell or per synapse. Per-edge conductances are not identifiable from population-level
burst statistics, and giving the optimiser 12 000 of them would bury the signal that the
~27 grouped parameters carry.

Two levels are distinguished:

* :data:`PARAM_SPECS` -- the 27 scalars the optimiser sees.
* :data:`BINDINGS` -- how each of those scalars is written into Jaxley. One scalar can
  drive several Jaxley parameters: the release kinetics of an excitatory terminal
  (``k_minus``, ``U``, ``tau_rec``) are a property of the presynaptic cell, so EE and EI
  synapses share them while keeping independent peak conductances.

Optimisation happens in an unconstrained space ``theta`` mapped into the physical range by
a sigmoid, logarithmically for quantities that span decades::

    log scale:    value = lo * (hi / lo) ** sigmoid(theta)
    linear scale: value = lo + (hi - lo) * sigmoid(theta)

This is used instead of :class:`jaxley.ParamTransform` so that the background-drive
parameters -- which are not Jaxley parameters at all -- go through the same machinery.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class ParamSpec:
    """One trainable scalar as seen by the optimiser.

    Attributes:
        name: human-readable label, e.g. ``"gS_EE"``.
        lo, hi: physical bounds.
        init: initial physical value.
        log: whether to interpolate logarithmically between ``lo`` and ``hi``.
        drive: True for background-drive parameters, which are applied outside Jaxley.
    """

    name: str
    lo: float
    hi: float
    init: float
    log: bool = True
    drive: bool = False


@dataclass(frozen=True)
class Binding:
    """Writes one :class:`ParamSpec` into one Jaxley parameter.

    Attributes:
        param: name of the driving :class:`ParamSpec`.
        target: ``"edges:<SynapseName>"`` or ``"cells:exc"`` / ``"cells:inh"``.
        key: the Jaxley parameter key, e.g. ``"EE_gS"`` or ``"Na_gNa"``.
    """

    param: str
    target: str
    key: str


# Units follow Jaxley's conventions: channel conductances in S/cm^2, synaptic
# conductances in uS, currents in nA, times in ms, potentials in mV.
PARAM_SPECS: list[ParamSpec] = [
    # -- synaptic strength -------------------------------------------------------------
    ParamSpec("gS_EE", 1e-6, 5e-3, 1.5e-4),
    ParamSpec("gS_EI", 1e-6, 5e-3, 2.0e-4),
    ParamSpec("gS_IE", 1e-6, 2e-2, 6.0e-4),
    ParamSpec("gS_II", 1e-6, 2e-2, 3.0e-4),
    # -- synaptic kinetics (property of the presynaptic terminal) ----------------------
    ParamSpec("k_minus_E", 5e-3, 2e-1, 5e-2),
    ParamSpec("k_minus_I", 5e-3, 2e-1, 8e-2),
    ParamSpec("e_syn_I", -90.0, -60.0, -75.0, log=False),
    # -- short-term depression ---------------------------------------------------------
    ParamSpec("U_E", 0.02, 0.8, 0.15),
    ParamSpec("tau_rec_E", 200.0, 20000.0, 3000.0),
    ParamSpec("U_I", 0.02, 0.8, 0.10),
    ParamSpec("tau_rec_I", 200.0, 20000.0, 1500.0),
    # -- excitatory cells --------------------------------------------------------------
    ParamSpec("gNa_E", 1e-2, 2e-1, 5e-2),
    ParamSpec("gK_E", 1e-3, 5e-2, 5e-3),
    ParamSpec("gKm_E", 1e-6, 1e-3, 4e-6),
    ParamSpec("taumax_Km_E", 200.0, 6000.0, 4000.0),
    ParamSpec("gLeak_E", 2e-5, 5e-4, 1e-4),
    ParamSpec("eLeak_E", -80.0, -55.0, -70.0, log=False),
    # -- inhibitory cells --------------------------------------------------------------
    ParamSpec("gNa_I", 1e-2, 3e-1, 5e-2),
    ParamSpec("gK_I", 2e-3, 1e-1, 1e-2),
    ParamSpec("gLeak_I", 2e-5, 5e-4, 1e-4),
    ParamSpec("eLeak_I", -80.0, -55.0, -70.0, log=False),
    # -- background drive (applied in simulate.py, not a Jaxley parameter) -------------
    ParamSpec("i_bg_E", 0.0, 0.08, 0.010, log=False, drive=True),
    ParamSpec("i_bg_I", 0.0, 0.08, 0.010, log=False, drive=True),
    ParamSpec("sigma_E", 0.0, 0.15, 0.020, log=False, drive=True),
    ParamSpec("sigma_I", 0.0, 0.15, 0.020, log=False, drive=True),
]

BINDINGS: list[Binding] = [
    Binding("gS_EE", "edges:EE", "EE_gS"),
    Binding("gS_EI", "edges:EI", "EI_gS"),
    Binding("gS_IE", "edges:IE", "IE_gS"),
    Binding("gS_II", "edges:II", "II_gS"),
    Binding("k_minus_E", "edges:EE", "EE_k_minus"),
    Binding("k_minus_E", "edges:EI", "EI_k_minus"),
    Binding("k_minus_I", "edges:IE", "IE_k_minus"),
    Binding("k_minus_I", "edges:II", "II_k_minus"),
    Binding("e_syn_I", "edges:IE", "IE_e_syn"),
    Binding("e_syn_I", "edges:II", "II_e_syn"),
    Binding("U_E", "edges:EE", "EE_U"),
    Binding("U_E", "edges:EI", "EI_U"),
    Binding("tau_rec_E", "edges:EE", "EE_tau_rec"),
    Binding("tau_rec_E", "edges:EI", "EI_tau_rec"),
    Binding("U_I", "edges:IE", "IE_U"),
    Binding("U_I", "edges:II", "II_U"),
    Binding("tau_rec_I", "edges:IE", "IE_tau_rec"),
    Binding("tau_rec_I", "edges:II", "II_tau_rec"),
    Binding("gNa_E", "cells:exc", "Na_gNa"),
    Binding("gK_E", "cells:exc", "K_gK"),
    Binding("gKm_E", "cells:exc", "Km_gKm"),
    Binding("taumax_Km_E", "cells:exc", "Km_taumax"),
    Binding("gLeak_E", "cells:exc", "Leak_gLeak"),
    Binding("eLeak_E", "cells:exc", "Leak_eLeak"),
    Binding("gNa_I", "cells:inh", "Na_gNa"),
    Binding("gK_I", "cells:inh", "K_gK"),
    Binding("gLeak_I", "cells:inh", "Leak_gLeak"),
    Binding("eLeak_I", "cells:inh", "Leak_eLeak"),
]

PARAM_NAMES = [p.name for p in PARAM_SPECS]
PARAM_INDEX = {p.name: i for i, p in enumerate(PARAM_SPECS)}
N_PARAMS = len(PARAM_SPECS)

#: For each Jaxley parameter (in :data:`BINDINGS` order), the index into ``theta``.
BINDING_THETA_INDEX = np.array([PARAM_INDEX[b.param] for b in BINDINGS], dtype=np.int32)

#: Indices into ``theta`` of the four background-drive parameters.
DRIVE_INDEX = {p.name: i for i, p in enumerate(PARAM_SPECS) if p.drive}


def _sigmoid(x):
    return 1.0 / (1.0 + jnp.exp(-x))


def theta_to_values(theta: jnp.ndarray, specs: list[ParamSpec] = PARAM_SPECS) -> jnp.ndarray:
    """Map unconstrained ``theta`` (n_params,) to physical values (n_params,)."""
    lo = jnp.array([s.lo for s in specs])
    hi = jnp.array([s.hi for s in specs])
    is_log = jnp.array([s.log for s in specs])
    u = _sigmoid(theta)
    linear = lo + (hi - lo) * u
    # For log-scaled parameters `lo` must be positive; substitute dummy bounds in the
    # unused branch so the `where` cannot produce a NaN that would poison the gradient.
    safe_lo = jnp.where(is_log, lo, 1.0)
    safe_hi = jnp.where(is_log, hi, 1.0)
    logarithmic = safe_lo * (safe_hi / safe_lo) ** u
    return jnp.where(is_log, logarithmic, linear)


def values_to_theta(values: np.ndarray, specs: list[ParamSpec] = PARAM_SPECS) -> np.ndarray:
    """Inverse of :func:`theta_to_values` (numpy, used for initialisation)."""
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    for i, s in enumerate(specs):
        if s.log:
            u = np.log(values[i] / s.lo) / np.log(s.hi / s.lo)
        else:
            u = (values[i] - s.lo) / (s.hi - s.lo)
        out[i] = np.log(np.clip(u, 1e-4, 1 - 1e-4) / (1.0 - np.clip(u, 1e-4, 1 - 1e-4)))
    return out


def initial_theta(specs: list[ParamSpec] = PARAM_SPECS) -> np.ndarray:
    return values_to_theta(np.array([s.init for s in specs]), specs)


def unit_cube_to_theta(u: np.ndarray) -> np.ndarray:
    """Map a point in ``[0, 1]^n`` (e.g. a Sobol sample) to ``theta``.

    ``u`` is the position within the physical range, so a Sobol sweep is uniform over the
    *log* range for log-scaled parameters -- which is what you want when a conductance
    spans three decades.
    """
    u = np.clip(np.asarray(u, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(u / (1.0 - u))


def describe(theta: np.ndarray, specs: list[ParamSpec] = PARAM_SPECS) -> dict[str, float]:
    values = np.asarray(theta_to_values(jnp.asarray(theta), specs))
    return {s.name: float(v) for s, v in zip(specs, values)}
