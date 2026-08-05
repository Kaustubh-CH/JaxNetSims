"""Short-term-depressing ionotropic synapse.

Jaxley ships :class:`~jaxley.synapses.IonotropicSynapse`, whose graded release
``s_inf = 1 / (1 + exp((v_th - v_pre) / delta))`` is already smooth and differentiable.
:class:`DepressingSynapse` keeps that release model and adds a Tsodyks--Markram resource
variable::

    dR/dt = (1 - R) / tau_rec  -  U * R * s_inf(v_pre)
    I_syn = gS * R * s * (v_post - e_syn)

``tau_rec`` on the order of seconds is what produces **super-bursts**: synaptic resources
deplete over a run of network bursts and then slowly recover, so bursts arrive in clusters
rather than at a constant rate. Adaptation alone (the ``Km`` current) sets the duration and
spacing of individual network bursts but has no mechanism on the 10 s timescale.
"""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp
from jaxley.solver_gate import save_exp
from jaxley.synapses.synapse import Synapse


class DepressingSynapse(Synapse):
    """Ionotropic synapse with Tsodyks--Markram short-term depression.

    Parameters (Jaxley point-process convention: conductance in uS, current in nA):
        gS: maximal conductance
        e_syn: reversal potential (mV) -- ~0 for excitatory, ~-75 for inhibitory
        k_minus: unbinding rate of the postsynaptic receptor (1/ms)
        v_th, delta: half-activation and slope of presynaptic release (mV)
        U: fraction of available resources used per unit release
        tau_rec: recovery time constant of the resource pool (ms)
    """

    def __init__(self, name: Optional[str] = None):
        super().__init__(name)
        prefix = self._name
        self.synapse_params = {
            f"{prefix}_gS": 1e-4,
            f"{prefix}_e_syn": 0.0,
            f"{prefix}_k_minus": 0.025,
            f"{prefix}_v_th": -35.0,
            f"{prefix}_delta": 10.0,
            f"{prefix}_U": 0.2,
            f"{prefix}_tau_rec": 2000.0,
        }
        self.synapse_states = {f"{prefix}_s": 0.0, f"{prefix}_R": 1.0}

    def update_states(self, states, delta_t, pre_voltage, post_voltage, params):
        prefix = self._name
        v_th = params[f"{prefix}_v_th"]
        delta = params[f"{prefix}_delta"]
        k_minus = params[f"{prefix}_k_minus"]
        u_frac = params[f"{prefix}_U"]
        tau_rec = params[f"{prefix}_tau_rec"]

        s_inf = 1.0 / (1.0 + save_exp((v_th - pre_voltage) / delta))

        # Receptor state: exact exponential step towards s_inf, as in IonotropicSynapse.
        tau_s = (1.0 - s_inf) / k_minus
        exp_term = save_exp(-delta_t / tau_s)
        new_s = states[f"{prefix}_s"] * exp_term + s_inf * (1.0 - exp_term)

        # Resource state: exact exponential step for the linear ODE
        #   dR/dt = (1 - R)/tau_rec - U * s_inf * R
        # whose rate is `decay` and whose fixed point is `r_inf`.
        r_state = states[f"{prefix}_R"]
        decay = 1.0 / tau_rec + u_frac * s_inf
        r_inf = (1.0 / tau_rec) / decay
        exp_r = save_exp(-delta_t * decay)
        new_r = r_state * exp_r + r_inf * (1.0 - exp_r)

        return {f"{prefix}_s": new_s, f"{prefix}_R": jnp.clip(new_r, 0.0, 1.0)}

    def compute_current(self, states, pre_voltage, post_voltage, params):
        prefix = self._name
        g_syn = params[f"{prefix}_gS"] * states[f"{prefix}_s"] * states[f"{prefix}_R"]
        return g_syn * (post_voltage - params[f"{prefix}_e_syn"])
