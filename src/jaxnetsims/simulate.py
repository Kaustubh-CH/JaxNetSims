"""Memory-bounded, differentiable simulation returning a binned soft-spike matrix.

``jx.integrate`` records every state at every timestep. At the target scale -- 500 neurons,
30 s, dt = 0.05 ms -- that is 600 000 steps and roughly 1.2 GB of voltages on the forward
pass alone, before autodiff doubles it. The features never look at the voltage anyway; they
only need spike counts in 20 ms bins.

So the loop is written directly on top of
:func:`jaxley.integrate.build_init_and_step_fn` as a **two-level scan**:

* inner scan -- one bin's worth of timesteps (400 at the default settings), emits nothing,
  accumulates a soft spike count per neuron;
* outer scan -- one entry per bin, emits ``S[n_neurons, n_bins]``.

The inner body is wrapped in :func:`jax.checkpoint`, so the backward pass stores only the
per-bin state and recomputes within a bin. Peak memory drops from ~1.2 GB to a few hundred
megabytes and the output is ~3 MB.

**Soft spike count.** A spike is counted as an upward crossing of ``v_soft_th``::

    g(t) = sigmoid((v(t) - v_soft_th) / v_soft_beta)
    count = sum_t relu(g(t) - g(t - 1))

Each action potential contributes ~1.0 regardless of its width, so no calibration constant
is needed and the quantity matches what the MEA reports (threshold crossings). It is smooth
in ``v``, hence differentiable in the parameters.

**Background drive.** Per-neuron Ornstein-Uhlenbeck noise is generated *inside* the scan
rather than passed in as a stimulus array -- an OU trace of shape (500, 600 000) would cost
more memory than the simulation it drives. The unit-variance OU state carries no
parameters; ``i_bg`` and ``sigma`` scale it, so both stay differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxley.integrate import build_init_and_step_fn

from jaxnetsims.params import BINDING_THETA_INDEX, BINDINGS, DRIVE_INDEX, theta_to_values


def theta_to_jaxley_params(values: jnp.ndarray) -> list[dict[str, jnp.ndarray]]:
    """Physical parameter values -> the list ``jx.integrate``/``init_fn`` expects.

    The order must match ``net.get_parameters()``, which
    :func:`jaxnetsims.model.build_network` asserts at construction time.
    """
    return [
        {binding.key: jnp.atleast_1d(values[idx])}
        for binding, idx in zip(BINDINGS, BINDING_THETA_INDEX)
    ]


@dataclass
class SimSpec:
    """Resolved timing of one simulation."""

    dt_ms: float
    bin_ms: float
    steps_per_bin: int
    n_bins: int
    n_burn_bins: int

    @property
    def n_output_bins(self) -> int:
        return self.n_bins - self.n_burn_bins

    @property
    def n_steps(self) -> int:
        return self.steps_per_bin * self.n_bins

    @property
    def bin_s(self) -> float:
        return self.bin_ms * 1e-3


def resolve_sim_spec(cfg, t_ms: float | None = None) -> SimSpec:
    scfg = cfg.sim
    t_ms = float(t_ms if t_ms is not None else scfg.t_ms)
    dt_ms, bin_ms = float(scfg.dt_ms), float(scfg.bin_ms)

    steps_per_bin = int(round(bin_ms / dt_ms))
    if not np.isclose(steps_per_bin * dt_ms, bin_ms):
        raise ValueError(f"bin_ms={bin_ms} is not an integer multiple of dt_ms={dt_ms}")

    n_burn_bins = int(round(scfg.burn_in_ms / bin_ms))
    n_bins = int(round(t_ms / bin_ms)) + n_burn_bins
    if n_bins <= n_burn_bins:
        raise ValueError("t_ms must be positive after subtracting the burn-in")
    return SimSpec(dt_ms, bin_ms, steps_per_bin, n_bins, n_burn_bins)


def build_simulator(net, spec, cfg, t_ms: float | None = None):
    """Return ``(simulate, sim_spec)``.

    ``simulate(theta, key) -> S[n_neurons, n_output_bins]`` is differentiable in ``theta``
    and jittable. ``key`` selects the background-noise realisation; resampling it between
    optimisation steps turns the fit into a stochastic-gradient problem over network
    realisations rather than an overfit to one noise seed.
    """
    scfg = cfg.sim
    sim = resolve_sim_spec(cfg, t_ms)

    net.to_jax()
    init_fn, step_fn = build_init_and_step_fn(
        net, voltage_solver=scfg.voltage_solver, solver=scfg.solver
    )
    external_inds = {k: v.copy() for k, v in net.external_inds.items()}
    rec_inds = jnp.asarray(net.recordings.rec_index.to_numpy())

    n_neurons = spec.n_neurons
    is_inh = jnp.asarray(spec.is_inhibitory, dtype=jnp.float32)

    dt = sim.dt_ms
    v_th = float(scfg.v_soft_th)
    v_beta = float(scfg.v_soft_beta)
    # OU update: z <- a * z + sqrt(1 - a^2) * eps keeps unit variance for any tau.
    ou_a = float(np.exp(-dt / float(scfg.ou_tau_ms)))
    ou_b = float(np.sqrt(max(1.0 - ou_a**2, 0.0)))

    i_bg_e, i_bg_i = DRIVE_INDEX["i_bg_E"], DRIVE_INDEX["i_bg_I"]
    sigma_e, sigma_i = DRIVE_INDEX["sigma_E"], DRIVE_INDEX["sigma_I"]

    def simulate(theta: jnp.ndarray, key: jax.Array) -> jnp.ndarray:
        # `Module.to_jax()` copies the parameter tables into `net.jaxnodes` / `jaxedges`
        # using `jnp` operations. Run under a JAX trace those produce tracers, which stay
        # attached to the module afterwards -- and `init_fn` reads `jaxnodes` *before*
        # refreshing it, so the next trace would pick up the previous one's tracers and
        # raise `UnexpectedTracerError`. Rebuilding here, at the top of every call, keeps
        # each trace self-contained. This matters as soon as more than one transformed
        # version of `simulate` exists in a process (e.g. a jitted forward pass alongside
        # a jitted gradient).
        net.to_jax()

        values = theta_to_values(theta)
        params = theta_to_jaxley_params(values)
        all_states, all_params = init_fn(params, delta_t=dt)

        i_bg = jnp.where(is_inh > 0, values[i_bg_i], values[i_bg_e])
        sigma = jnp.where(is_inh > 0, values[sigma_i], values[sigma_e])

        def bin_body(carry, _):
            states, z, prev_g, bin_key = carry
            bin_key, sub = jax.random.split(bin_key)
            # One draw per bin instead of one split per timestep; the inner scan just
            # consumes the rows.
            noise = jax.random.normal(sub, (sim.steps_per_bin, n_neurons))

            def step(inner, eps):
                states, z, prev_g, acc = inner
                z = ou_a * z + ou_b * eps
                states = step_fn(
                    states,
                    all_params,
                    {"i": i_bg + sigma * z},
                    external_inds,
                    delta_t=dt,
                )
                v = states["v"][rec_inds]
                g = jax.nn.sigmoid((v - v_th) / v_beta)
                return (states, z, g, acc + jax.nn.relu(g - prev_g)), None

            (states, z, prev_g, acc), _ = jax.lax.scan(
                step, (states, z, prev_g, jnp.zeros(n_neurons)), noise
            )
            return (states, z, prev_g, bin_key), acc

        init_carry = (
            all_states,
            jnp.zeros(n_neurons),
            jnp.zeros(n_neurons),
            key,
        )
        _, counts = jax.lax.scan(
            jax.checkpoint(bin_body), init_carry, None, length=sim.n_bins
        )
        # (n_bins, n_neurons) -> (n_neurons, n_bins), burn-in discarded.
        return counts[sim.n_burn_bins :].T

    return simulate, sim
