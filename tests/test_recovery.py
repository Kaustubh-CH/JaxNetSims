"""End-to-end check: can the pipeline recover parameters it generated itself?

This is the test that decides whether a long fit is worth launching. A synthetic target is
produced from a *known* parameter vector; the optimiser starts from a perturbed one and has
to walk back. If it cannot, the fault is in the loss, the gradient or the optimiser
settings -- not in the biology -- and running against the recording would only produce a
confidently wrong answer.

Marked ``slow``: it runs a real (small) optimisation. Deselect with ``-m "not slow"``.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jaxnetsims.config import load_config
from jaxnetsims.features_jax import build_context
from jaxnetsims.loss import build_loss, build_target
from jaxnetsims.model import build_network
from jaxnetsims.params import PARAM_NAMES, initial_theta
from jaxnetsims.simulate import build_simulator

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "well0.yaml"

# Parameters perturbed to create the "wrong" starting point. Kept to the ones with the
# most direct influence on rate and burstiness so a short run can make visible progress.
PERTURBED = {"gS_EE": 0.8, "i_bg_E": -0.8, "gKm_E": 0.8}


@pytest.mark.slow
def test_synthetic_parameter_recovery():
    cfg = load_config(CONFIG)
    cfg.sim.burn_in_ms = 200.0
    cfg.loss.regularizer_weight = 10.0

    net, spec = build_network(cfg, n_neurons=60)
    simulate, sim_spec = build_simulator(net, spec, cfg, t_ms=3000.0)
    sim_jit = jax.jit(simulate)

    theta_true = initial_theta()
    key = jax.random.PRNGKey(0)

    # Two noise realisations of the same parameters give the target its sigmas, so the
    # loss knows how much of the feature spread is irreducible noise.
    reference = [
        np.asarray(sim_jit(jnp.asarray(theta_true), jax.random.PRNGKey(s)))
        for s in (0, 1, 2)
    ]
    ctx = build_context(cfg, reference[0].mean(axis=0), sim_spec.bin_s)
    target = build_target(reference, ctx)

    loss_fn = build_loss(simulate, target, cfg)
    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    theta = np.asarray(theta_true, dtype=np.float64).copy()
    for name, delta in PERTURBED.items():
        theta[PARAM_NAMES.index(name)] += delta
    theta = jnp.asarray(theta, dtype=jnp.float32)

    initial_loss = float(value_and_grad(theta, key)[0])
    true_loss = float(value_and_grad(jnp.asarray(theta_true, jnp.float32), key)[0])
    assert initial_loss > true_loss, (
        "the perturbation did not raise the loss, so this test cannot measure recovery"
    )

    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.05))
    opt_state = optimizer.init(theta)
    losses = [initial_loss]
    for step in range(25):
        value, grad = value_and_grad(theta, jax.random.PRNGKey(step))
        assert np.isfinite(float(value)), f"non-finite loss at step {step}"
        updates, opt_state = optimizer.update(grad, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        losses.append(float(value))

    best = min(losses)
    assert best < initial_loss, (
        f"loss did not decrease: started at {initial_loss:.3f}, best {best:.3f}"
    )
    # Recover a clear majority of the gap between the perturbed and the true parameters.
    recovered = (initial_loss - best) / max(initial_loss - true_loss, 1e-6)
    assert recovered > 0.5, (
        f"only closed {recovered:.0%} of the gap to the true parameters "
        f"(start {initial_loss:.3f}, best {best:.3f}, true {true_loss:.3f})"
    )
