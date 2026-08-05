#!/usr/bin/env python
"""Measure simulation and gradient cost, and project the wall-clock of a full run.

Run this before launching Stage B. On this machine (22 CPU cores, no GPU) the cost of a
gradient step grows roughly linearly in both the number of neurons and the simulated
duration, so a short measurement extrapolates well.

    python scripts/02_benchmark.py --config configs/well0.yaml
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from jaxnetsims.config import load_config
from jaxnetsims.model import build_network
from jaxnetsims.params import initial_theta
from jaxnetsims.simulate import build_simulator


def time_call(fn, *args, repeats: int = 2) -> tuple[float, float]:
    """Returns ``(compile_plus_first_call_s, best_subsequent_call_s)``."""
    t0 = time.time()
    out = fn(*args)
    jax.block_until_ready(out)
    first = time.time() - t0

    best = np.inf
    for _ in range(repeats):
        t0 = time.time()
        out = fn(*args)
        jax.block_until_ready(out)
        best = min(best, time.time() - t0)
    return first, best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/well0.yaml")
    parser.add_argument(
        "--sizes", default="50,100,200",
        help="comma-separated neuron counts to benchmark",
    )
    parser.add_argument("--t-ms", type=float, default=1000.0, help="simulated ms per probe")
    args = parser.parse_args()

    cfg = load_config(args.config)
    theta = jnp.asarray(initial_theta())
    key = jax.random.PRNGKey(0)

    print(f"probe: {args.t_ms:g} ms simulated, dt={cfg.sim.dt_ms} ms, "
          f"burn-in {cfg.sim.burn_in_ms} ms")
    print(f"{'N':>6} {'edges':>7} {'build':>7} {'fwd':>8} {'grad':>8} {'grad/fwd':>9} "
          f"{'us/step':>9}")

    measurements = []
    for n_neurons in [int(s) for s in args.sizes.split(",")]:
        t0 = time.time()
        net, spec = build_network(cfg, n_neurons=n_neurons)
        simulate, sim_spec = build_simulator(net, spec, cfg, t_ms=args.t_ms)
        build_s = time.time() - t0

        fwd = jax.jit(simulate)
        _, fwd_s = time_call(fwd, theta, key)

        grad = jax.jit(jax.grad(lambda th, k: jnp.mean(simulate(th, k))))
        _, grad_s = time_call(grad, theta, key)

        us_per_step = grad_s / sim_spec.n_steps * 1e6
        print(f"{n_neurons:6d} {spec.n_edges:7d} {build_s:6.1f}s {fwd_s:7.2f}s "
              f"{grad_s:7.2f}s {grad_s / fwd_s:8.1f}x {us_per_step:8.1f}")
        measurements.append((n_neurons, grad_s / sim_spec.n_steps))

    # Linear extrapolation in N of the per-step gradient cost.
    sizes = np.array([m[0] for m in measurements], dtype=float)
    per_step = np.array([m[1] for m in measurements])
    slope, intercept = np.polyfit(sizes, per_step, 1)

    print("\nprojected Stage B cost at the configured scale")
    target_n = int(cfg.network.n_neurons)
    sim_ms = float(cfg.sim.t_ms) + float(cfg.sim.burn_in_ms)
    n_steps = sim_ms / float(cfg.sim.dt_ms)
    step_s = (slope * target_n + intercept) * n_steps
    n_opt_steps = int(cfg.train.stage_b.n_steps)
    print(f"  N={target_n}, {cfg.sim.t_ms:g} ms + {cfg.sim.burn_in_ms:g} ms burn-in, "
          f"{n_steps:,.0f} timesteps")
    print(f"  ~{step_s / 60:.1f} min per gradient step")
    print(f"  ~{step_s * n_opt_steps / 3600:.1f} h for {n_opt_steps} Adam steps")

    a_cfg = cfg.train.stage_a
    a_steps = (float(a_cfg.t_ms) + float(cfg.sim.burn_in_ms)) / float(cfg.sim.dt_ms)
    # Stage A is forward-only; the measured ratio above gives the discount.
    a_step_s = (slope * int(a_cfg.n_neurons) + intercept) * a_steps / 4.0
    print(f"  ~{a_step_s * int(a_cfg.n_samples) / 60:.1f} min for Stage A "
          f"({a_cfg.n_samples} samples at N={a_cfg.n_neurons})")
    print("\nExtrapolation is linear in N; check it against the largest size measured.")


if __name__ == "__main__":
    main()
