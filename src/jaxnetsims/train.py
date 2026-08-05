"""Two-stage fitting: a coarse global sweep, then gradient descent.

**Why two stages.** The loss surface of a recurrent spiking network is mostly flat: from a
random initialisation the network is usually either silent or in depolarisation block, and
in both regimes every burst feature is pinned at its degenerate value, so the gradient
carries no information about which direction leads to bursting. Stage A finds a starting
point that is at least alive; Stage B then does the actual fitting. Skipping Stage A
reliably wastes a multi-hour run.

**Stage A** is a Sobol sweep over the 25 parameters, evaluated forward-only on a short
window with a smaller network. No gradients, so it is cheap per sample.

**Stage B** is Adam on ``jax.value_and_grad`` of the same loss at full scale, with a fresh
noise seed each step -- the fit should hold for the ensemble of network realisations, not
for one lucky noise trace. Every step is checkpointed to disk so a multi-day run survives
interruption.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats import qmc

from jaxnetsims.loss import Target, build_loss
from jaxnetsims.model import build_network
from jaxnetsims.params import N_PARAMS, PARAM_NAMES, describe, initial_theta, unit_cube_to_theta
from jaxnetsims.simulate import build_simulator


@dataclass
class StageAResult:
    theta: np.ndarray
    loss: float
    all_theta: np.ndarray
    all_losses: np.ndarray


def run_stage_a(cfg, target: Target, seed: int = 0, log=print) -> StageAResult:
    """Sobol sweep at reduced scale; returns the best parameter vector found.

    ``target`` must be the short-window target written by ``01_extract_target.py``
    (``target_stage_a.npz``): a feature context fixes its autocorrelation lags from the
    window it was built on, so the full-length target cannot score a 5 s simulation.
    """
    acfg = cfg.train.stage_a
    net, spec = build_network(cfg, n_neurons=int(acfg.n_neurons))
    simulate, sim_spec = build_simulator(net, spec, cfg, t_ms=float(acfg.t_ms))
    loss_fn = jax.jit(build_loss(simulate, target, cfg))

    n_samples = int(acfg.n_samples)
    sampler = qmc.Sobol(d=N_PARAMS, scramble=True, seed=seed)
    # Sobol sequences are balanced in powers of two; round up and truncate.
    n_pow2 = int(2 ** np.ceil(np.log2(max(n_samples, 2))))
    cube = sampler.random(n_pow2)[:n_samples]

    # Always include the hand-chosen defaults as one candidate -- they encode the
    # biophysics a random draw has no way to know about.
    thetas = np.vstack([initial_theta()[None, :], unit_cube_to_theta(cube)])

    losses = np.full(len(thetas), np.inf)
    key = jax.random.PRNGKey(seed)
    started = time.time()
    for i, theta in enumerate(thetas):
        value = float(loss_fn(jnp.asarray(theta), key))
        losses[i] = value if np.isfinite(value) else np.inf
        if (i + 1) % 8 == 0 or i == 0:
            log(
                f"  stage A {i + 1}/{len(thetas)}  best={np.nanmin(losses):.3f}  "
                f"({(time.time() - started) / (i + 1):.1f} s/sample)"
            )

    best = int(np.argmin(losses))
    log(f"  stage A best loss {losses[best]:.4f} at sample {best}")
    return StageAResult(thetas[best], float(losses[best]), thetas, losses)


def run_stage_b(
    cfg,
    target: Target,
    theta0: np.ndarray,
    out_dir: Path,
    seed: int = 0,
    resume: bool = True,
    log=print,
) -> np.ndarray:
    """Adam on the full-scale loss. Resumable; returns the best theta seen."""
    bcfg = cfg.train.stage_b
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "stage_b_checkpoint.npz"
    history_path = out_dir / "stage_b_history.jsonl"

    net, spec = build_network(cfg)
    simulate, sim_spec = build_simulator(net, spec, cfg)
    loss_fn = build_loss(simulate, target, cfg)
    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    n_grad_seeds = max(int(getattr(bcfg, "grad_seeds", 1)), 1)

    def averaged_value_and_grad(theta, step):
        """Mean loss and gradient over ``n_grad_seeds`` noise realisations.

        A recurrent spiking network is chaotic, so the single-realisation gradient is both
        enormous and erratic -- across consecutive steps its norm was measured swinging
        over four orders of magnitude. Averaging a handful of realisations per step buys
        a usable descent direction at linear cost, and it is also the statistically honest
        objective: the fit should hold for the ensemble, not for one lucky noise trace.

        Realisations that come back non-finite are dropped rather than allowed to poison
        the average. That should no longer happen -- the known cause was the singular
        activation rate fixed in :mod:`jaxnetsims.channels` -- but a single bad seed
        silently turning the parameters to ``nan`` is not a failure mode worth risking on
        a multi-day run. ``(nan, None)`` is returned if every realisation fails, and the
        caller skips the step.
        """
        total_value, total_grad, n_ok = 0.0, None, 0
        for j in range(n_grad_seeds):
            key = jax.random.PRNGKey(seed * 100_000 + step * n_grad_seeds + j)
            value, grad = value_and_grad(theta, key)
            if not (np.isfinite(float(value)) and bool(jnp.isfinite(grad).all())):
                log(f"  step {step}: dropping non-finite realisation {j}")
                continue
            total_value += float(value)
            total_grad = grad if total_grad is None else total_grad + grad
            n_ok += 1
        if n_ok == 0:
            return float("nan"), None
        return total_value / n_ok, total_grad / n_ok

    n_steps = int(bcfg.n_steps)
    schedule = optax.cosine_decay_schedule(
        init_value=float(bcfg.lr),
        decay_steps=max(n_steps, 1),
        alpha=float(bcfg.lr_final_frac),
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(float(bcfg.grad_clip)), optax.adam(schedule)
    )

    theta = jnp.asarray(theta0, dtype=jnp.float32)
    opt_state = optimizer.init(theta)
    start_step = 0
    best_theta, best_loss = np.asarray(theta0, dtype=np.float64), np.inf

    if resume and ckpt_path.exists():
        ckpt = np.load(ckpt_path, allow_pickle=True)
        theta = jnp.asarray(ckpt["theta"])
        opt_state = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(opt_state),
            [jnp.asarray(a) for a in ckpt["opt_state"]],
        )
        start_step = int(ckpt["step"])
        best_theta, best_loss = ckpt["best_theta"], float(ckpt["best_loss"])
        log(f"  resumed from step {start_step} (best loss {best_loss:.4f})")

    for step in range(start_step, n_steps):
        t0 = time.time()
        value, grad = averaged_value_and_grad(theta, step)
        elapsed = time.time() - t0

        if grad is None:
            log(f"  step {step}: every realisation was non-finite, skipping")
            continue
        if value < best_loss:
            best_loss, best_theta = value, np.asarray(theta, dtype=np.float64)

        updates, opt_state = optimizer.update(grad, opt_state, theta)
        theta = optax.apply_updates(theta, updates)

        grad_norm = float(jnp.linalg.norm(grad))
        log(f"  step {step:4d}  loss={value:9.4f}  |g|={grad_norm:8.3e}  {elapsed:6.1f}s")
        with open(history_path, "a") as fh:
            fh.write(
                json.dumps(
                    {
                        "step": step,
                        "loss": value,
                        "grad_norm": grad_norm,
                        "seconds": elapsed,
                    }
                )
                + "\n"
            )

        flat_opt = jax.tree_util.tree_leaves(opt_state)
        np.savez(
            ckpt_path,
            theta=np.asarray(theta),
            opt_state=np.array([np.asarray(a) for a in flat_opt], dtype=object),
            step=step + 1,
            best_theta=best_theta,
            best_loss=best_loss,
        )

    np.savez(
        out_dir / "fit.npz",
        theta=best_theta,
        loss=best_loss,
        names=np.array(PARAM_NAMES),
        values=np.array(list(describe(best_theta).values())),
    )
    log(f"  stage B finished, best loss {best_loss:.4f}")
    return best_theta
