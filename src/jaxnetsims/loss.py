"""Feature-matching loss.

The loss compares *statistics* of the activity, never spike times::

    L(theta) = sum_k  w_k * ((f_k(sim) - f_k(data)) / sigma_k)^2   +  regulariser

``sigma_k`` is the spread of feature ``k`` across the ten non-overlapping 30 s windows of
the 300 s recording. This is the natural scale of each feature: a feature that varies a lot
from window to window cannot be fitted more precisely than that, and one that is stable
across windows should be matched tightly. It also removes the need to hand-tune weights per
feature -- only the five per-group weights remain.

The regulariser exists for the early phase of Stage B. A network that is silent or in
depolarisation block has a flat population rate, so every burst feature collapses to the
same value and the gradient carries no information about how to escape. Penalising the mean
rate for leaving a broad plausible band gives a gradient that always points somewhere useful.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from jaxnetsims.features_jax import (
    FeatureContext,
    compute_features,
    feature_groups,
    feature_names,
    population_rate,
)


@dataclass
class Target:
    """The fit target: feature values and their across-window spread."""

    ctx: FeatureContext
    values: np.ndarray  # (n_features,)
    sigma: np.ndarray  # (n_features,)
    names: list[str]
    groups: list[str]
    per_window: np.ndarray  # (n_windows, n_features), kept for reporting

    def save(self, path) -> None:
        np.savez(
            path,
            values=self.values,
            sigma=self.sigma,
            names=np.array(self.names),
            groups=np.array(self.groups),
            per_window=self.per_window,
            ctx_json=np.array(json.dumps(self.ctx.to_dict())),
        )

    @staticmethod
    def load(path) -> "Target":
        data = np.load(path)
        return Target(
            ctx=FeatureContext.from_dict(json.loads(str(data["ctx_json"]))),
            values=data["values"],
            sigma=data["sigma"],
            names=[str(n) for n in data["names"]],
            groups=[str(g) for g in data["groups"]],
            per_window=data["per_window"],
        )


def build_target(counts_per_window: list[np.ndarray], ctx: FeatureContext) -> Target:
    """Feature values and sigmas from the recording, one window at a time.

    ``sigma`` gets a floor of a small fraction of the spread of the feature *across* the
    feature vector, so a feature that happens to be identical in every window (which does
    occur for saturating quantities) cannot dominate the loss with a near-zero divisor.
    """
    per_window = np.stack(
        [np.asarray(compute_features(jnp.asarray(c), ctx)) for c in counts_per_window]
    )
    values = np.median(per_window, axis=0)
    sigma = per_window.std(axis=0, ddof=1) if per_window.shape[0] > 1 else np.ones_like(values)
    floor = 0.02 * np.maximum(np.abs(values), 1e-3)
    sigma = np.maximum(sigma, floor)
    return Target(
        ctx=ctx,
        values=values,
        sigma=sigma,
        names=feature_names(ctx),
        groups=feature_groups(ctx),
        per_window=per_window,
    )


def group_weight_vector(target: Target, weights: dict[str, float]) -> np.ndarray:
    """Per-feature weights, with each group's total weight split across its members.

    Without the split, the 40 autocorrelation lags would outvote the 7 burst features by a
    factor of six purely because there are more of them.
    """
    groups = np.array(target.groups)
    out = np.zeros(len(groups))
    for group in np.unique(groups):
        mask = groups == group
        out[mask] = float(weights.get(str(group), 1.0)) / mask.sum()
    return out


def build_loss(simulate, target: Target, cfg, return_aux: bool = False):
    """Return ``loss(theta, key)``.

    With ``return_aux`` the function instead returns ``(loss, aux)`` where ``aux`` holds
    the simulated feature vector, the per-feature residual and the regulariser -- used by
    the reporting scripts and by the training log.
    """
    ctx = target.ctx
    values = jnp.asarray(target.values)
    inv_sigma = jnp.asarray(1.0 / target.sigma)
    weights = jnp.asarray(group_weight_vector(target, cfg.loss.weights))

    reg_weight = float(cfg.loss.regularizer_weight)
    log_lo = float(np.log(cfg.loss.target_rate_lo))
    log_hi = float(np.log(cfg.loss.target_rate_hi))

    def loss(theta: jnp.ndarray, key: jax.Array):
        counts = simulate(theta, key)
        features = compute_features(counts, ctx)
        residual = (features - values) * inv_sigma
        fit = jnp.sum(weights * residual**2)

        log_rate = jnp.log(jnp.mean(population_rate(counts)) + 1e-9)
        regulariser = reg_weight * (
            jax.nn.relu(log_lo - log_rate) ** 2 + jax.nn.relu(log_rate - log_hi) ** 2
        )
        total = fit + regulariser
        if return_aux:
            return total, {
                "features": features,
                "residual": residual,
                "fit": fit,
                "regulariser": regulariser,
                "counts": counts,
            }
        return total

    return loss


def residual_table(target: Target, features: np.ndarray) -> list[dict]:
    """Per-feature comparison rows, sorted by how badly each feature is matched."""
    rows = [
        {
            "feature": name,
            "group": group,
            "target": float(t),
            "simulated": float(f),
            "sigma": float(s),
            "z": float((f - t) / s),
        }
        for name, group, t, f, s in zip(
            target.names, target.groups, target.values, features, target.sigma
        )
    ]
    return sorted(rows, key=lambda r: -abs(r["z"]))
