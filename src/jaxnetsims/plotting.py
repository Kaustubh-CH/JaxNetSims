"""Figures: rasters, population rate, feature comparison, loss curve."""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jaxnetsims.features import hard_stats
from jaxnetsims.features_jax import FeatureContext

RECORDING_COLOUR = "#2b6cb0"
MODEL_COLOUR = "#c05621"


def _raster_from_counts(counts: np.ndarray, bin_s: float, max_units: int = 400):
    """Scatter coordinates for a raster drawn from a binned count matrix.

    Units are ordered by firing rate so the recording and the model can be read
    side by side even though their unit identities are unrelated.
    """
    order = np.argsort(-counts.sum(axis=1))
    if order.size > max_units:
        order = order[np.linspace(0, order.size - 1, max_units).astype(int)]
    sub = counts[order]
    rows, cols = np.nonzero(sub > 0)
    return cols * bin_s, rows, sub.shape[0]


def compare_rasters(
    data_counts: np.ndarray,
    sim_counts: np.ndarray,
    ctx: FeatureContext,
    path,
    title: str = "",
):
    """Two-column figure: raster over population rate, recording vs model."""
    bin_s = ctx.bin_s
    fig, axes = plt.subplots(
        2, 2, figsize=(13, 7), sharex="col",
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08, "wspace": 0.12},
    )

    for col, (counts, label, colour) in enumerate(
        [
            (data_counts, "recording (CDKL5 well 0)", RECORDING_COLOUR),
            (sim_counts, "Jaxley model", MODEL_COLOUR),
        ]
    ):
        t, y, n_shown = _raster_from_counts(counts, bin_s)
        ax = axes[0, col]
        ax.scatter(t, y, s=0.4, c=colour, marker="|", linewidths=0.4, alpha=0.7)
        ax.set_ylim(-1, n_shown)
        ax.set_ylabel("unit (rate-sorted)" if col == 0 else "")
        ax.set_title(f"{label}   n={counts.shape[0]}", fontsize=11)

        rate = counts.mean(axis=0) / bin_s
        ax = axes[1, col]
        ax.fill_between(np.arange(rate.size) * bin_s, rate, color=colour, lw=0)
        ax.axhline(ctx.nb_threshold / bin_s, color="k", lw=0.8, ls="--",
                   label="network-burst threshold")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("pop. rate (Hz/unit)" if col == 0 else "")
        if col == 0:
            ax.legend(fontsize=8, loc="upper right")

    if title:
        fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def population_rate_detail(
    data_counts: np.ndarray, sim_counts: np.ndarray, ctx: FeatureContext, path
):
    """Population rate with detected bursts marked, plus the super-burst envelope."""
    from jaxnetsims.features_jax import _gaussian_smooth, _soft_burst_mask
    import jax.numpy as jnp

    bin_s = ctx.bin_s
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, counts, label, colour in [
        (axes[0], data_counts, "recording", RECORDING_COLOUR),
        (axes[1], sim_counts, "model", MODEL_COLOUR),
    ]:
        r = counts.mean(axis=0)
        t = np.arange(r.size) * bin_s
        ax.fill_between(t, r / bin_s, color=colour, lw=0, alpha=0.85)
        ax.axhline(ctx.nb_threshold / bin_s, color="k", lw=0.8, ls="--")

        stats = hard_stats(counts, bin_s, threshold=ctx.nb_threshold)
        for onset, offset in zip(stats.burst_onsets_s, stats.burst_offsets_s):
            ax.axvspan(onset, offset, color="k", alpha=0.12, lw=0)

        envelope = np.asarray(
            _gaussian_smooth(
                _soft_burst_mask(jnp.asarray(r), ctx.nb_threshold, ctx.nb_beta),
                ctx.sb_smooth_bins,
            )
        )
        twin = ax.twinx()
        twin.plot(t, envelope, color="k", lw=1.2, alpha=0.7)
        twin.axhline(ctx.sb_threshold, color="k", lw=0.8, ls=":")
        twin.set_ylabel("burst-density envelope", fontsize=8)

        ax.set_ylabel("pop. rate (Hz/unit)")
        ax.set_title(
            f"{label}: {stats.nb_rate_per_min:.1f} bursts/min, "
            f"{stats.nb_duration_ms_mean:.0f} ms, IBI {stats.ibi_mean_s:.2f} s "
            f"(CV {stats.ibi_cv:.2f}), {stats.n_superbursts} super-bursts",
            fontsize=10,
        )
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def feature_comparison(rows: list[dict], path, max_features: int = 40):
    """Horizontal bar chart of per-feature z-scores, worst first."""
    rows = rows[:max_features]
    labels = [r["feature"] for r in rows][::-1]
    z = np.array([r["z"] for r in rows])[::-1]
    groups = [r["group"] for r in rows][::-1]

    palette = {
        "rate": "#2b6cb0",
        "burst": "#c05621",
        "superburst": "#6b46c1",
        "acf": "#2f855a",
        "psd": "#97266d",
    }
    colours = [palette.get(g, "#555555") for g in groups]

    fig, ax = plt.subplots(figsize=(8, 0.26 * len(labels) + 1.5))
    ax.barh(np.arange(len(labels)), z, color=colours)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.axvline(0, color="k", lw=0.8)
    for edge in (-1, 1):
        ax.axvline(edge, color="k", lw=0.6, ls=":")
    ax.set_xlabel("(model - recording) / sigma across recording windows")
    ax.set_title("Feature match (within +/-1 sigma is within recording variability)",
                 fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    ax.legend(handles, palette.keys(), fontsize=8, ncol=5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def loss_curve(history_path, path):
    """Loss and gradient norm against optimisation step."""
    import json

    steps, losses, grads = [], [], []
    with open(history_path) as fh:
        for line in fh:
            rec = json.loads(line)
            steps.append(rec["step"])
            losses.append(rec["loss"])
            grads.append(rec["grad_norm"])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, losses, color=MODEL_COLOUR, lw=1.5)
    ax.set_xlabel("Adam step")
    ax.set_ylabel("loss")
    ax.set_yscale("log")
    twin = ax.twinx()
    twin.plot(steps, grads, color="grey", lw=0.8, alpha=0.7)
    twin.set_ylabel("gradient norm", color="grey")
    twin.set_yscale("log")
    ax.set_title("Stage B: gradient descent on the feature loss", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
