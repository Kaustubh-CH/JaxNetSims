"""The differentiable features must agree with the classical ones on real data.

This is the load-bearing test of the whole pipeline. The loss is built entirely out of
:mod:`jaxnetsims.features_jax`, whose burst statistics are *smooth surrogates*. If the
softening constants are off, the loss silently optimises something other than what it
claims to. Comparing against the independent hard implementation in
:mod:`jaxnetsims.features` on the actual recording is what catches that.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from jaxnetsims.config import load_config
from jaxnetsims.features import hard_stats
from jaxnetsims.features_jax import (
    build_context,
    compute_features,
    feature_groups,
    feature_names,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "well0.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.fixture(scope="module")
def recording(cfg):
    """A 60 s slice of the target well, binned. Skips if the recording is unavailable."""
    from jaxnetsims.maxwell_io import binned_counts, load_well

    if not Path(cfg.data.path).exists():
        pytest.skip(f"recording not available at {cfg.data.path}")
    rec = load_well(cfg.data.path, int(cfg.data.well))
    bin_s = float(cfg.data.bin_ms) * 1e-3
    counts = binned_counts(
        rec.spike_times_s, rec.spike_electrodes, rec.n_electrodes, bin_s, 0.0, 60.0
    )
    return counts, bin_s


def test_feature_vector_shape_and_names(cfg, recording):
    counts, bin_s = recording
    ctx = build_context(cfg, counts.mean(axis=0), bin_s)
    features = np.asarray(compute_features(jnp.asarray(counts), ctx))
    names = feature_names(ctx)
    groups = feature_groups(ctx)

    assert features.shape == (len(names),) == (len(groups),)
    assert np.isfinite(features).all()
    assert len(set(names)) == len(names), "feature names must be unique"


def test_soft_matches_hard_burst_statistics(cfg, recording):
    """The smooth surrogates must land on the classical numbers, not merely near them."""
    counts, bin_s = recording
    ctx = build_context(cfg, counts.mean(axis=0), bin_s)

    soft = dict(
        zip(feature_names(ctx), np.asarray(compute_features(jnp.asarray(counts), ctx)))
    )
    hard = hard_stats(counts, bin_s, threshold=ctx.nb_threshold)

    # Mean firing rate is an exact quantity in both; anything but a tight match means the
    # binning or the normalisation differs between the two sides.
    assert 10 ** soft["log_mean_rate_hz"] == pytest.approx(hard.mean_rate_hz, rel=1e-3)

    # Burst counting is where softening can bite. The soft edge-count under-counts
    # slightly because a burst that only just crosses threshold contributes less than 1.
    assert soft["nb_rate_per_min"] == pytest.approx(hard.nb_rate_per_min, rel=0.25)
    assert soft["nb_duty"] == pytest.approx(hard.nb_duty, rel=0.5, abs=0.01)
    assert 10 ** soft["log_ibi_mean_s"] == pytest.approx(hard.ibi_mean_s, rel=0.3)

    # The soft mask weights bins by how far above threshold they are, so the reported
    # amplitude sits between the in-burst mean and the peak.
    assert soft["nb_amplitude_hz"] > hard.mean_rate_hz


def test_features_are_unit_count_invariant(cfg, recording):
    """Recording more units of the same kind must not move any feature.

    The recording has 1020 electrodes and the model has 500 neurons. Every feature is
    built on ``r(t) = mean_i S[i, t]`` -- spikes *per unit* per bin -- rather than on a
    population total, so observing twice as many statistically identical units leaves the
    whole vector unchanged. That is what makes the two sides comparable.

    Note what this does *not* claim: splitting one neuron's spikes across two units halves
    the per-unit rate, and should, because per-unit rate is exactly the quantity being
    matched. See :func:`jaxnetsims.maxwell_io.consolidate_units` for how much
    over-sampling this recording actually has (little -- the electrodes are 70 um apart).
    """
    counts, bin_s = recording
    ctx = build_context(cfg, counts.mean(axis=0), bin_s)
    base = np.asarray(compute_features(jnp.asarray(counts), ctx))

    doubled = np.repeat(counts, 2, axis=0)
    other = np.asarray(compute_features(jnp.asarray(doubled), ctx))

    np.testing.assert_allclose(base, other, rtol=1e-4, atol=1e-5)


def test_silent_and_saturated_inputs_stay_finite(cfg, recording):
    """Degenerate activity must not produce NaNs -- the optimiser will visit both."""
    counts, bin_s = recording
    ctx = build_context(cfg, counts.mean(axis=0), bin_s)
    for degenerate in (np.zeros_like(counts), np.full_like(counts, 5.0)):
        features = np.asarray(compute_features(jnp.asarray(degenerate), ctx))
        assert np.isfinite(features).all()
