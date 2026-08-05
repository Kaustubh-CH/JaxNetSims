"""Differentiable network-activity features.

There is exactly **one** feature implementation, used for both the recording and the
simulation. It consumes a non-negative matrix ``S[n_units, n_bins]`` of spike counts per
bin -- integer counts on the data side, smooth expected counts on the simulator side --
so the two sides cannot drift apart. :mod:`jaxnetsims.features` provides an independent
*hard* (discrete) implementation used only to validate this one and to report the
classical burst statistics.

Everything here is written in JAX and is differentiable in ``S``. Discrete operations
(thresholding, burst counting) are replaced by smooth surrogates:

* burst mask       ``m(t) = sigmoid((r(t) - theta) / beta)``   instead of ``r > theta``
* burst count      ``sum_t relu(m_t - m_{t-1})``               instead of counting edges
* "unit is active" ``1 - exp(-S)``                             instead of ``S >= 1``

The population signal is ``r(t) = mean_i S[i, t]`` -- mean spikes *per unit* per bin, not a
population total. Observing more units of the same kind therefore leaves every feature
unchanged, which is what lets a 500-neuron model be scored against a 1020-electrode
recording. What the model then has to match is the per-unit firing rate, which is the
right target: on this recording the routed electrodes are 70 um apart and barely
over-sample (see :func:`jaxnetsims.maxwell_io.consolidate_units`).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import jax.numpy as jnp
import numpy as np

EPS = 1e-8


@dataclass(frozen=True)
class FeatureContext:
    """Everything the feature function needs beyond ``S`` itself.

    The thresholds are derived **once** from the target recording and then held fixed for
    the simulation. Recomputing them per-simulation would let the model satisfy the burst
    features by rescaling its overall activity, which is exactly what we are trying to
    measure.
    """

    bin_s: float
    nb_threshold: float  # on r(t), spikes per unit per bin
    nb_beta: float
    sb_threshold: float  # on the smoothed burst envelope
    sb_beta: float
    sb_smooth_bins: int
    rate_quantiles: tuple[float, ...]
    active_rate_hz: float
    acf_lag_bins: tuple[int, ...]
    psd_bands: tuple[tuple[float, float], ...]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "FeatureContext":
        return FeatureContext(
            bin_s=float(d["bin_s"]),
            nb_threshold=float(d["nb_threshold"]),
            nb_beta=float(d["nb_beta"]),
            sb_threshold=float(d["sb_threshold"]),
            sb_beta=float(d["sb_beta"]),
            sb_smooth_bins=int(d["sb_smooth_bins"]),
            rate_quantiles=tuple(float(q) for q in d["rate_quantiles"]),
            active_rate_hz=float(d["active_rate_hz"]),
            acf_lag_bins=tuple(int(l) for l in d["acf_lag_bins"]),
            psd_bands=tuple((float(a), float(b)) for a, b in d["psd_bands"]),
        )


def build_context(cfg, r_reference: np.ndarray, bin_s: float) -> FeatureContext:
    """Derive the fixed thresholds from a reference population trace (the recording)."""
    fcfg = cfg.features
    baseline = float(np.mean(r_reference))
    spread = float(np.std(r_reference))
    nb_threshold = baseline + fcfg.nb_threshold_sigma * spread
    nb_beta = max(fcfg.nb_soft_beta * (nb_threshold - baseline), EPS)

    sb_smooth_bins = max(int(round(fcfg.sb_smooth_s / bin_s)), 1)
    mask = _soft_burst_mask(jnp.asarray(r_reference), nb_threshold, nb_beta)
    envelope = _gaussian_smooth(mask, sb_smooth_bins)
    sb_threshold = float(jnp.mean(envelope) + fcfg.sb_threshold_sigma * jnp.std(envelope))
    sb_beta = max(fcfg.nb_soft_beta * (sb_threshold - float(jnp.mean(envelope))), EPS)

    # Autocorrelation is only estimable out to about half the window; asking for longer
    # lags would leave nothing to average over. The cap also guarantees every lag is
    # shorter than the trace that `compute_features` is later handed.
    n_bins = int(np.size(r_reference))
    max_lag_bins = min(int(round(fcfg.acf_max_lag_s / bin_s)), max(n_bins // 2, 1))
    lags = np.unique(
        np.round(np.geomspace(1, max(max_lag_bins, 2), num=fcfg.acf_n_lags)).astype(int)
    )
    lags = lags[lags < n_bins]

    return FeatureContext(
        bin_s=bin_s,
        nb_threshold=nb_threshold,
        nb_beta=nb_beta,
        sb_threshold=sb_threshold,
        sb_beta=sb_beta,
        sb_smooth_bins=sb_smooth_bins,
        rate_quantiles=tuple(fcfg.rate_quantiles),
        active_rate_hz=float(fcfg.active_rate_hz),
        acf_lag_bins=tuple(int(l) for l in lags),
        psd_bands=tuple((float(a), float(b)) for a, b in fcfg.psd_bands),
    )


# --------------------------------------------------------------------------------------
# smooth primitives
# --------------------------------------------------------------------------------------


def _soft_burst_mask(r: jnp.ndarray, threshold: float, beta: float) -> jnp.ndarray:
    return 1.0 / (1.0 + jnp.exp(-(r - threshold) / beta))


def _gaussian_smooth(x: jnp.ndarray, sigma_bins: int) -> jnp.ndarray:
    """Gaussian smoothing with edge padding, differentiable."""
    if sigma_bins <= 0:
        return x
    half = int(3 * sigma_bins)
    t = jnp.arange(-half, half + 1, dtype=x.dtype)
    kernel = jnp.exp(-0.5 * (t / sigma_bins) ** 2)
    kernel = kernel / jnp.sum(kernel)
    padded = jnp.pad(x, (half, half), mode="edge")
    return jnp.convolve(padded, kernel, mode="valid")


def _soft_unit_active(s: jnp.ndarray) -> jnp.ndarray:
    """Smooth stand-in for "this unit emitted at least one spike in this bin"."""
    return 1.0 - jnp.exp(-s)


def _soft_event_count(mask: jnp.ndarray) -> jnp.ndarray:
    """Number of rising edges of a soft 0/1 mask.

    For a hard mask this is exactly the number of contiguous above-threshold episodes.
    """
    return jnp.sum(jnp.maximum(mask[1:] - mask[:-1], 0.0)) + mask[0]


# --------------------------------------------------------------------------------------
# feature vector
# --------------------------------------------------------------------------------------

RATE_NAMES = ["log_mean_rate_hz", "soft_active_frac"]
BURST_NAMES = [
    "nb_rate_per_min",
    "nb_duty",
    "log_nb_duration_ms",
    "nb_amplitude_hz",
    "nb_participation",
    "log_ibi_mean_s",
    "r_cv",
]
SUPERBURST_NAMES = ["sb_rate_per_min", "sb_duty", "log_sb_duration_s", "sb_modulation"]


def feature_names(ctx: FeatureContext) -> list[str]:
    names = list(RATE_NAMES)
    names += [f"log_rate_q{int(q * 100):02d}" for q in ctx.rate_quantiles]
    names += list(BURST_NAMES)
    names += list(SUPERBURST_NAMES)
    names += [f"acf_lag{lag}" for lag in ctx.acf_lag_bins]
    names += [f"log_psd_{lo:g}_{hi:g}" for lo, hi in ctx.psd_bands]
    return names


def feature_groups(ctx: FeatureContext) -> list[str]:
    groups = ["rate"] * len(RATE_NAMES)
    groups += ["rate"] * len(ctx.rate_quantiles)
    groups += ["burst"] * len(BURST_NAMES)
    groups += ["superburst"] * len(SUPERBURST_NAMES)
    groups += ["acf"] * len(ctx.acf_lag_bins)
    groups += ["psd"] * len(ctx.psd_bands)
    return groups


def population_rate(s: jnp.ndarray) -> jnp.ndarray:
    """``r(t)``: mean spikes per unit per bin."""
    return jnp.mean(s, axis=0)


def compute_features(s: jnp.ndarray, ctx: FeatureContext) -> jnp.ndarray:
    """Feature vector for a spike-count matrix ``S[n_units, n_bins]``.

    Differentiable in ``s``. Order matches :func:`feature_names`.
    """
    s = jnp.asarray(s, dtype=jnp.float32)
    n_units, n_bins = s.shape
    bin_s = ctx.bin_s
    total_s = n_bins * bin_s

    # The context fixes the autocorrelation lags from the target recording. Scoring a
    # shorter trace against it would silently compare different quantities, so require
    # the caller to use a window at least as long as the one the target was built from.
    if ctx.acf_lag_bins and max(ctx.acf_lag_bins) >= n_bins:
        raise ValueError(
            f"trace has {n_bins} bins but the feature context needs autocorrelation "
            f"lags up to {max(ctx.acf_lag_bins)}; simulate at least "
            f"{(max(ctx.acf_lag_bins) + 1) * bin_s:.1f} s, or build a context for this "
            f"window length"
        )

    r = population_rate(s)

    # -- firing rate -------------------------------------------------------------------
    mean_rate_hz = jnp.mean(r) / bin_s
    unit_rate_hz = jnp.sum(s, axis=1) / total_s
    sorted_rates = jnp.sort(unit_rate_hz)
    q_idx = jnp.clip(
        (jnp.asarray(ctx.rate_quantiles) * (n_units - 1)).astype(jnp.int32), 0, n_units - 1
    )
    rate_quantiles = sorted_rates[q_idx]
    soft_active = jnp.mean(
        1.0 / (1.0 + jnp.exp(-(unit_rate_hz - ctx.active_rate_hz) / (0.5 * ctx.active_rate_hz)))
    )

    rate_feats = jnp.concatenate(
        [
            jnp.array([jnp.log10(mean_rate_hz + EPS), soft_active]),
            jnp.log10(rate_quantiles + EPS),
        ]
    )

    # -- network bursts ----------------------------------------------------------------
    mask = _soft_burst_mask(r, ctx.nb_threshold, ctx.nb_beta)
    duty = jnp.mean(mask)
    count = _soft_event_count(mask)
    nb_rate_per_min = count / total_s * 60.0
    nb_duration_ms = duty * total_s / (count + EPS) * 1e3
    nb_amplitude_hz = jnp.sum(mask * r) / (jnp.sum(mask) + EPS) / bin_s
    unit_active = _soft_unit_active(s)
    nb_participation = jnp.sum(mask[None, :] * unit_active) / (
        n_units * jnp.sum(mask) + EPS
    )
    ibi_mean_s = total_s / (count + EPS)
    r_cv = jnp.std(r) / (jnp.mean(r) + EPS)

    burst_feats = jnp.array(
        [
            nb_rate_per_min,
            duty,
            jnp.log10(nb_duration_ms + EPS),
            nb_amplitude_hz,
            nb_participation,
            jnp.log10(ibi_mean_s + EPS),
            r_cv,
        ]
    )

    # -- super-bursts ------------------------------------------------------------------
    envelope = _gaussian_smooth(mask, ctx.sb_smooth_bins)
    sb_mask = _soft_burst_mask(envelope, ctx.sb_threshold, ctx.sb_beta)
    sb_duty = jnp.mean(sb_mask)
    sb_count = _soft_event_count(sb_mask)
    sb_rate_per_min = sb_count / total_s * 60.0
    sb_duration_s = sb_duty * total_s / (sb_count + EPS)
    # How strongly burst density is modulated on the super-burst timescale.
    sb_modulation = jnp.std(envelope) / (jnp.mean(envelope) + EPS)

    sb_feats = jnp.array(
        [
            sb_rate_per_min,
            sb_duty,
            jnp.log10(sb_duration_s + EPS),
            sb_modulation,
        ]
    )

    # -- autocorrelation of r(t) -------------------------------------------------------
    centered = r - jnp.mean(r)
    var = jnp.sum(centered * centered) + EPS
    lags = jnp.asarray(ctx.acf_lag_bins)

    def acf_at(lag):
        a = jax_dynamic_tail(centered, lag)
        b = jax_dynamic_head(centered, lag)
        return jnp.sum(a * b) / var

    acf_feats = jnp.stack([acf_at(int(l)) for l in ctx.acf_lag_bins])

    # -- log power spectrum of r(t) ----------------------------------------------------
    window = jnp.hanning(n_bins)
    spectrum = jnp.fft.rfft(centered * window)
    power = jnp.abs(spectrum) ** 2
    freqs = jnp.fft.rfftfreq(n_bins, d=bin_s)
    psd_feats = jnp.stack(
        [
            jnp.log10(
                jnp.sum(power * ((freqs >= lo) & (freqs < hi)))
                / (jnp.sum((freqs >= lo) & (freqs < hi)) + EPS)
                + EPS
            )
            for lo, hi in ctx.psd_bands
        ]
    )

    return jnp.concatenate([rate_feats, burst_feats, sb_feats, acf_feats, psd_feats])


def jax_dynamic_tail(x: jnp.ndarray, lag: int) -> jnp.ndarray:
    return x[lag:]


def jax_dynamic_head(x: jnp.ndarray, lag: int) -> jnp.ndarray:
    return x[: x.shape[0] - lag]
