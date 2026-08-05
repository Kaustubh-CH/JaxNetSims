"""Classical (discrete) burst statistics.

This is an *independent* implementation of the same quantities as
:mod:`jaxnetsims.features_jax`, written the obvious non-differentiable way: hard
thresholds, real edge detection, real inter-burst intervals. It exists for two reasons.

1. Reporting. ``ibi_cv`` and per-burst distributions have no good differentiable
   surrogate, but they are what a reader expects to see in a table.
2. Validation. The soft feature function must reproduce these numbers on the recording
   to within tolerance -- otherwise the softening constants (``beta``) are wrong and the
   loss is measuring something other than what it claims. See ``tests/test_features.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class HardBurstStats:
    mean_rate_hz: float  # per unit
    n_bursts: int
    nb_rate_per_min: float
    nb_duration_ms_mean: float
    nb_duty: float
    nb_amplitude_hz: float
    ibi_mean_s: float
    ibi_cv: float
    n_superbursts: int
    sb_rate_per_min: float
    burst_onsets_s: np.ndarray
    burst_offsets_s: np.ndarray

    def as_row(self) -> dict[str, float]:
        return {
            "mean_rate_hz": self.mean_rate_hz,
            "nb_rate_per_min": self.nb_rate_per_min,
            "nb_duration_ms": self.nb_duration_ms_mean,
            "nb_duty": self.nb_duty,
            "nb_amplitude_hz": self.nb_amplitude_hz,
            "ibi_mean_s": self.ibi_mean_s,
            "ibi_cv": self.ibi_cv,
            "sb_rate_per_min": self.sb_rate_per_min,
        }


def detect_bursts(
    r: np.ndarray,
    bin_s: float,
    threshold: float,
    merge_gap_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous above-threshold episodes of ``r``, merged across short gaps.

    Returns ``(onset_bins, offset_bins)``; offsets are exclusive.
    """
    above = (r > threshold).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], above, [0]])))
    starts, stops = edges[::2], edges[1::2]
    if starts.size == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)

    merged: list[list[int]] = []
    for s, e in zip(starts, stops):
        if merged and (s - merged[-1][1]) * bin_s < merge_gap_s:
            merged[-1][1] = e
        else:
            merged.append([int(s), int(e)])
    arr = np.array(merged)
    return arr[:, 0], arr[:, 1]


def hard_stats(
    counts: np.ndarray,
    bin_s: float,
    nb_threshold_sigma: float = 4.0,
    merge_gap_s: float = 0.1,
    sb_gap_multiple: float = 3.0,
    threshold: float | None = None,
) -> HardBurstStats:
    """Classical statistics for a spike-count matrix ``counts[n_units, n_bins]``.

    ``threshold`` overrides the ``mean + k*sigma`` rule; pass the value stored in the
    :class:`~jaxnetsims.features_jax.FeatureContext` to compare like with like.
    """
    counts = np.asarray(counts, dtype=np.float64)
    n_units, n_bins = counts.shape
    total_s = n_bins * bin_s
    r = counts.mean(axis=0)

    if threshold is None:
        threshold = r.mean() + nb_threshold_sigma * r.std()

    onsets, offsets = detect_bursts(r, bin_s, threshold, merge_gap_s)
    n_bursts = int(onsets.size)
    durations_s = (offsets - onsets) * bin_s

    if n_bursts >= 2:
        onset_times = onsets * bin_s
        ibi = np.diff(onset_times)
        ibi_mean, ibi_cv = float(ibi.mean()), float(ibi.std() / ibi.mean())
        # A super-burst is a run of network bursts separated by less than a few median
        # IBIs; the count is the number of such runs.
        n_superbursts = int(1 + np.sum(ibi > sb_gap_multiple * np.median(ibi)))
    else:
        ibi_mean, ibi_cv, n_superbursts = float("nan"), float("nan"), n_bursts

    in_burst = np.zeros(n_bins, dtype=bool)
    for s, e in zip(onsets, offsets):
        in_burst[s:e] = True

    return HardBurstStats(
        mean_rate_hz=float(counts.sum() / n_units / total_s),
        n_bursts=n_bursts,
        nb_rate_per_min=n_bursts / total_s * 60.0,
        nb_duration_ms_mean=float(durations_s.mean() * 1e3) if n_bursts else float("nan"),
        nb_duty=float(in_burst.mean()),
        nb_amplitude_hz=float(r[in_burst].mean() / bin_s) if in_burst.any() else float("nan"),
        ibi_mean_s=ibi_mean,
        ibi_cv=ibi_cv,
        n_superbursts=n_superbursts,
        sb_rate_per_min=n_superbursts / total_s * 60.0,
        burst_onsets_s=onsets * bin_s,
        burst_offsets_s=offsets * bin_s,
    )
