"""Reading MaxWell MaxTwo HD-MEA recordings (``*.h5``).

File layout (verified on ``/home/ktub/CDKL5.h5``)::

    data_store/data0000..N/
        spikes                          (frameno i8, channel i4, amplitude f4)
        groups/routed/frame_nos         (n_frames,) uint64
        groups/routed/channels          (n_channels,) uint16
        settings/sampling               scalar Hz
        settings/mapping                (channel i4, electrode i4, x f8, y f8)
        well_id                         scalar

Spikes are already detected by the acquisition software as threshold crossings, so
they are *unsorted*: one neuron typically appears on several neighbouring electrodes.
:func:`consolidate_units` gives a coarse electrode -> unit grouping for reporting; the
features used for fitting are deliberately unit-count invariant (see
:mod:`jaxnetsims.features_jax`), so the fit does not depend on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np


@dataclass
class WellRecording:
    """Spikes and geometry for one well."""

    well: int
    fs: float
    duration_s: float
    n_electrodes: int
    spike_times_s: np.ndarray  # (n_spikes,) float64, relative to recording start
    spike_electrodes: np.ndarray  # (n_spikes,) int32, index into `positions`
    spike_amplitudes: np.ndarray  # (n_spikes,) float32
    positions: np.ndarray  # (n_electrodes, 2) float64, micrometres
    channels: np.ndarray  # (n_electrodes,) int32, MaxWell channel ids

    @property
    def n_spikes(self) -> int:
        return int(self.spike_times_s.size)

    def mean_firing_rate_hz(self) -> np.ndarray:
        counts = np.bincount(self.spike_electrodes, minlength=self.n_electrodes)
        return counts / self.duration_s


def list_wells(path: str) -> list[tuple[str, int]]:
    """Return ``[(hdf5_group_name, well_id), ...]`` sorted by group name."""
    with h5py.File(path, "r") as fh:
        return [
            (key, int(fh["data_store"][key]["well_id"][()][0]))
            for key in sorted(fh["data_store"])
        ]


def load_well(path: str, well: int) -> WellRecording:
    """Load the spike train and electrode geometry of one well."""
    with h5py.File(path, "r") as fh:
        group_name = None
        for key in sorted(fh["data_store"]):
            if int(fh["data_store"][key]["well_id"][()][0]) == well:
                group_name = key
                break
        if group_name is None:
            raise KeyError(f"well {well} not found in {path}")
        grp = fh["data_store"][group_name]

        fs = float(grp["settings/sampling"][()][0])
        mapping = grp["settings/mapping"][:]
        frame_nos = grp["groups/routed/frame_nos"]
        first_frame = int(frame_nos[0])
        n_frames = int(frame_nos.shape[0])
        spikes = grp["spikes"][:]

    # `mapping` is ordered by channel; build a dense electrode index over it.
    channels = mapping["channel"].astype(np.int32)
    positions = np.stack([mapping["x"], mapping["y"]], axis=1).astype(np.float64)
    channel_to_index = np.full(int(channels.max()) + 1, -1, dtype=np.int32)
    channel_to_index[channels] = np.arange(channels.size, dtype=np.int32)

    times = (spikes["frameno"].astype(np.int64) - first_frame) / fs
    elec = channel_to_index[spikes["channel"].astype(np.int64)]

    # Drop spikes on channels that are not in the mapping (should not happen, but the
    # acquisition software occasionally emits them) and anything outside the frame span.
    keep = (elec >= 0) & (times >= 0.0) & (times < n_frames / fs)
    order = np.argsort(times[keep], kind="stable")

    return WellRecording(
        well=well,
        fs=fs,
        duration_s=n_frames / fs,
        n_electrodes=int(channels.size),
        spike_times_s=times[keep][order],
        spike_electrodes=elec[keep][order].astype(np.int32),
        spike_amplitudes=spikes["amplitude"][keep][order],
        positions=positions,
        channels=channels,
    )


def binned_counts(
    spike_times_s: np.ndarray,
    spike_units: np.ndarray,
    n_units: int,
    bin_s: float,
    t_start_s: float,
    t_stop_s: float,
) -> np.ndarray:
    """Spike counts per unit per bin, shape ``(n_units, n_bins)``.

    This is the data-side counterpart of the simulator's soft-spike matrix; both are fed
    to the *same* feature function so the two sides cannot drift apart.
    """
    n_bins = int(round((t_stop_s - t_start_s) / bin_s))
    sel = (spike_times_s >= t_start_s) & (spike_times_s < t_stop_s)
    times = spike_times_s[sel]
    units = spike_units[sel]
    bins = np.minimum(((times - t_start_s) / bin_s).astype(np.int64), n_bins - 1)
    flat = np.bincount(units.astype(np.int64) * n_bins + bins, minlength=n_units * n_bins)
    return flat.reshape(n_units, n_bins).astype(np.float32)


def consolidate_units(
    rec: WellRecording,
    coincidence_ms: float = 0.5,
    radius_um: float = 40.0,
    min_coincidence_frac: float = 0.30,
    min_excess_ratio: float = 5.0,
) -> np.ndarray:
    """Coarse electrode -> unit grouping, returns ``(n_electrodes,)`` unit labels.

    Two electrodes are merged when they are spatially close *and* fire coincidentally
    far above chance. The excess-ratio criterion matters because this culture bursts
    synchronously: during a network burst nearly every electrode is coincident with
    every other, so a raw coincidence fraction alone would merge the whole array.

    This is a reporting diagnostic (how many neurons is 1020 electrodes really?), not
    a spike sorter, and it is not used by the loss. On ``CDKL5.h5`` the routed electrodes
    sit on a 70 um grid rather than in a dense block, so ``radius_um`` must exceed that
    pitch for any pair to be a candidate, and only about a tenth of electrodes merge --
    over-sampling is much weaker here than on a densely routed block.
    """
    n = rec.n_electrodes
    window_s = coincidence_ms * 1e-3
    duration = rec.duration_s

    by_unit = [
        rec.spike_times_s[rec.spike_electrodes == i] for i in range(n)
    ]
    counts = np.array([t.size for t in by_unit], dtype=np.float64)

    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Only spatially-adjacent pairs are candidates.
    dx = rec.positions[:, None, 0] - rec.positions[None, :, 0]
    dy = rec.positions[:, None, 1] - rec.positions[None, :, 1]
    close = (dx**2 + dy**2) <= radius_um**2
    np.fill_diagonal(close, False)
    pairs = np.argwhere(np.triu(close))

    for i, j in pairs:
        ti, tj = by_unit[i], by_unit[j]
        if ti.size == 0 or tj.size == 0:
            continue
        # Count spikes of the sparser train that have a partner within +/- window.
        lo, hi = (ti, tj) if ti.size <= tj.size else (tj, ti)
        idx = np.searchsorted(hi, lo)
        left = np.clip(idx - 1, 0, hi.size - 1)
        right = np.clip(idx, 0, hi.size - 1)
        nearest = np.minimum(np.abs(hi[left] - lo), np.abs(hi[right] - lo))
        observed = float(np.sum(nearest <= window_s))
        expected = counts[i] * counts[j] * 2.0 * window_s / duration
        frac = observed / lo.size
        if frac >= min_coincidence_frac and observed >= min_excess_ratio * max(expected, 1e-9):
            union(int(i), int(j))

    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int32)
