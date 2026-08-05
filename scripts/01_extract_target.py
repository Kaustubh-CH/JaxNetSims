#!/usr/bin/env python
"""Turn one well of the recording into the fit target.

Splits the 300 s recording into non-overlapping windows, computes the feature vector on
each, and stores the median as the target with the across-window spread as sigma. Also
prints the classical burst statistics so the target can be sanity-checked against the
numbers in the plan.

    python scripts/01_extract_target.py --config configs/well0.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from jaxnetsims.config import load_config
from jaxnetsims.features import hard_stats
from jaxnetsims.features_jax import FeatureContext, build_context
from jaxnetsims.loss import build_target
from jaxnetsims.maxwell_io import binned_counts, consolidate_units, load_well


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/well0.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg.data
    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading well {dcfg.well} from {dcfg.path} ...")
    rec = load_well(dcfg.path, int(dcfg.well))
    print(
        f"  {rec.n_spikes} spikes, {rec.n_electrodes} electrodes, "
        f"{rec.duration_s:.1f} s at {rec.fs:g} Hz"
    )

    bin_s = float(dcfg.bin_ms) * 1e-3
    window_s = float(dcfg.window_s)
    n_windows = int(rec.duration_s // window_s)
    print(f"  {n_windows} windows of {window_s:g} s")

    def windows_of(length_s: float) -> list[np.ndarray]:
        n = int(rec.duration_s // length_s)
        return [
            binned_counts(
                rec.spike_times_s,
                rec.spike_electrodes,
                rec.n_electrodes,
                bin_s,
                i * length_s,
                (i + 1) * length_s,
            )
            for i in range(n)
        ]

    windows = windows_of(window_s)

    # Thresholds are fixed from the *whole* recording so that every window, and later
    # every simulation, is scored against the same definition of a network burst.
    full = binned_counts(
        rec.spike_times_s, rec.spike_electrodes, rec.n_electrodes, bin_s, 0.0,
        n_windows * window_s,
    )
    ctx = build_context(cfg, full.mean(axis=0), bin_s)
    print(
        f"  network-burst threshold {ctx.nb_threshold:.4f} spikes/unit/bin "
        f"({ctx.nb_threshold / bin_s:.2f} Hz/unit); super-burst threshold "
        f"{ctx.sb_threshold:.4f}"
    )

    target = build_target(windows, ctx)
    target.save(out_dir / "target.npz")
    print(f"  wrote {out_dir / 'target.npz'} ({len(target.names)} features)")

    # Stage A runs on a shorter window to keep the sweep cheap. The autocorrelation lags
    # in a feature context are capped by the window length, so a short simulation cannot
    # be scored against the full-length target -- it needs its own.
    stage_a_s = float(cfg.train.stage_a.t_ms) * 1e-3
    short_windows = windows_of(stage_a_s)
    short_ctx = build_context(cfg, short_windows[0].mean(axis=0), bin_s)
    # Keep the burst thresholds from the full recording; only the lag set should shrink.
    short_ctx = FeatureContext(
        **{
            **short_ctx.to_dict(),
            "nb_threshold": ctx.nb_threshold,
            "nb_beta": ctx.nb_beta,
            "sb_threshold": ctx.sb_threshold,
            "sb_beta": ctx.sb_beta,
        }
    )
    build_target(short_windows, short_ctx).save(out_dir / "target_stage_a.npz")
    print(
        f"  wrote {out_dir / 'target_stage_a.npz'} "
        f"({len(short_windows)} windows of {stage_a_s:g} s)"
    )

    stats = hard_stats(full, bin_s, threshold=ctx.nb_threshold)
    print("\nclassical statistics over the full recording:")
    for key, value in stats.as_row().items():
        print(f"  {key:20s} {value:10.3f}")

    per_window_stats = [hard_stats(w, bin_s, threshold=ctx.nb_threshold) for w in windows]
    summary = {
        "well": int(dcfg.well),
        "n_electrodes": rec.n_electrodes,
        "duration_s": rec.duration_s,
        "n_spikes": rec.n_spikes,
        "full_recording": stats.as_row(),
        "per_window_mean": {
            key: float(np.nanmean([s.as_row()[key] for s in per_window_stats]))
            for key in stats.as_row()
        },
    }

    if bool(dcfg.consolidate_units):
        print("\nconsolidating electrodes into putative units ...")
        labels = consolidate_units(
            rec,
            coincidence_ms=float(dcfg.consolidate_coincidence_ms),
            radius_um=float(dcfg.consolidate_radius_um),
            min_coincidence_frac=float(dcfg.consolidate_coincidence_frac),
        )
        n_units = int(labels.max()) + 1
        print(f"  {rec.n_electrodes} electrodes -> {n_units} putative units")
        unit_counts = binned_counts(
            rec.spike_times_s, labels[rec.spike_electrodes], n_units, bin_s, 0.0,
            n_windows * window_s,
        )
        unit_stats = hard_stats(unit_counts, bin_s)
        print("  statistics after consolidation:")
        for key, value in unit_stats.as_row().items():
            print(f"    {key:20s} {value:10.3f}")
        summary["n_putative_units"] = n_units
        summary["consolidated"] = unit_stats.as_row()
        np.save(out_dir / "electrode_to_unit.npy", labels)

    np.savez(
        out_dir / "target_counts.npz",
        full=full.astype(np.float32),
        window0=windows[0].astype(np.float32),
        bin_s=bin_s,
    )
    with open(out_dir / "target_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote {out_dir / 'target_summary.json'}")


if __name__ == "__main__":
    main()
