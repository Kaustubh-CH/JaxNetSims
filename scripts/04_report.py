#!/usr/bin/env python
"""Figures and tables comparing the fitted model with the recording.

    python scripts/04_report.py --config configs/well0.yaml

Produces, in the run's output directory:

* ``raster_comparison.png``  -- rate-sorted rasters and population rate, side by side
* ``population_rate.png``    -- population rate with detected bursts and the super-burst
                                envelope, for both
* ``feature_match.png``      -- per-feature z-scores, worst first
* ``loss_curve.png``         -- Stage B loss and gradient norm
* ``report.json``            -- classical statistics and the feature table
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxnetsims.config import load_config
from jaxnetsims.features import hard_stats
from jaxnetsims.features_jax import compute_features
from jaxnetsims.loss import Target, residual_table
from jaxnetsims.model import build_network
from jaxnetsims.params import describe
from jaxnetsims.plotting import (
    compare_rasters,
    feature_comparison,
    loss_curve,
    population_rate_detail,
)
from jaxnetsims.simulate import build_simulator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/well0.yaml")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--theta", default=None,
        help="npz with a 'theta' array; defaults to the Stage B result, "
             "falling back to Stage A",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg.train.out_dir)
    target = Target.load(out_dir / "target.npz")
    ctx = target.ctx

    if args.theta is not None:
        theta = np.load(args.theta)["theta"]
        source = args.theta
    elif (out_dir / "fit.npz").exists():
        theta = np.load(out_dir / "fit.npz")["theta"]
        source = "stage B"
    elif (out_dir / "stage_a.npz").exists():
        theta = np.load(out_dir / "stage_a.npz")["theta"]
        source = "stage A"
    else:
        sys.exit("no fitted parameters found; run scripts/03_train.py first")
    print(f"using parameters from {source}")

    print("simulating at the configured scale ...")
    net, spec = build_network(cfg)
    simulate, sim_spec = build_simulator(net, spec, cfg)
    sim_counts = np.asarray(
        jax.jit(simulate)(jnp.asarray(theta), jax.random.PRNGKey(args.seed))
    )

    data_full = np.load(out_dir / "target_counts.npz")["full"]
    n_bins = sim_counts.shape[1]
    data_counts = data_full[:, :n_bins]

    sim_features = np.asarray(compute_features(jnp.asarray(sim_counts), ctx))
    rows = residual_table(target, sim_features)

    compare_rasters(
        data_counts, sim_counts, ctx, out_dir / "raster_comparison.png",
        title=f"CDKL5 well {cfg.data.well}: recording vs fitted Jaxley network",
    )
    population_rate_detail(data_counts, sim_counts, ctx, out_dir / "population_rate.png")
    feature_comparison(rows, out_dir / "feature_match.png")
    history = out_dir / "stage_b_history.jsonl"
    if history.exists():
        loss_curve(history, out_dir / "loss_curve.png")

    data_stats = hard_stats(data_counts, ctx.bin_s, threshold=ctx.nb_threshold)
    sim_stats = hard_stats(sim_counts, ctx.bin_s, threshold=ctx.nb_threshold)

    print(f"\n{'statistic':22s} {'recording':>12s} {'model':>12s}")
    for key in data_stats.as_row():
        print(f"{key:22s} {data_stats.as_row()[key]:12.3f} {sim_stats.as_row()[key]:12.3f}")

    within = sum(abs(r["z"]) <= 1.0 for r in rows)
    print(f"\n{within}/{len(rows)} features within 1 sigma of the recording")
    print("\nworst-matched features:")
    for row in rows[:10]:
        print(f"  {row['feature']:22s} {row['group']:11s} "
              f"target {row['target']:9.3f}  model {row['simulated']:9.3f}  "
              f"z {row['z']:+7.2f}")

    with open(out_dir / "report.json", "w") as fh:
        json.dump(
            {
                "source": source,
                "parameters": describe(theta),
                "recording": data_stats.as_row(),
                "model": sim_stats.as_row(),
                "features_within_1_sigma": f"{within}/{len(rows)}",
                "features": rows,
            },
            fh,
            indent=2,
        )
    print(f"\nwrote figures and {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
