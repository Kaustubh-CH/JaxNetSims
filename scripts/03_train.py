#!/usr/bin/env python
"""Fit the network to the target: Sobol initialisation, then gradient descent.

    python scripts/01_extract_target.py --config configs/well0.yaml
    python scripts/03_train.py         --config configs/well0.yaml

Stage B checkpoints after every Adam step, so re-running the command resumes where it
left off. Use ``--stage a`` or ``--stage b`` to run only one of the two.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from jaxnetsims.config import load_config
from jaxnetsims.loss import Target
from jaxnetsims.params import describe
from jaxnetsims.train import run_stage_a, run_stage_b


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/well0.yaml")
    parser.add_argument("--stage", choices=["a", "b", "ab"], default="ab")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg.train.out_dir)
    target_path = out_dir / "target.npz"
    if not target_path.exists():
        sys.exit(f"target not found at {target_path}; run scripts/01_extract_target.py first")
    target = Target.load(target_path)

    log_path = out_dir / "train.log"

    def log(message: str) -> None:
        print(message, flush=True)
        with open(log_path, "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}\n")

    log(f"target: {len(target.names)} features from {target.per_window.shape[0]} windows")

    stage_a_path = out_dir / "stage_a.npz"
    if "a" in args.stage:
        stage_a_target_path = out_dir / "target_stage_a.npz"
        if not stage_a_target_path.exists():
            sys.exit(
                f"Stage A target not found at {stage_a_target_path}; re-run "
                f"scripts/01_extract_target.py"
            )
        log("Stage A: Sobol sweep")
        result = run_stage_a(cfg, Target.load(stage_a_target_path), seed=args.seed, log=log)
        np.savez(
            stage_a_path,
            theta=result.theta,
            loss=result.loss,
            all_theta=result.all_theta,
            all_losses=result.all_losses,
        )
        theta0 = result.theta
    elif stage_a_path.exists():
        theta0 = np.load(stage_a_path)["theta"]
        log(f"reusing Stage A result from {stage_a_path}")
    else:
        from jaxnetsims.params import initial_theta

        theta0 = initial_theta()
        log("no Stage A result found; starting Stage B from the default parameters")

    log("initial parameters:\n" + json.dumps(describe(theta0), indent=2))

    if "b" in args.stage:
        log("Stage B: gradient descent")
        theta = run_stage_b(
            cfg, target, theta0, out_dir, seed=args.seed,
            resume=not args.no_resume, log=log,
        )
        log("fitted parameters:\n" + json.dumps(describe(theta), indent=2))


if __name__ == "__main__":
    main()
