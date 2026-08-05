"""Config loading. A config is a plain nested dict with attribute-style access."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class Cfg(dict):
    """Dict that also supports attribute access, recursively."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Cfg({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def load_config(path: str | Path) -> Cfg:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    cfg = _wrap(raw)
    # Resolve the output directory relative to the repo root so scripts can be run
    # from anywhere.
    out = Path(cfg.train.out_dir)
    cfg.train.out_dir = str(out if out.is_absolute() else REPO_ROOT / out)
    return cfg
