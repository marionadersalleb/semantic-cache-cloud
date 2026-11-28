"""Load config.yaml and apply environment-variable overrides."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]

ENV_OVERRIDES = {
    "SEMCACHE_REGION": ("aws", "region"),
    "SEMCACHE_BUCKET": ("aws", "bucket"),
    "SEMCACHE_LOG_GROUP": ("aws", "log_group"),
    "SEMCACHE_LLM_PROVIDER": ("llm", "provider"),
    "SEMCACHE_LLM_MODEL": ("llm", "model"),
}


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for env, (section, key) in ENV_OVERRIDES.items():
        if os.environ.get(env):
            cfg[section][key] = os.environ[env]
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def paths() -> dict[str, Path]:
    p = {
        "data_raw": ROOT / "data" / "raw",
        "data_processed": ROOT / "data" / "processed",
        "artifacts": ROOT / "artifacts",
        "results": ROOT / "results",
    }
    for d in p.values():
        d.mkdir(parents=True, exist_ok=True)
    return p
