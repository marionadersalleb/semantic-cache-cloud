"""Threshold policies and threshold tuning.

baseline_fixed  : one global threshold fixed in advance (GPTCache style, 0.80)
baseline_tuned  : one global threshold chosen on the validation set (strong baseline)
proposed        : one threshold per query category, each chosen on the validation set
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def confusion(sims: np.ndarray, labels: np.ndarray, t: float) -> tuple[int, int, int, int]:
    pred = sims >= t
    labels = labels.astype(bool)
    tp = int((pred & labels).sum())
    fp = int((pred & ~labels).sum())
    fn = int((~pred & labels).sum())
    tn = int((~pred & ~labels).sum())
    return tp, fp, fn, tn


def fbeta(tp: int, fp: int, fn: int, beta: float) -> float:
    b2 = beta * beta
    denom = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / denom if denom else 0.0


def grid(cfg_t: dict) -> np.ndarray:
    return np.round(np.arange(cfg_t["grid_start"], cfg_t["grid_stop"] + 1e-9, cfg_t["grid_step"]), 4)


def tune_threshold(sims, labels, thresholds, beta: float) -> tuple[float, float]:
    """Return (best threshold, best F-beta). Ties go to the higher (safer) threshold."""
    best_t, best_s = float(thresholds[-1]), -1.0
    for t in thresholds:
        s = fbeta(*confusion(sims, labels, t)[:3], beta)
        if s >= best_s:
            best_t, best_s = float(t), s
    return best_t, best_s


def sweep(sims, labels, thresholds) -> list[dict]:
    rows = []
    for t in thresholds:
        tp, fp, fn, tn = confusion(sims, labels, t)
        rows.append(
            {
                "threshold": float(t),
                "precision": tp / (tp + fp) if tp + fp else 1.0,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "f1": fbeta(tp, fp, fn, 1.0),
            }
        )
    return rows


@dataclass
class ThresholdPolicy:
    name: str
    default: float
    per_category: dict[str, float] = field(default_factory=dict)
    model: str = "base"          # which embedding model the thresholds belong to: base | finetuned

    def threshold(self, category: str | None = None) -> float:
        return self.per_category.get(category, self.default) if category else self.default

    def thresholds_for(self, categories) -> np.ndarray:
        return np.array([self.threshold(c) for c in categories], dtype=np.float64)

    def to_dict(self) -> dict:
        return {"name": self.name, "default": self.default, "per_category": self.per_category, "model": self.model}

    @classmethod
    def from_dict(cls, d: dict) -> "ThresholdPolicy":
        return cls(d["name"], d["default"], d.get("per_category", {}), d.get("model", "base"))


def build_policies(val_sims, val_labels, val_pred_cats, cfg_t: dict) -> tuple[dict, dict]:
    """Tune the three policies on the validation set. Returns (policies, tuning report)."""
    g = grid(cfg_t)
    beta = cfg_t["beta"]
    fixed = ThresholdPolicy("baseline_fixed", float(cfg_t["fixed_baseline"]))
    t_global, s_global = tune_threshold(val_sims, val_labels, g, beta)
    tuned = ThresholdPolicy("baseline_tuned", t_global)
    per_cat, report = {}, {"global": {"threshold": t_global, "fbeta": s_global}, "per_category": {}}
    val_pred_cats = np.asarray(val_pred_cats)
    for cat in sorted(set(val_pred_cats.tolist())):
        mask = val_pred_cats == cat
        n = int(mask.sum())
        if n < cfg_t["min_val_pairs"] or val_labels[mask].sum() == 0:
            report["per_category"][cat] = {"threshold": t_global, "fbeta": None, "n_val": n, "fallback": True}
            continue
        t, s = tune_threshold(val_sims[mask], val_labels[mask], g, beta)
        per_cat[cat] = t
        report["per_category"][cat] = {"threshold": t, "fbeta": s, "n_val": n, "fallback": False}
    proposed = ThresholdPolicy("proposed_category_aware", t_global, per_cat)
    policies = {p.name: p for p in (fixed, tuned, proposed)}
    return policies, report


def save_policies(policies: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps({k: p.to_dict() for k, p in policies.items()}, indent=2))


def load_policies(path: str | Path) -> dict:
    return {k: ThresholdPolicy.from_dict(v) for k, v in json.loads(Path(path).read_text()).items()}
