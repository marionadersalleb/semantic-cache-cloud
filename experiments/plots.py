"""Figures for the report (PNG, 200 dpi). Called by run_offline.py and run_e2e.py."""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"baseline_fixed": "#b8c0ca", "baseline_tuned": "#7f93ad", "category_aware": "#4a6fa5",
          "proposed_finetuned": "#e0701f", "proposed_finetuned_category_aware": "#f2a65a",
          "proposed_category_aware": "#4a6fa5"}
LABELS = {"baseline_fixed": "Baseline (fixed 0.80)", "baseline_tuned": "Baseline (tuned global)",
          "category_aware": "Category-aware only", "proposed_finetuned": "Proposed (fine-tuned)",
          "proposed_finetuned_category_aware": "Proposed + category-aware",
          "proposed_category_aware": "Category-aware"}


def _style(ax, title, ylabel):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def metric_bars(results: dict, out: Path) -> None:
    metrics = ["precision", "recall", "f1", "f0_5"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names = list(results)
    w = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = [results[name]["overall"][m] for m in metrics]
        xs = [j + i * w for j in range(len(metrics))]
        ax.bar(xs, vals, w, color=COLORS.get(name), label=LABELS.get(name, name))
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks([j + w * (len(names) - 1) / 2 for j in range(len(metrics))], ["Precision", "Recall", "F1", "F0.5"])
    ax.set_ylim(0, 1.08)
    _style(ax, "Test set: baseline vs. proposed", "Score")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def per_category_f1(results: dict, categories: list[str], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names = list(results)
    w = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = [results[name]["per_category"][c]["f0_5"] for c in categories]
        xs = [j + i * w for j in range(len(categories))]
        ax.bar(xs, vals, w, color=COLORS.get(name), label=LABELS.get(name, name))
    ax.set_xticks([j + w * (len(names) - 1) / 2 for j in range(len(categories))], [c.title() for c in categories])
    ax.set_ylim(0, 1.05)
    _style(ax, "F0.5 per query category (test set)", "F0.5")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def threshold_sweep(sweeps: dict, chosen: dict, global_t: float, out: Path) -> None:
    """Precision/recall vs threshold for each category: shows why one threshold cannot fit all."""
    fig, axes = plt.subplots(1, len(sweeps), figsize=(10, 3.4), sharey=True)
    for ax, (cat, rows) in zip(axes, sweeps.items()):
        t = [r["threshold"] for r in rows]
        ax.plot(t, [r["precision"] for r in rows], color="#4a6fa5", label="Precision")
        ax.plot(t, [r["recall"] for r in rows], color="#e0701f", label="Recall")
        ax.axvline(chosen.get(cat, global_t), color="#222", ls="--", lw=1, label="Chosen (val)")
        ax.axvline(global_t, color="#9aa5b1", ls=":", lw=1, label="Global (val)")
        ax.set_title(cat.title(), fontsize=10)
        ax.set_xlabel("Similarity threshold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Validation score")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def similarity_shift(models: dict, out: Path) -> None:
    """Mean cosine similarity of duplicate vs non-duplicate test pairs, before and after fine-tuning."""
    cats = list(models["base"]["similarity_by_category"])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, c in enumerate(cats):
        for j, (tag, shade) in enumerate((("base", "#7f93ad"), ("finetuned", "#e0701f"))):
            s = models[tag]["similarity_by_category"][c]
            x = i + (j - 0.5) * 0.3
            ax.plot([x, x], [s["non_duplicate_mean"], s["duplicate_mean"]], color=shade, lw=6, solid_capstyle="butt",
                    label=("Pre-trained" if tag == "base" else "Fine-tuned") if i == 0 else None)
            ax.text(x, s["duplicate_mean"] + 0.015, f"gap {s['gap']:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(cats)), [c.title() for c in cats])
    _style(ax, "Separation between duplicate (top) and non-duplicate (bottom) pairs", "Mean cosine similarity")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def auc_bars(models: dict, out: Path) -> None:
    """Threshold-free ranking quality (ROC-AUC) per category, pre-trained vs fine-tuned."""
    cats = [c for c in models["base"]["auc"] if c != "overall"] + ["overall"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for j, (tag, color, label) in enumerate((("base", "#7f93ad", "Pre-trained"), ("finetuned", "#e0701f", "Fine-tuned"))):
        vals = [models[tag]["auc"][c] for c in cats]
        xs = [i + (j - 0.5) * 0.38 for i in range(len(cats))]
        ax.bar(xs, vals, 0.38, color=color, label=label)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.004, f"{v:.3f}", ha="center", fontsize=7)
    lo = min(min(models[t]["auc"][c] for c in cats) for t in ("base", "finetuned"))
    ax.set_ylim(max(0.5, lo - 0.05), 1.0)
    ax.set_xticks(range(len(cats)), [c.title() for c in cats])
    _style(ax, "Ranking quality of the embedding (ROC-AUC, test set)", "ROC-AUC")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def scaling(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot([r["cache_entries"] for r in rows], [r["ms_per_lookup"] for r in rows], marker="o", color="#4a6fa5")
    ax.set_xscale("log")
    ax.set_xlabel("Cached questions (log scale)")
    _style(ax, f"FAISS lookup latency on EC2 {os.environ.get('INSTANCE_TYPE', 'instance')}", "ms per lookup")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def e2e_latency(summary: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    names = list(summary)
    hit = [summary[n]["mean_hit_latency_ms"] or 0 for n in names]
    miss = [summary[n]["mean_miss_latency_ms"] or 0 for n in names]
    xs = range(len(names))
    ax.bar([x - 0.2 for x in xs], miss, 0.4, color="#d97706", label="Miss (LLM called)")
    ax.bar([x + 0.2 for x in xs], hit, 0.4, color="#1f9d55", label="Hit (served from cache)")
    ax.set_yscale("log")
    ax.set_xticks(list(xs), [LABELS.get(n, n) for n in names], fontsize=8)
    _style(ax, "End-to-end latency on AWS (log scale)", "Mean latency (ms)")
    for x, m, h in zip(xs, miss, hit):
        ax.text(x - 0.2, m * 1.08, f"{m:.0f}", ha="center", fontsize=7)
        ax.text(x + 0.2, h * 1.08, f"{h:.0f}", ha="center", fontsize=7)
    ax.set_ylim(top=max(miss) * 4)
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
