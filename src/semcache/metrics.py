"""Evaluation: pair classification metrics and a streaming cache simulation."""
from __future__ import annotations

import time

import numpy as np

from .thresholds import fbeta


def pair_metrics(sims, labels, thresholds) -> dict:
    """thresholds: scalar or per-pair array. A pair is predicted 'cache hit' when sim >= threshold."""
    pred = sims >= thresholds
    y = labels.astype(bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    n = len(y)
    return {
        "n": n,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": fbeta(tp, fp, fn, 1.0),
        "f0_5": fbeta(tp, fp, fn, 0.5),
        "accuracy": (tp + tn) / n if n else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _scores(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """precision, recall, F1, F0.5 for many bootstrap replicates at once. pred, y: (B, n) bool."""
    tp = (pred & y).sum(1)
    fp = (pred & ~y).sum(1)
    fn = (~pred & y).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 1.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
        f05 = np.where(0.25 * p + r > 0, 1.25 * p * r / (0.25 * p + r), 0.0)
    return np.stack([p, r, f1, f05], axis=1)


METRIC_NAMES = ("precision", "recall", "f1", "f0_5")


def bootstrap_ci(pred: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0, ref_pred: np.ndarray | None = None) -> dict:
    """95 % percentile bootstrap CIs over test pairs. With ref_pred, also the paired difference (pred - ref)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    yb = y.astype(bool)[idx]
    s = _scores(pred.astype(bool)[idx], yb)
    out = {m: {"low": float(np.percentile(s[:, i], 2.5)), "high": float(np.percentile(s[:, i], 97.5))}
           for i, m in enumerate(METRIC_NAMES)}
    if ref_pred is not None:
        d = s - _scores(ref_pred.astype(bool)[idx], yb)
        out["diff_vs_ref"] = {m: {"mean": float(d[:, i].mean()), "low": float(np.percentile(d[:, i], 2.5)),
                                  "high": float(np.percentile(d[:, i], 97.5)),
                                  "p_not_better": float((d[:, i] <= 0).mean())}
                              for i, m in enumerate(METRIC_NAMES)}
    return out


def auc(sims: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC: probability that a random duplicate pair scores higher than a random non-duplicate pair.
    Threshold-free, so it measures how well the embedding RANKS pairs."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels.astype(int), sims)) if 0 < labels.sum() < len(labels) else float("nan")


def simulate_cache(cache_emb, query_emb, labels, query_cats, policy, avg_in_tokens, avg_out_tokens, price_in, price_out) -> dict:
    """Warm cache = all q1 questions; every q2 then arrives as a new query.

    hit        : nearest cached question has similarity >= threshold(category of the query)
    correct hit: the nearest neighbour is the query's own pair AND that pair is a true duplicate
    false hit  : any other hit (the user would receive an answer to a different question)
    Every miss costs one LLM call.
    """
    import faiss

    index = faiss.IndexFlatIP(cache_emb.shape[1])
    index.add(cache_emb)
    t0 = time.perf_counter()
    sims, nn = index.search(query_emb, 1)
    lookup_ms = (time.perf_counter() - t0) * 1000 / len(query_emb)
    sims, nn = sims[:, 0], nn[:, 0]
    thr = policy.thresholds_for(query_cats)
    hit = sims >= thr
    own = nn == np.arange(len(nn))
    y = labels.astype(bool)
    correct = hit & own & y
    false_hit = hit & ~(own & y)
    n = len(y)
    misses = int((~hit).sum())
    cost_per_call = avg_in_tokens / 1e6 * price_in + avg_out_tokens / 1e6 * price_out
    return {
        "queries": n,
        "hit_rate": float(hit.mean()),
        "correct_hits": int(correct.sum()),
        "false_hits": int(false_hit.sum()),
        "hit_precision": float(correct.sum() / hit.sum()) if hit.sum() else 1.0,
        "false_hit_rate": float(false_hit.sum() / n),
        "reuse_captured": float(correct.sum() / y.sum()) if y.sum() else 0.0,
        "llm_calls": misses,
        "llm_calls_saved_pct": 100.0 * (n - misses) / n,
        "est_cost_usd_per_1k_queries": 1000 * misses / n * cost_per_call,
        "lookup_ms_per_query": lookup_ms,
    }


def lookup_scaling(dim: int, sizes=(1_000, 10_000, 50_000, 100_000), n_queries: int = 500, seed: int = 0) -> list[dict]:
    """Latency of one FAISS exact search as the cache grows (synthetic unit vectors)."""
    import faiss

    rng = np.random.default_rng(seed)
    rows = []
    q = rng.standard_normal((n_queries, dim)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for size in sizes:
        x = rng.standard_normal((size, dim)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        index = faiss.IndexFlatIP(dim)
        index.add(x)
        t0 = time.perf_counter()
        for i in range(n_queries):
            index.search(q[i : i + 1], 1)
        rows.append({"cache_entries": size, "ms_per_lookup": (time.perf_counter() - t0) * 1000 / n_queries})
    return rows
