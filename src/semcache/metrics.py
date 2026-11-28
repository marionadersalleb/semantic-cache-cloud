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
