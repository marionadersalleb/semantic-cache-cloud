"""End-to-end experiment against the running API (real LLM calls on misses).

For each policy: reset its cache, send N original questions (all misses -> LLM),
then their N paraphrases and some unrelated questions, and record hit/miss, latency and tokens.

Usage (on EC2, after run_offline.py and while the API is running):
    python experiments/run_e2e.py --url http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from semcache.cloud import s3_upload_dir  # noqa: E402
from semcache.config import load_config, paths  # noqa: E402


def pick_queries(test: pd.DataFrame, n_pairs: int, n_unrelated: int, seed: int) -> pd.DataFrame:
    per_cat = max(1, n_pairs // test.category.nunique())
    dups = test[test.label == 1]
    per_cat = min(per_cat, int(dups.groupby("category").size().min()))
    dup = dups.groupby("category").sample(n=per_cat, random_state=seed)
    rest = test[~test.pair_id.isin(dup.pair_id)]
    unrelated = rest.sample(min(n_unrelated, len(rest)), random_state=seed)
    rows = [("original", r.pair_id, r.category, r.q1) for r in dup.itertuples()]
    rows += [("paraphrase", r.pair_id, r.category, r.q2) for r in dup.itertuples()]
    rows += [("unrelated", r.pair_id, r.category, r.q2) for r in unrelated.itertuples()]
    return pd.DataFrame(rows, columns=["phase", "pair_id", "true_category", "query"])


def summarise(df: pd.DataFrame, price_in: float, price_out: float) -> dict:
    hits, misses = df[df.hit], df[~df.hit]
    para = df[df.phase == "paraphrase"]
    unrel = df[df.phase == "unrelated"]
    tokens_in, tokens_out = int(df.input_tokens.sum()), int(df.output_tokens.sum())
    return {
        "requests": len(df),
        "llm_calls": int(len(misses)),
        "hit_rate_all": round(len(hits) / len(df), 4),
        "paraphrase_hit_rate": round(para.hit.mean(), 4) if len(para) else None,
        "unrelated_false_hit_rate": round(unrel.hit.mean(), 4) if len(unrel) else None,
        "mean_hit_latency_ms": round(hits.latency_ms.mean(), 2) if len(hits) else None,
        "mean_miss_latency_ms": round(misses.latency_ms.mean(), 2) if len(misses) else None,
        "p95_latency_ms": round(df.latency_ms.quantile(0.95), 2),
        "mean_latency_ms": round(df.latency_ms.mean(), 2),
        "median_latency_ms": round(statistics.median(df.latency_ms), 2),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "llm_cost_usd": round(tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out, 6),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--policies", nargs="+", default=["baseline_fixed", "baseline_tuned", "proposed_finetuned"])
    args = ap.parse_args(argv)

    cfg = load_config()
    p = paths()
    test = pd.read_csv(p["data_processed"] / "test.csv")
    queries = pick_queries(test, cfg["e2e"]["n_pairs"], cfg["e2e"]["n_unrelated"], cfg["seed"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = p["results"] / f"e2e_{run_id}"
    out.mkdir(parents=True, exist_ok=True)

    http = requests.Session()   # keeps the load balancer's stickiness cookie: every request reaches the same cache
    health = http.get(f"{args.url}/health", timeout=10).json()
    missing = [p for p in args.policies if p not in health["policies"]]
    if missing:
        print(f"skipping policies not served by the API: {missing}")
    args.policies = [p for p in args.policies if p in health["policies"]]
    all_rows, summary = [], {}
    for pol in args.policies:
        http.post(f"{args.url}/reset", params={"policy": pol}, timeout=10)
        rows = []
        for i, q in enumerate(queries.itertuples(), 1):
            t0 = time.perf_counter()
            r = http.post(f"{args.url}/ask", json={"query": q.query, "policy": pol}, timeout=120).json()
            rows.append({**q._asdict(), "policy": pol, "hit": r["hit"], "similarity": r["similarity"],
                         "predicted_category": r["category"], "threshold": r["threshold"],
                         "latency_ms": r["latency_ms"], "client_latency_ms": (time.perf_counter() - t0) * 1000,
                         "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"]})
            if i % 20 == 0:
                print(f"{pol}: {i}/{len(queries)}", flush=True)
        df = pd.DataFrame(rows)
        summary[pol] = summarise(df, cfg["llm"]["price_input_per_1m"], cfg["llm"]["price_output_per_1m"])
        all_rows.append(df)
        print(pol, json.dumps(summary[pol], indent=2))

    pd.concat(all_rows).drop(columns=["Index"], errors="ignore").to_csv(out / "e2e_requests.csv", index=False)
    (out / "e2e_summary.json").write_text(json.dumps({"run_id": run_id, "api": health, "summary": summary}, indent=2))
    import plots

    plots.e2e_latency(summary, out / "fig_e2e_latency.png")
    s3_upload_dir(cfg, out, f"results/e2e_{run_id}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
