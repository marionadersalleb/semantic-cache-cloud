"""Offline experiment: data -> embeddings -> categoriser -> threshold tuning -> test evaluation -> cache simulation.

Usage (on the EC2 instance):
    python experiments/run_offline.py            # full run, uploads everything to S3
    python experiments/run_offline.py --test     # tiny synthetic run with a hash embedder (no downloads)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from semcache import data as data_mod  # noqa: E402
from semcache.cache import cosine_rows  # noqa: E402
from semcache.categorizer import CentroidCategorizer  # noqa: E402
from semcache.cloud import Metrics, s3_upload_dir, setup_logging  # noqa: E402
from semcache.config import load_config, paths, set_seed  # noqa: E402
from semcache.metrics import lookup_scaling, pair_metrics, simulate_cache  # noqa: E402
from semcache.thresholds import build_policies, grid, save_policies, sweep  # noqa: E402

log = logging.getLogger("semcache.offline")


def _embed(embedder, splits) -> tuple[dict, dict]:
    emb, timing = {}, {}
    for name, df in splits.items():
        t0 = time.perf_counter()
        e1 = embedder.encode(df.q1.tolist())
        e2 = embedder.encode(df.q2.tolist())
        sec = time.perf_counter() - t0
        emb[name] = (e1, e2)
        timing[name] = {"questions": 2 * len(df), "seconds": round(sec, 2),
                        "questions_per_second": round(2 * len(df) / sec, 1) if sec else None}
        log.info("embedded %s: %d questions in %.1fs", name, 2 * len(df), sec)
    return emb, timing


BASE_NAMES = {"baseline_fixed": "baseline_fixed", "baseline_tuned": "baseline_tuned",
              "proposed_category_aware": "category_aware"}
FT_NAMES = {"baseline_tuned": "proposed_finetuned", "proposed_category_aware": "proposed_finetuned_category_aware"}


def run(cfg: dict, embedder, splits: dict[str, pd.DataFrame], model_tag: str = "base",
        names: dict | None = None) -> tuple[dict, dict, CentroidCategorizer]:
    """Evaluate one embedding model. `names` maps internal policy names to report names (unlisted ones are dropped)."""
    names = names or BASE_NAMES
    emb, timing = _embed(embedder, splits)
    tr, va, te = splits["train"], splits["val"], splits["test"]

    # 1. categoriser on training questions (both sides of every pair)
    cat = CentroidCategorizer().fit(np.vstack(emb["train"]), np.concatenate([tr.category, tr.category]))
    test_pred = cat.predict(emb["test"][1])
    val_pred = cat.predict(emb["val"][1])
    cat_acc = float((test_pred == te.category.to_numpy()).mean())
    confusion = pd.crosstab(te.category, pd.Series(test_pred, name="predicted")).to_dict()
    log.info("categoriser accuracy on test queries: %.3f", cat_acc)

    sims = {k: cosine_rows(*emb[k]) for k in emb}
    y = {k: splits[k].label.to_numpy() for k in splits}

    # 2. thresholds tuned on validation only
    raw_policies, tuning = build_policies(sims["val"], y["val"], val_pred, cfg["thresholds"])
    policies = {}
    for internal, public in names.items():
        p = raw_policies[internal]
        p.name, p.model = public, model_tag
        policies[public] = p
    g = grid(cfg["thresholds"])
    sweeps = {c: sweep(sims["val"][va.category.to_numpy() == c], y["val"][va.category.to_numpy() == c], g)
              for c in sorted(va.category.unique())}

    # 3. test evaluation (pair classification), overall and per true category
    categories = sorted(te.category.unique())
    results = {}
    words = te.q2.str.split().str.len().mean()
    for name, pol in policies.items():
        thr = pol.thresholds_for(test_pred)
        overall = pair_metrics(sims["test"], y["test"], thr)
        per_cat = {}
        for c in categories:
            m = te.category.to_numpy() == c
            per_cat[c] = pair_metrics(sims["test"][m], y["test"][m], thr[m])
        sim = simulate_cache(emb["test"][0], emb["test"][1], y["test"], test_pred, pol,
                             avg_in_tokens=words * 1.3, avg_out_tokens=cfg["simulation"]["avg_output_tokens"],
                             price_in=cfg["llm"]["price_input_per_1m"], price_out=cfg["llm"]["price_output_per_1m"])
        results[name] = {"policy": pol.to_dict(), "overall": overall, "per_category": per_cat, "simulation": sim}

    sim_stats = {}
    for c in categories:
        m = te.category.to_numpy() == c
        s, lab = sims["test"][m], y["test"][m]
        dup, non = float(s[lab == 1].mean()), float(s[lab == 0].mean())
        sim_stats[c] = {"duplicate_mean": dup, "non_duplicate_mean": non, "gap": dup - non}

    report = {
        "model": model_tag,
        "similarity_by_category": sim_stats,
        "embedding_timing": timing,
        "categorizer": {"test_accuracy": cat_acc, "confusion": confusion},
        "tuning": tuning,
        "results": results,
        "sweeps": sweeps,
    }
    return report, policies, cat


def _rel(base: float, new: float) -> float | None:
    return round(100.0 * (new - base) / base, 2) if base else None


def improvements(results: dict, proposed: str, baselines=("baseline_fixed", "baseline_tuned", "category_aware")) -> dict:
    prop = results[proposed]
    out = {}
    for base in baselines:
        if base not in results:
            continue
        b = results[base]
        out[base] = {m: _rel(b["overall"][m], prop["overall"][m]) for m in ("precision", "recall", "f1", "f0_5", "accuracy")}
        out[base]["false_hit_rate"] = _rel(b["simulation"]["false_hit_rate"], prop["simulation"]["false_hit_rate"])
        out[base]["llm_calls"] = _rel(b["simulation"]["llm_calls"], prop["simulation"]["llm_calls"])
    return out


def table_iii(report: dict) -> pd.DataFrame:
    rows = []
    for name, r in report["results"].items():
        o, s = r["overall"], r["simulation"]
        rows.append({"approach": name, "precision": o["precision"], "recall": o["recall"], "f1": o["f1"],
                     "f0_5": o["f0_5"], "hit_rate": s["hit_rate"], "false_hit_rate": s["false_hit_rate"],
                     "llm_calls_saved_pct": s["llm_calls_saved_pct"],
                     "est_cost_usd_per_1k_queries": s["est_cost_usd_per_1k_queries"]})
    return pd.DataFrame(rows).round(4)


def environment() -> dict:
    import importlib.metadata as md

    libs = {}
    for pkg in ("sentence-transformers", "torch", "faiss-cpu", "numpy", "scikit-learn", "datasets", "boto3"):
        try:
            libs[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            libs[pkg] = None
    return {"python": platform.python_version(), "machine": platform.machine(),
            "instance_type": os.environ.get("INSTANCE_TYPE", "local"),
            "instance_id": os.environ.get("INSTANCE_ID", "local"), "cpu_count": os.cpu_count(), "libraries": libs}


def _synthetic_splits(cfg) -> dict:
    """Tiny fake dataset for --test runs (no network)."""
    rng = np.random.default_rng(cfg["seed"])
    vocab = {"general": "travel city money job life friend movie book".split(),
             "medical": "pain fever doctor dose blood heart diabetes pill".split(),
             "programming": "python list error java loop array function compile".split()}
    rows, pid = [], 0
    for c, words in vocab.items():
        for i in range(300):
            base = rng.choice(words, 5).tolist()
            if i % 2:
                q2 = base[:4] + [rng.choice(words)]
                lab = 1
            else:
                q2 = rng.choice(words, 5).tolist()
                lab = 0
            rows.append((pid, c, " ".join(base), " ".join(q2), lab))
            pid += 1
    df = pd.DataFrame(rows, columns=["pair_id", "category", "q1", "q2", "label"])
    idx = rng.permutation(len(df))
    n1, n2 = int(0.7 * len(df)), int(0.85 * len(df))
    return {"train": df.iloc[idx[:n1]], "val": df.iloc[idx[n1:n2]], "test": df.iloc[idx[n2:]]}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="synthetic data + hash embedder, no downloads")
    ap.add_argument("--skip-upload", action="store_true")
    ap.add_argument("--finetune-smoke", action="store_true",
                    help="fine-tune on only 200 pairs to check the training path quickly")
    args = ap.parse_args(argv)

    cfg = load_config()
    if args.test:
        cfg["aws"]["bucket"] = ""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    setup_logging(cfg, f"offline-{run_id}")
    set_seed(cfg["seed"])
    p = paths()
    started = time.perf_counter()

    if args.test:
        from semcache.embedder import HashEmbedder

        embedder, splits, data_summary = HashEmbedder(), _synthetic_splits(cfg), {"synthetic": True}
    else:
        from semcache.embedder import Embedder

        if not (p["data_processed"] / "test.csv").exists():
            data_summary = data_mod.prepare(cfg, p["data_raw"], p["data_processed"])
            (p["data_processed"] / "summary.json").write_text(json.dumps(data_summary, indent=2))
            if not args.skip_upload:
                s3_upload_dir(cfg, p["data_raw"], "data/raw")
                s3_upload_dir(cfg, p["data_processed"], "data/processed")
        else:
            data_summary = json.loads((p["data_processed"] / "summary.json").read_text())
        splits = data_mod.load_splits(p["data_processed"])
        embedder = Embedder(cfg["embedding_model"])

    # ---- (a) pre-trained model: baselines + category-aware ablation
    base_report, policies, cat = run(cfg, embedder, splits, "base", BASE_NAMES)
    results = dict(base_report["results"])
    models = {"base": {k: v for k, v in base_report.items() if k != "results"}}
    cats_by_model = {"base": cat}

    # ---- (b) proposed: fine-tuned model (domain-adapted embeddings)
    ft_report_meta = None
    if cfg.get("finetune", {}).get("enabled") and (not args.test or args.finetune_smoke):
        try:
            from semcache.embedder import Embedder
            from semcache.finetune import finetune, leakage_free_train

            train_ft, removed = leakage_free_train(splits["train"], splits["val"], splits["test"])
            ft_dir = p["artifacts"] / "model_finetuned"
            ft_info = finetune(cfg, train_ft, ft_dir, max_pairs=200 if args.finetune_smoke else None)
            ft_info["pairs_removed_for_leakage"] = removed
            ft_embedder = Embedder(str(ft_dir))
            ft_embedder.name = f"{cfg['embedding_model']} (fine-tuned)"
            ft_report, ft_policies, ft_cat = run(cfg, ft_embedder, splits, "finetuned", FT_NAMES)
            results.update(ft_report["results"])
            policies.update(ft_policies)
            cats_by_model["finetuned"] = ft_cat
            ft_report_meta = {k: v for k, v in ft_report.items() if k != "results"} | {"training": ft_info}
            models["finetuned"] = ft_report_meta
        except Exception:  # keep the baseline results even if fine-tuning fails
            log.exception("fine-tuning failed; continuing with the pre-trained model only")

    proposed = "proposed_finetuned" if "proposed_finetuned" in results else "category_aware"
    report = {
        "run_id": run_id, "seed": cfg["seed"], "embedding_model": embedder.name, "data": data_summary,
        "results": results, "proposed": proposed, "improvement_pct_vs": improvements(results, proposed),
        "models": models,
        "lookup_scaling": lookup_scaling(embedder.dim, sizes=(1_000, 5_000) if args.test else (1_000, 10_000, 50_000, 100_000),
                                         seed=cfg["seed"]),
        "environment": environment(), "total_seconds": round(time.perf_counter() - started, 1), "config": cfg,
    }

    out = p["results"] / f"offline_{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, indent=2, default=float))
    table_iii(report).to_csv(out / "table_iii.csv", index=False)
    save_policies(policies, p["artifacts"] / "thresholds.json")
    for tag, c in cats_by_model.items():
        c.save(p["artifacts"] / f"categorizer_{tag}.json")

    import plots

    cats = sorted(splits["test"].category.unique())
    plots.metric_bars(results, out / "fig_metrics.png")
    plots.per_category_f1(results, cats, out / "fig_per_category.png")
    plots.threshold_sweep(models["base"]["sweeps"], policies["category_aware"].per_category,
                          policies["baseline_tuned"].default, out / "fig_threshold_sweep.png")
    if "finetuned" in models:
        plots.threshold_sweep(models["finetuned"]["sweeps"], policies["proposed_finetuned_category_aware"].per_category,
                              policies["proposed_finetuned"].default, out / "fig_threshold_sweep_finetuned.png")
        plots.similarity_shift(models, out / "fig_similarity_gap.png")
    plots.scaling(report["lookup_scaling"], out / "fig_lookup_scaling.png")

    if not args.skip_upload and not args.test:
        s3_upload_dir(cfg, out, f"results/offline_{run_id}")
        s3_upload_dir(cfg, p["artifacts"], "artifacts")
        m = Metrics(cfg)
        for name, r in report["results"].items():
            m.put("TestF0_5", r["overall"]["f0_5"], Policy=name)
            m.put("SimHitRate", r["simulation"]["hit_rate"], Policy=name)
            m.put("SimFalseHitRate", r["simulation"]["false_hit_rate"], Policy=name)
        m.flush()

    log.info("offline run %s finished in %.1fs -> %s", run_id, report["total_seconds"], out)
    print(table_iii(report).to_string(index=False))
    return report


if __name__ == "__main__":
    main()
