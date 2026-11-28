"""Download, clean, balance and split the three question-pair datasets.

general      -> Quora Question Pairs (GLUE QQP, train split)
medical      -> Medical Question Pairs (Curai Health, 3,048 doctor-labelled pairs)
programming  -> StackOverflow duplicate questions (MTEB, BEIR layout: queries / corpus / qrels)

Every record becomes:  pair_id, category, q1, q2, label (1 = same meaning, 0 = different).
Each category is balanced to 50 % duplicates / 50 % non-duplicates and capped at
`data.pairs_per_category`, then split train/val/test stratified by category and label.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)
_WS = re.compile(r"\s+")


def _clean(text) -> str:
    return _WS.sub(" ", str(text or "")).strip()


def _balanced_sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    half = n // 2
    parts = []
    for label in (0, 1):
        sub = df[df.label == label]
        k = min(half, len(sub))
        parts.append(sub.sample(n=k, random_state=int(rng.integers(1 << 31))))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- loaders
def load_general(n: int, rng) -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/glue", "qqp", split="train").to_pandas()
    df = ds.rename(columns={"question1": "q1", "question2": "q2"})[["q1", "q2", "label"]]
    # oversample before cleaning so the cap is still reachable after filtering
    df = _balanced_sample(df, min(len(df), n * 3), rng)
    return df.assign(category="general")


def load_medical(n: int, rng) -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset("curaihealth/medical_questions_pairs", split="train").to_pandas()
    df = ds.rename(columns={"question_1": "q1", "question_2": "q2"})[["q1", "q2", "label"]]
    return df.assign(category="medical")


def load_programming(n: int, rng) -> pd.DataFrame:
    """Build pairs from the BEIR-style StackOverflowDupQuestions dataset.

    positive pair = query + a corpus question judged duplicate (qrels score > 0)
    negative pair = query + a candidate from the same query's top-ranked list that is NOT a duplicate
                    (a hard negative: on-topic but a different question)
    """
    from datasets import load_dataset

    name = "mteb/StackOverflowDupQuestions"
    split = "test"
    queries = load_dataset(name, "queries", split=split).to_pandas()
    corpus = load_dataset(name, "corpus", split=split).to_pandas()
    qrels = load_dataset(name, "default", split=split).to_pandas()
    try:
        top = load_dataset(name, "top_ranked", split=split).to_pandas()
    except Exception:  # noqa: BLE001 - optional config
        top = None

    qtext = dict(zip(queries["_id"], queries["text"].map(_clean)))
    ctitle = corpus.get("title", pd.Series([""] * len(corpus))).fillna("")
    ctext = dict(zip(corpus["_id"], (ctitle + " " + corpus["text"].fillna("")).map(_clean)))

    pos = qrels[qrels["score"] > 0]
    positives = {}
    for qid, cid in zip(pos["query-id"], pos["corpus-id"]):
        positives.setdefault(qid, []).append(cid)

    rows = []
    for qid, cids in positives.items():
        if qid in qtext and cids[0] in ctext:
            rows.append((qtext[qid], ctext[cids[0]], 1))
    negatives_pool = list(ctext.keys())
    cand = dict(zip(top["query-id"], top["corpus-ids"])) if top is not None else {}
    for qid in positives:
        if qid not in qtext:
            continue
        options = [c for c in cand.get(qid, []) if c not in positives[qid] and c in ctext]
        cid = options[int(rng.integers(len(options)))] if options else negatives_pool[int(rng.integers(len(negatives_pool)))]
        if cid not in positives[qid]:
            rows.append((qtext[qid], ctext[cid], 0))
    df = pd.DataFrame(rows, columns=["q1", "q2", "label"])
    return df.assign(category="programming")


LOADERS = {"general": load_general, "medical": load_medical, "programming": load_programming}


# --------------------------------------------------------------------------- pipeline
def clean_pairs(df: pd.DataFrame, min_chars: int, max_chars: int) -> tuple[pd.DataFrame, dict]:
    stats = {"input": len(df)}
    df = df.copy()
    df["q1"] = df["q1"].map(_clean).str.slice(0, max_chars)
    df["q2"] = df["q2"].map(_clean).str.slice(0, max_chars)
    df["label"] = df["label"].astype(int)
    df = df.dropna(subset=["q1", "q2"])
    df = df[(df.q1.str.len() >= min_chars) & (df.q2.str.len() >= min_chars)]
    stats["after_length_filter"] = len(df)
    # identical strings are trivial hits and would inflate every method equally
    df = df[df.q1.str.lower() != df.q2.str.lower()]
    stats["after_identical_removed"] = len(df)
    key = df.q1.str.lower() + "||" + df.q2.str.lower()
    df = df[~key.duplicated()]
    stats["after_dedup"] = len(df)
    return df.reset_index(drop=True), stats


def prepare(cfg: dict, raw_dir, out_dir) -> dict:
    """Run the full data pipeline and write raw + processed CSVs. Returns a summary dict."""
    rng = np.random.default_rng(cfg["seed"])
    n = int(cfg["data"]["pairs_per_category"])
    frames, summary = [], {"categories": {}}
    for cat, loader in LOADERS.items():
        log.info("loading %s", cat)
        raw = loader(n, rng)
        raw.to_csv(raw_dir / f"{cat}_raw.csv", index=False)
        cleaned, stats = clean_pairs(raw, cfg["data"]["min_chars"], cfg["data"]["max_chars"])
        balanced = _balanced_sample(cleaned, n, rng)
        stats["final"] = len(balanced)
        stats["duplicates"] = int(balanced.label.sum())
        summary["categories"][cat] = stats
        frames.append(balanced)

    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "pair_id", np.arange(len(df)))
    strat = df.category + "_" + df.label.astype(str)
    tr, va, te = cfg["data"]["split"]
    train, rest = train_test_split(df, train_size=tr, stratify=strat, random_state=cfg["seed"])
    rest_strat = rest.category + "_" + rest.label.astype(str)
    val, test = train_test_split(rest, train_size=va / (va + te), stratify=rest_strat, random_state=cfg["seed"])
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.sort_values("pair_id").to_csv(out_dir / f"{name}.csv", index=False)
        summary[name] = {c: int((part.category == c).sum()) for c in LOADERS}
    summary["total_pairs"] = len(df)
    return summary


def load_splits(out_dir) -> dict[str, pd.DataFrame]:
    return {s: pd.read_csv(out_dir / f"{s}.csv") for s in ("train", "val", "test")}
