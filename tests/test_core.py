import numpy as np
import pandas as pd

from semcache.cache import SemanticCache
from semcache.categorizer import CentroidCategorizer
from semcache.config import load_config
from semcache.data import clean_pairs
from semcache.embedder import HashEmbedder
from semcache.llm import MockLLM
from semcache.metrics import pair_metrics, simulate_cache
from semcache.thresholds import ThresholdPolicy, build_policies, confusion, fbeta, tune_threshold


def test_confusion_and_fbeta():
    sims = np.array([0.9, 0.8, 0.6, 0.3])
    y = np.array([1, 0, 1, 0])
    assert confusion(sims, y, 0.7) == (1, 1, 1, 1)
    assert abs(fbeta(1, 1, 1, 1.0) - 0.5) < 1e-9


def test_tune_prefers_separating_threshold():
    sims = np.array([0.95, 0.9, 0.85, 0.6, 0.55, 0.5])
    y = np.array([1, 1, 1, 0, 0, 0])
    t, s = tune_threshold(sims, y, np.round(np.arange(0.5, 1.0, 0.01), 2), 0.5)
    assert 0.6 < t <= 0.85 and s == 1.0


def test_per_category_thresholds_differ():
    cfg = load_config()["thresholds"] | {"min_val_pairs": 2}
    # 'a' separates at ~0.7, 'b' only at ~0.9
    sims = np.array([0.75, 0.72, 0.65, 0.6, 0.95, 0.93, 0.88, 0.86])
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    cats = np.array(["a"] * 4 + ["b"] * 4)
    pols, rep = build_policies(sims, y, cats, cfg)
    pc = pols["proposed_category_aware"].per_category
    assert pc["a"] < pc["b"]
    thr = pols["proposed_category_aware"].thresholds_for(cats)
    assert pair_metrics(sims, y, thr)["f1"] == 1.0


def test_categorizer_and_clean():
    e = HashEmbedder()
    texts = ["python list error", "java loop array", "fever pain doctor", "blood heart dose"]
    cats = ["prog", "prog", "med", "med"]
    c = CentroidCategorizer().fit(e.encode(texts), cats)
    assert c.predict(e.encode(["python array loop"]))[0] == "prog"
    df = pd.DataFrame({"q1": ["Same text", "  ok question here "], "q2": ["same text", "another question"], "label": [1, 0]})
    cleaned, stats = clean_pairs(df, 4, 100)
    assert len(cleaned) == 1 and stats["after_identical_removed"] == 1


def test_cache_hit_and_miss():
    cfg = load_config()
    cfg["llm"]["mock_latency_s"] = 0.0
    e = HashEmbedder()
    cache = SemanticCache(e, None, ThresholdPolicy("t", 0.8), MockLLM(cfg))
    r1 = cache.ask("how to reverse a list in python")
    r2 = cache.ask("how to reverse a list in python please")
    r3 = cache.ask("what causes high fever")
    assert not r1["hit"] and r2["hit"] and not r3["hit"]
    assert cache.summary()["hits"] == 1 and cache.summary()["entries"] == 2


def test_simulation_counts():
    e = HashEmbedder()
    q1 = ["reverse list python", "boil an egg", "heart rate normal"]
    q2 = ["reverse a list in python", "fix a car engine", "normal heart rate"]
    y = np.array([1, 0, 1])
    s = simulate_cache(e.encode(q1), e.encode(q2), y, ["g"] * 3, ThresholdPolicy("t", 0.5), 10, 100, 0.1, 0.4)
    assert s["correct_hits"] == 2 and s["false_hits"] == 0 and s["llm_calls"] == 1


def test_api_with_fakes():
    from fastapi.testclient import TestClient

    from semcache import api

    cfg = load_config()
    cfg["aws"]["bucket"] = ""
    cfg["llm"]["mock_latency_s"] = 0.0
    api.STATE.clear()
    api.STATE.update(api.build_state(cfg, embedder=HashEmbedder(), llm=MockLLM(cfg)))
    with TestClient(api.app) as client:
        pols = client.get("/health").json()["policies"]
        pol = pols[0]
        assert client.post("/ask", json={"query": "reverse a list in python", "policy": pol}).json()["hit"] is False
        assert client.post("/ask", json={"query": "reverse a list in python now", "policy": pol}).json()["hit"] is True
        assert client.get("/stats").json()[pol]["hits"] == 1
        lk = client.post("/lookup", json={"query": "reverse a list in python please", "policy": pol}).json()
        assert lk["would_hit"] is True and client.get("/stats").json()[pol]["queries"] == 2   # lookup stores nothing
        assert "Semantic" in client.get("/").text


def test_leakage_filter():
    from semcache.finetune import leakage_free_train

    tr = pd.DataFrame({"q1": ["a b", "c d", "e f"], "q2": ["x", "y", "Test Q"], "label": [1, 0, 1]})
    va = pd.DataFrame({"q1": ["c d"], "q2": ["zz"]})
    te = pd.DataFrame({"q1": ["qq"], "q2": ["test q"]})
    kept, removed = leakage_free_train(tr, va, te)
    assert removed == 2 and kept.q1.tolist() == ["a b"]
