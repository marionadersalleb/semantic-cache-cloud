"""The semantic cache served by the API.

ask(query):
  1. embed the query                        (sentence-transformers, CPU)
  2. predict its category                   (nearest centroid)
  3. find the most similar cached question  (FAISS exact inner product)
  4. hit  -> return the stored answer  if similarity >= threshold(category)
     miss -> call the LLM, store question + answer, return the answer
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np


class SemanticCache:
    def __init__(self, embedder, categorizer, policy, llm, metrics=None):
        import faiss

        self.embedder, self.categorizer, self.policy, self.llm = embedder, categorizer, policy, llm
        self.metrics = metrics
        self.index = faiss.IndexFlatIP(embedder.dim)
        self.questions: list[str] = []
        self.answers: list[str] = []
        self.lock = threading.Lock()
        self.stats = {"queries": 0, "hits": 0, "misses": 0, "input_tokens": 0, "output_tokens": 0}

    def ask(self, query: str) -> dict:
        t0 = time.perf_counter()
        emb = self.embedder.encode([query])
        category = str(self.categorizer.predict(emb)[0]) if self.categorizer else None
        threshold = self.policy.threshold(category)
        with self.lock:
            sim, idx = -1.0, -1
            if self.index.ntotal:
                d, i = self.index.search(emb, 1)
                sim, idx = float(d[0, 0]), int(i[0, 0])
            hit = idx >= 0 and sim >= threshold
            if hit:
                answer, matched = self.answers[idx], self.questions[idx]
        result = {"query": query, "category": category, "threshold": threshold, "similarity": round(sim, 4)}
        if hit:
            result.update(hit=True, answer=answer, matched_question=matched, input_tokens=0, output_tokens=0)
        else:
            gen = self.llm.generate(query)
            with self.lock:
                self.index.add(emb)
                self.questions.append(query)
                self.answers.append(gen["text"])
            result.update(hit=False, answer=gen["text"], matched_question=None,
                          input_tokens=gen["input_tokens"], output_tokens=gen["output_tokens"])
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        result["policy"] = self.policy.name
        self._record(result)
        return result

    def lookup(self, query: str) -> dict:
        """Embed, categorise and search only: never calls the LLM and never stores anything.
        Used by the load test so that it measures the cache's own compute, not the LLM rate limit."""
        t0 = time.perf_counter()
        emb = self.embedder.encode([query])
        category = str(self.categorizer.predict(emb)[0]) if self.categorizer else None
        threshold = self.policy.threshold(category)
        with self.lock:
            sim, idx = -1.0, -1
            if self.index.ntotal:
                d, i = self.index.search(emb, 1)
                sim, idx = float(d[0, 0]), int(i[0, 0])
        ms = round((time.perf_counter() - t0) * 1000, 2)
        if self.metrics:
            self.metrics.put("LookupLatencyMs", ms, "Milliseconds", Policy=self.policy.name)
        return {"query": query, "category": category, "threshold": threshold, "similarity": round(sim, 4),
                "would_hit": idx >= 0 and sim >= threshold, "latency_ms": ms, "policy": self.policy.name}

    def _record(self, r: dict) -> None:
        with self.lock:
            self.stats["queries"] += 1
            self.stats["hits" if r["hit"] else "misses"] += 1
            self.stats["input_tokens"] += r["input_tokens"]
            self.stats["output_tokens"] += r["output_tokens"]
        if self.metrics:
            dims = {"Policy": self.policy.name}
            self.metrics.put("LatencyMs", r["latency_ms"], "Milliseconds", **dims)
            self.metrics.put("CacheHit", 1.0 if r["hit"] else 0.0, "Count", **dims)

    def summary(self) -> dict:
        s = dict(self.stats)
        s["entries"] = self.index.ntotal
        s["hit_rate"] = s["hits"] / s["queries"] if s["queries"] else 0.0
        s["policy"] = self.policy.to_dict()
        return s

    def reset(self) -> None:
        with self.lock:
            self.index.reset()
            self.questions.clear()
            self.answers.clear()
            for k in self.stats:
                self.stats[k] = 0

    # persistence (the API snapshots the cache to S3 so it survives a restart)
    def save(self, folder: str | Path) -> None:
        import faiss

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with self.lock:
            faiss.write_index(self.index, str(folder / "index.faiss"))
            (folder / "entries.json").write_text(json.dumps({"questions": self.questions, "answers": self.answers}))

    def load(self, folder: str | Path) -> bool:
        import faiss

        folder = Path(folder)
        if not (folder / "index.faiss").exists():
            return False
        with self.lock:
            self.index = faiss.read_index(str(folder / "index.faiss"))
            d = json.loads((folder / "entries.json").read_text())
            self.questions, self.answers = d["questions"], d["answers"]
        return True


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity of two normalised matrices."""
    return np.einsum("ij,ij->i", a, b)
