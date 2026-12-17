"""Load test that drives EC2 Auto Scaling through the Application Load Balancer.

It sends cache lookups (POST /lookup: embed + categorise + FAISS search, no LLM call) from many threads,
so the instances' CPU rises and the target-tracking policy adds instances. Standard library only, so it
runs as-is in AWS CloudShell.

usage: python3 experiments/load_test.py --url http://<alb-dns> --minutes 12 --threads 48
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.request

QUESTIONS = [
    "How do I reverse a list in Python?", "What is the best way to learn machine learning?",
    "How can I lose weight quickly and safely?", "What causes high blood pressure?",
    "How do I merge two dictionaries in Python?", "Why is the sky blue?",
    "What are the side effects of ibuprofen?", "How do I center a div in CSS?",
    "How do I become a better public speaker?", "What is the difference between a list and a tuple?",
    "Is coffee bad for your heart?", "How do I fix a git merge conflict?",
    "What is the capital of Australia?", "How long should I sleep each night?",
    "How do I read a CSV file with pandas?", "What are early symptoms of diabetes?",
    "How do I improve my English writing?", "What does a 404 error mean?",
    "Can stress cause headaches?", "How do I sort a dictionary by value?",
]


def worker(url: str, stop: float, lat: list, errs: list, lock: threading.Lock) -> None:
    while time.time() < stop:
        q = f"{random.choice(QUESTIONS)} (variant {random.randint(1, 10**6)})"
        body = json.dumps({"query": q}).encode()
        req = urllib.request.Request(url + "/lookup", data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                r.read()
            with lock:
                lat.append((time.perf_counter() - t0) * 1000)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errs.append(str(exc)[:80])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="http://<load balancer DNS name>")
    ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--threads", type=int, default=48)
    a = ap.parse_args()
    url = a.url.rstrip("/")
    lat: list[float] = []
    errs: list[str] = []
    lock = threading.Lock()
    stop = time.time() + a.minutes * 60
    threads = [threading.Thread(target=worker, args=(url, stop, lat, errs, lock), daemon=True) for _ in range(a.threads)]
    for t in threads:
        t.start()
    print(f"load test: {a.threads} threads for {a.minutes} min against {url}/lookup  (Ctrl+C stops it)")
    t0, last = time.time(), 0
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(30)
            with lock:
                n, e = len(lat), len(errs)
                recent = lat[last:]
                last = n
            p50 = statistics.median(recent) if recent else float("nan")
            print(f"{(time.time() - t0) / 60:5.1f} min  requests={n:7d}  last-30s rps={len(recent) / 30:6.1f}  "
                  f"p50={p50:7.1f} ms  errors={e}", flush=True)
    except KeyboardInterrupt:
        print("stopped")
    if lat:
        lat.sort()
        print(f"done: {len(lat)} requests, p50 {lat[len(lat) // 2]:.1f} ms, p95 {lat[int(len(lat) * .95)]:.1f} ms, "
              f"errors {len(errs)}")


if __name__ == "__main__":
    main()
