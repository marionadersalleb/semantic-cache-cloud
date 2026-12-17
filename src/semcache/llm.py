"""LLM backends: Google Gemini over REST, or a mock with fixed latency (for tests / no key)."""
from __future__ import annotations

import logging
import os
import threading
import time

import requests

log = logging.getLogger(__name__)
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def get_api_key(cfg: dict) -> str | None:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    uri = os.environ.get("SEMCACHE_KEY_S3_URI", "")
    if uri.startswith("s3://"):  # private, encrypted S3 object written by infra/deploy.sh — never in the repo
        try:
            import boto3

            bucket, key = uri[5:].split("/", 1)
            s3 = boto3.client("s3", region_name=cfg["aws"]["region"])
            value = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode().strip()
            if value:
                return value
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read the Gemini key from %s (%s)", uri, exc)
    try:  # fallback: SSM Parameter Store (blocked on some new-account plans)
        import boto3

        ssm = boto3.client("ssm", region_name=cfg["aws"]["region"])
        return ssm.get_parameter(Name=cfg["llm"]["ssm_key_parameter"], WithDecryption=True)["Parameter"]["Value"]
    except Exception as exc:  # noqa: BLE001
        log.warning("no Gemini key found (%s)", exc)
        return None


class _RateLimiter:
    def __init__(self, per_minute: int):
        self.gap = 60.0 / max(per_minute, 1)
        self.last = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            delay = self.last + self.gap - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last = time.monotonic()


class GeminiLLM:
    def __init__(self, cfg: dict, api_key: str):
        self.model = cfg["llm"]["model"]
        self.max_tokens = cfg["llm"]["max_output_tokens"]
        self.key = api_key
        self.limiter = _RateLimiter(cfg["llm"]["requests_per_minute"])
        self.name = f"gemini:{self.model}"

    def generate(self, prompt: str) -> dict:
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": self.max_tokens, "temperature": 0.2},
        }
        for attempt in range(5):
            self.limiter.wait()
            t0 = time.perf_counter()
            r = requests.post(
                GEMINI_URL.format(model=self.model),
                headers={"x-goog-api-key": self.key, "Content-Type": "application/json"},
                json=body,
                timeout=60,
            )
            latency = time.perf_counter() - t0
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt * 3)
                continue
            r.raise_for_status()
            data = r.json()
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            usage = data.get("usageMetadata", {})
            return {
                "text": "".join(p.get("text", "") for p in parts).strip(),
                "input_tokens": usage.get("promptTokenCount", 0),
                "output_tokens": usage.get("candidatesTokenCount", 0),
                "llm_latency_s": latency,
            }
        raise RuntimeError("Gemini request failed after retries (rate limit or server error)")


class MockLLM:
    def __init__(self, cfg: dict):
        self.delay = cfg["llm"]["mock_latency_s"]
        self.name = "mock"

    def generate(self, prompt: str) -> dict:
        time.sleep(self.delay)
        return {
            "text": f"[mock answer] {prompt[:80]}",
            "input_tokens": max(1, int(len(prompt.split()) * 1.3)),
            "output_tokens": 150,
            "llm_latency_s": self.delay,
        }


def make_llm(cfg: dict):
    if cfg["llm"]["provider"] == "gemini":
        key = get_api_key(cfg)
        if key:
            return GeminiLLM(cfg, key)
        log.warning("falling back to MockLLM")
    return MockLLM(cfg)


if __name__ == "__main__":  # python -m semcache.llm   -> lists Flash models and makes one test call
    import json
    import sys

    from .config import load_config

    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    key = get_api_key(cfg)
    if not key:
        sys.exit("No Gemini key: set GEMINI_API_KEY or store it in SSM " + cfg["llm"]["ssm_key_parameter"])
    r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", headers={"x-goog-api-key": key}, timeout=30)
    r.raise_for_status()
    names = [m["name"].split("/")[-1] for m in r.json().get("models", []) if "flash" in m["name"]]
    print("available flash models:", ", ".join(sorted(names)))
    print("configured model:", cfg["llm"]["model"], "(OK)" if cfg["llm"]["model"] in names else "(NOT AVAILABLE - set SEMCACHE_LLM_MODEL)")
    print(json.dumps(GeminiLLM(cfg, key).generate("In one sentence, what is a semantic cache?"), indent=2))
