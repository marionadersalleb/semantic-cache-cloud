"""FastAPI service: one semantic cache per threshold policy, sharing one embedding model.

Run on EC2:  uvicorn semcache.api:app --host 0.0.0.0 --port 8000
Open        http://<public-ip>:8000/        (demo page)
            http://<public-ip>:8000/docs    (Swagger)
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .cache import SemanticCache
from .categorizer import CentroidCategorizer
from .cloud import Metrics, s3_download_dir, setup_logging
from .config import load_config, paths
from .llm import make_llm
from .thresholds import ThresholdPolicy, load_policies

log = logging.getLogger("semcache.api")
STATE: dict = {}


def build_state(cfg: dict, embedder=None, llm=None) -> dict:
    p = paths()
    art = p["artifacts"]
    if not (art / "thresholds.json").exists():
        s3_download_dir(cfg, "artifacts", art)
    if (art / "thresholds.json").exists():
        policies = load_policies(art / "thresholds.json")
    else:  # service can still start before the offline experiment has run
        log.warning("no tuned artifacts found; serving the fixed baseline only")
        policies = {"baseline_fixed": ThresholdPolicy("baseline_fixed", cfg["thresholds"]["fixed_baseline"])}

    # one embedding model + categoriser per model tag (base / finetuned)
    embedders, categorizers = {}, {}
    for tag in sorted({p.model for p in policies.values()}):
        model_path = cfg["embedding_model"] if tag == "base" else str(art / f"model_{tag}")
        if embedder is not None:
            embedders[tag] = embedder
        elif tag == "base" or (art / f"model_{tag}").exists():
            from .embedder import Embedder

            embedders[tag] = Embedder(model_path)
        else:
            log.warning("model %s missing; dropping its policies", tag)
            continue
        for f in (art / f"categorizer_{tag}.json", art / "categorizer.json"):
            if f.exists():
                categorizers[tag] = CentroidCategorizer.load(f)
                break
    policies = {n: p for n, p in policies.items() if p.model in embedders}

    llm = llm or make_llm(cfg)
    metrics = Metrics(cfg)
    caches = {name: SemanticCache(embedders[pol.model], categorizers.get(pol.model), pol, llm, metrics)
              for name, pol in policies.items()}
    default = next((n for n in ("proposed_finetuned", "category_aware", "baseline_tuned") if n in caches), next(iter(caches)))
    return {"cfg": cfg, "caches": caches, "metrics": metrics, "llm": llm.name, "default": default}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = load_config()
    setup_logging(cfg, f"api-{os.environ.get('INSTANCE_ID', 'local')}")
    if not STATE:
        STATE.update(build_state(cfg))
    log.info("API ready: policies=%s llm=%s", list(STATE["caches"]), STATE["llm"])
    yield
    STATE["metrics"].flush()


app = FastAPI(title="Category-Aware Semantic Cache", lifespan=lifespan)


class AskRequest(BaseModel):
    query: str
    policy: str | None = None      # default: the proposed policy


@app.get("/health")
def health():
    return {"status": "ok", "llm": STATE.get("llm"), "policies": list(STATE.get("caches", {})),
            "default_policy": STATE.get("default"), "instance": os.environ.get("INSTANCE_ID", "local")}


@app.post("/ask")
def ask(req: AskRequest):
    req.policy = req.policy or STATE["default"]
    cache = STATE["caches"].get(req.policy)
    if cache is None:
        raise HTTPException(404, f"unknown policy; choose one of {list(STATE['caches'])}")
    if not req.query.strip():
        raise HTTPException(400, "empty query")
    result = cache.ask(req.query.strip())
    log.info("ask policy=%s hit=%s sim=%.3f cat=%s latency_ms=%.1f", req.policy, result["hit"],
             result["similarity"], result["category"], result["latency_ms"])
    return result


@app.post("/lookup")
def lookup(req: AskRequest):
    """Cache lookup without the LLM (used by the load test that drives Auto Scaling)."""
    req.policy = req.policy or STATE["default"]
    cache = STATE["caches"].get(req.policy)
    if cache is None:
        raise HTTPException(404, f"unknown policy; choose one of {list(STATE['caches'])}")
    if not req.query.strip():
        raise HTTPException(400, "empty query")
    return cache.lookup(req.query.strip())


@app.get("/stats")
def stats():
    STATE["metrics"].flush()
    return {name: c.summary() for name, c in STATE["caches"].items()}


@app.post("/reset")
def reset(policy: str | None = None):
    for name, c in STATE["caches"].items():
        if policy in (None, name):
            c.reset()
    return {"reset": policy or "all"}


@app.get("/", response_class=HTMLResponse)
def demo_page():
    return DEMO_HTML


DEMO_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Semantic Cache Demo</title>
<style>body{font:16px system-ui;max-width:860px;margin:32px auto;padding:0 16px;color:#13202f}
h1{font-size:26px}textarea{width:100%;font:16px system-ui;padding:10px}select,button{font:16px system-ui;padding:8px 14px}
.card{border:1px solid #d5dbe4;border-radius:8px;padding:14px;margin:12px 0}.hit{border-left:6px solid #1f9d55}.miss{border-left:6px solid #d97706}
.k{color:#5a6678;font-size:14px}pre{white-space:pre-wrap}</style></head><body>
<h1>Category-aware semantic cache on AWS EC2</h1>
<p class="k">Ask a question. A paraphrase of an earlier question should come back from the cache (HIT) without calling the LLM.</p>
<textarea id="q" rows="3">How do I reverse a list in Python?</textarea>
<p><select id="p"></select> <button onclick="ask()">Ask</button> <button onclick="stats()">Stats</button></p>
<div id="out"></div>
<script>
fetch('/health').then(r=>r.json()).then(h=>{const s=document.getElementById('p');
h.policies.forEach(x=>{const o=document.createElement('option');o.value=x;o.textContent=x;s.appendChild(o)});
s.value=h.default_policy||h.policies[0]});
function esc(t){return String(t).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function ask(){const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({query:document.getElementById('q').value,policy:document.getElementById('p').value})});
const d=await r.json();const el=document.createElement('div');el.className='card '+(d.hit?'hit':'miss');
el.innerHTML='<b>'+(d.hit?'CACHE HIT':'MISS → LLM called')+'</b> · '+esc(d.policy)+'<div class="k">category: '+esc(d.category)+
' · similarity: '+d.similarity+' · threshold: '+d.threshold+' · latency: '+d.latency_ms+' ms</div>'+
(d.matched_question?'<div class="k">matched: '+esc(d.matched_question)+'</div>':'')+'<pre>'+esc(d.answer)+'</pre>';
document.getElementById('out').prepend(el)}
async function stats(){const d=await (await fetch('/stats')).json();const el=document.createElement('div');el.className='card';
el.innerHTML='<pre>'+esc(JSON.stringify(d,null,2))+'</pre>';document.getElementById('out').prepend(el)}
</script></body></html>"""
