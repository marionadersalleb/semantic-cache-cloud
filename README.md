# Category-Aware Semantic Caching for Cloud-Hosted LLM Applications

CS489 Cloud Computing — Phase 2 prototype · MSA University · Supervised by Dr. Rabab Nabawy
Team: Mario Nader Salleb Hana (248655) · Abanob Elwy Wadeaa Botros (243505)

A semantic cache sits in front of an LLM. When a new question means the same as one already answered,
the stored answer is returned and the LLM call (cost + latency) is skipped. The cache decides "same meaning"
by comparing embedding similarity with a **threshold**.

* **Baseline (fixed)** – one global threshold of 0.80 for every question (GPTCache style).
* **Baseline (tuned)** – one global threshold chosen on the validation set.
* **Proposed (category-aware)** – the query's category (general / medical / programming) is predicted from its
  embedding and each category gets its own threshold, chosen on the validation set. Category-aware thresholds were
  proposed by Wang et al. (arXiv:2510.26835) with modelled results only; this project measures them empirically on AWS.

## Architecture (AWS, us-east-1)

```
GitHub repo ──► CloudFormation stack "semcache"
                 ├─ VPC 10.20.0.0/16 · public subnet · Internet Gateway · security group (22, 8000)
                 ├─ S3 bucket  semcache-<account>-us-east-1   data/ raw+processed · artifacts/ · results/ · logs/
                 ├─ CloudWatch Logs /semcache  +  custom metrics namespace SemanticCache
                 └─ EC2 t3.medium (Amazon Linux 2023, LabInstanceProfile)
                      ├─ bootstrap: Python 3.11, CPU PyTorch, project install
                      ├─ run_offline.py : datasets → S3, embeddings, thresholds, evaluation → S3
                      └─ FastAPI service :8000  (embed → categorise → FAISS search → hit | Gemini API on miss)
SSM Parameter Store /semcache/gemini_api_key  (the key never enters the repository)
```

## Running it (every sandbox session)

The AWS Academy sandbox deletes everything when the session ends, so the whole system is rebuilt from code.

1. Start the lab, open **LabIDEURL**, open a terminal (Ctrl+`).
2. Get the code and deploy:
   ```bash
   git clone https://github.com/<user>/semantic-cache-cloud.git && cd semantic-cache-cloud
   bash infra/deploy.sh https://github.com/<user>/semantic-cache-cloud.git
   ```
   You are asked once for the Gemini API key (hidden input). Press Enter to skip and use the mock LLM.
3. Wait ~20–30 min for the instance to install and run the offline experiment. Check with `bash infra/status.sh`.
4. Open the demo page printed by `status.sh` (`http://<ip>:8000/`) or the Swagger UI (`/docs`).
5. End-to-end experiment (on the instance: EC2 console → instance → **Connect** → EC2 Instance Connect):
   ```bash
   python experiments/run_e2e.py --url http://localhost:8000
   ```
6. **Before the session ends**: `bash infra/collect_results.sh` in the IDE, then download the zip
   (right-click → Download). Take console screenshots (CloudFormation, EC2, S3, CloudWatch, Billing).

## Experiments

| Script | What it does | Output |
|---|---|---|
| `experiments/run_offline.py` | Builds the balanced dataset (3 × 3,000 pairs), embeds 18,000 questions with all-MiniLM-L6-v2, fits the categoriser, tunes thresholds on validation (F0.5, grid 0.50–0.99), evaluates on test, simulates a warm cache with FAISS, measures lookup latency vs cache size | `results/offline_<run>/results.json`, `table_iii.csv`, 4 figures |
| `experiments/run_e2e.py` | Sends originals, paraphrases and unrelated questions to the live API for each policy; real Gemini calls on misses | `results/e2e_<run>/e2e_summary.json`, `e2e_requests.csv`, latency figure |

Metrics: precision, recall, F1, F0.5 (precision-weighted: a wrong cached answer is worse than a miss), hit rate,
false-hit rate, LLM calls saved, estimated cost per 1,000 queries, latency (hit vs miss, p95).

Reproducibility: seed 42 everywhere, pinned library versions (`requirements.txt`), stratified 70/15/15 split,
thresholds chosen on validation only, every run records Python/library versions and the EC2 instance type.

## Datasets

| Category | Source | Pairs used |
|---|---|---|
| general | Quora Question Pairs — GLUE QQP (`nyu-mll/glue`, config `qqp`) | 3,000 |
| medical | Medical Question Pairs (`curaihealth/medical_questions_pairs`) | up to 3,000 |
| programming | StackOverflow duplicate questions (`mteb/StackOverflowDupQuestions`) | up to 3,000 |

Each category is balanced 50/50 duplicate/non-duplicate; identical strings and duplicate pairs are removed.

## Repository layout

```
config.yaml            all settings (seed, thresholds, model, prices)
src/semcache/          data, embedder, categorizer, thresholds, metrics, cache, llm, cloud, api
experiments/           run_offline.py, run_e2e.py, plots.py
infra/                 stack.yaml (CloudFormation), bootstrap.sh, deploy.sh, status.sh, collect_results.sh
tests/                 unit tests (no downloads):  python -m pytest -q
```

Local smoke test without AWS or model downloads: `python experiments/run_offline.py --test`.
