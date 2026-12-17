# Category-Aware Semantic Caching for Cloud-Hosted LLM Applications

CS489 Cloud Computing — Phase 2 prototype · MSA University · Supervised by Dr. Rabab Nabawy
Team: Mario Nader Salleb Hana (248655) · Abanob Elwy Wadeaa Botros (243505)

A semantic cache sits in front of an LLM. When a new question means the same as one already answered,
the stored answer is returned and the LLM call (cost + latency) is skipped. The cache decides "same meaning"
by comparing embedding similarity with a **threshold**.

| Policy | Embedding model | Threshold |
|---|---|---|
| `baseline_fixed` | pre-trained all-MiniLM-L6-v2 | fixed 0.80 (GPTCache style) |
| `baseline_tuned` | pre-trained | one global threshold tuned on validation |
| `category_aware` (ablation) | pre-trained | one threshold per predicted category (Wang et al., arXiv:2510.26835) |
| **`proposed_finetuned`** | **fine-tuned on the training pairs** (Online Contrastive Loss, cf. LangCache arXiv:2504.02268) | global threshold tuned on validation |
| `proposed_finetuned_category_aware` | fine-tuned | per-category thresholds |

Fine-tuning runs on the EC2 instance for 3 training seeds; results are reported with 95 % bootstrap confidence
intervals and mean ± std over seeds. Training pairs that share a question with validation/test are removed.

## Architecture (AWS, single region — eu-north-1 for our account)

```
GitHub repo ──► CloudFormation stack "semcache"
                 ├─ IAM role + instance profile (least privilege: own S3 bucket, /semcache/* SSM, CloudWatch)
                 ├─ VPC 10.20.0.0/16 · public subnet · Internet Gateway · security group (22, 8000)
                 ├─ S3 bucket  semcache-<account>-<region>   data/ raw+processed · artifacts/ · results/ · logs/
                 ├─ CloudWatch Logs /semcache  +  custom metrics namespace SemanticCache
                 └─ EC2 m7i-flex.large (2 vCPU, 8 GB · Amazon Linux 2023)
                      ├─ bootstrap: Python 3.11, CPU PyTorch, project install
                      ├─ run_offline.py : datasets → S3, embeddings, thresholds, evaluation → S3
                      └─ FastAPI service :8000  (embed → categorise → FAISS search → hit | Gemini API on miss)
Gemini key: private SSE-S3 object s3://semcache-code-<account>-<region>/secrets/  (never in the repository)
```

## Running it (personal AWS account, Free plan)

Everything is built from code by one CloudFormation stack and removed by one script, so the account only
spends credits while the experiment runs (m7i-flex.large is Free-plan eligible; a full run costs a few dollars of credits).

1. Open the AWS console in the region your account allows (ours: **eu-north-1**, Stockholm) and open **CloudShell** there. All scripts use the CloudShell region.
2. Upload `semantic-cache-cloud.zip` (CloudShell: **Actions → Upload file**), then:
   ```bash
   unzip -q semantic-cache-cloud.zip && cd semantic-cache-cloud
   bash infra/deploy.sh
   ```
   `deploy.sh` stores the Gemini key as a private, encrypted S3 object (hidden input; Enter = mock LLM), uploads the code to
   `s3://semcache-code-<account>-<region>/` and creates the stack. To deploy from GitHub instead:
   `bash infra/deploy.sh https://github.com/<user>/semantic-cache-cloud.git`.
3. Wait ~30–40 min (install, then the offline experiment with 3 fine-tuning seeds). Check with `bash infra/status.sh`.
4. Open the demo page printed by `status.sh` (`http://<ip>:8000/`) or the Swagger UI (`/docs`).
5. End-to-end experiment (EC2 console → instance → **Connect** → EC2 Instance Connect or Session Manager):
   ```bash
   python experiments/run_e2e.py --url http://localhost:8000
   ```
   Check the Gemini key and model first: `python -m semcache.llm`.
6. `bash infra/collect_results.sh`, then **Actions → Download file** → `semantic-cache-cloud/evidence_<time>.zip`.
   Take console screenshots (CloudFormation, EC2, S3, CloudWatch, Billing).
7. **When finished:** `bash infra/teardown.sh` deletes the stack and both buckets (including the stored key).

## Experiments

| Script | What it does | Output |
|---|---|---|
| `experiments/run_offline.py` | Builds the balanced dataset (3 × 3,000 pairs), embeds 18,000 questions, fits the categoriser, tunes thresholds on validation (F0.5, grid 0.50–0.99), fine-tunes the embedding model (3 seeds), evaluates all 5 policies on test with bootstrap CIs and ROC-AUC, simulates a warm cache with FAISS, measures lookup latency vs cache size | `results/offline_<run>/results.json`, `table_iii.csv`, `table_seeds.csv`, 6 figures |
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
infra/                 stack.yaml (CloudFormation), bootstrap.sh, deploy.sh, status.sh, collect_results.sh, teardown.sh
tests/                 unit tests (no downloads):  python -m pytest -q
```

Local smoke test without AWS or model downloads: `python experiments/run_offline.py --test`.
