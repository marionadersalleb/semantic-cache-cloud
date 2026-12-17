# Category-Aware Semantic Caching for Cloud-Hosted LLM Applications

CS489 Cloud Computing — Phase 2 prototype · MSA University · Supervised by Dr. Rabab Nabawy
Team: Mario Nader Salleb Hana (248655) · Abanoub Elwy Wadeaa Botros (243505)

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

## Architecture (AWS, one region: eu-north-1 for our account, two Availability Zones)

![architecture](docs/architecture.png)  (editable source: `docs/architecture.drawio`)

```
CloudFormation stack "semcache"  (infra/stack.yaml, one command to build, one to delete)
 VPC 10.20.0.0/16
  ├─ public subnets  10.20.1.0/24 (AZ a) · 10.20.2.0/24 (AZ b)  → Internet Gateway
  │     ├─ Application Load Balancer :80  (SG: 80 from the internet; health check /health; sticky sessions)
  │     └─ NAT gateway (AZ a)             outbound only, for the private instances
  └─ private subnets 10.20.11.0/24 (AZ a) · 10.20.12.0/24 (AZ b)  → NAT gateway, no public IPs
        ├─ Auto Scaling group semcache-web-asg  (launch template, c7i-flex.large, min 1 / desired 2 / max 4,
        │     target tracking on average CPU 50 %, ELB health checks)  → FastAPI :8000, SG: 8000 from the ALB only
        └─ experiment instance (optional, m7i-flex.large): runs run_offline.py, writes S3, then stops itself
 S3 semcache-<account>-<region>  versioned · encrypted · public access blocked
     data/raw, data/processed · artifacts/ (tuned thresholds, fine-tuned model) · results/ · logs/
     └─ new results/offline_*/results.json → Lambda semcache-summary → summary.md + experiment metrics
 IAM  instance role (own bucket, PutMetricData in SemanticCache, /semcache logs, SSM Session Manager),
      Lambda role (read results, write summary.md), one IAM user per member (infra/team.yaml); no access keys
 CloudWatch  logs /semcache (one stream per instance) · metrics SemanticCache · dashboard "semcache"
             · alarms semcache-unhealthy-targets and semcache-slow-answers
 Gemini API (gemini-3.1-flash-lite) called through the NAT gateway on a cache miss; key in a private SSE-S3 object
```

No SSH port is open anywhere: shell access, when needed, is **EC2 → Connect → Session Manager** (IAM-controlled, logged).

## Running it (personal AWS account, Free plan)

Everything is built from code and removed by one script, so the account only spends credits while it runs.

1. Open the AWS console in the region your account allows (ours: **eu-north-1**, Stockholm) and open **CloudShell** there.
2. Upload `semantic-cache-cloud.zip` (CloudShell: **Actions → Upload file**), then:
   ```bash
   rm -rf semantic-cache-cloud && unzip -q semantic-cache-cloud.zip && cd semantic-cache-cloud
   bash infra/deploy.sh                     # web tier only (reuses the tuned models already in S3)
   RUN_WORKER=true bash infra/deploy.sh     # also reruns the whole offline experiment (~25 min, stops itself)
   ```
   `deploy.sh` stores the Gemini key as a private, encrypted S3 object (hidden input; Enter = mock LLM), uploads the code,
   picks instance types offered in the region, finds the latest Amazon Linux 2023 AMI and creates/updates the stack.
3. `bash infra/status.sh` until both targets are **healthy** (~10–12 min after launch), then open the printed demo URL.
4. End-to-end experiment (from CloudShell, through the load balancer):
   ```bash
   pip install -q requests pandas pyyaml && PYTHONPATH=src python experiments/run_e2e.py --url http://<alb-dns>
   ```
5. Scaling test: `python experiments/load_test.py --url http://<alb-dns> --minutes 12 --threads 48`
   and watch the **semcache** dashboard: CPU rises above 50 %, the group launches extra instances (up to 4),
   then scales back in after the test.
6. Team users (once): `bash infra/team.sh` creates `mario.nader` and `abanoub.elwy` (password reset at first sign-in).
7. `bash infra/collect_results.sh`, then **Actions → Download file** → `semantic-cache-cloud/evidence_<time>.zip`.
8. **When finished:** `bash infra/teardown.sh` deletes the stacks and both buckets (every object version, and the stored key).
   To pause instead: set the Auto Scaling group's desired/min to 0 (the NAT gateway and ALB still cost a little per hour).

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
experiments/           run_offline.py, run_e2e.py, load_test.py, plots.py
infra/                 stack.yaml + team.yaml (CloudFormation), bootstrap.sh, deploy.sh, status.sh, team.sh, collect_results.sh, teardown.sh
docs/                  architecture.drawio / architecture.png
tests/                 unit tests (no downloads):  python -m pytest -q
```

Local smoke test without AWS or model downloads: `python experiments/run_offline.py --test`.
