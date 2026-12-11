# ML UI Test Coverage Analyzer — Architecture

Status: v0.3 (2026-12-11). M0 and M1 done; baseline numbers in [BASELINE.md](BASELINE.md).

## 1. What the system does

1. **Imports** manual test cases from a test management system (TestRail CSV export format
   first; TestRail API, Xray, Zephyr later) and requirements (CSV now, Jira later).
2. **ML understands each step**: splits the step text into action + target + value +
   expected result.
3. **ML finds the element** on the live page (grounding) and **Playwright executes** the step.
   When the model is not confident, the step goes to a *review queue* instead of failing.
4. **ML links** tests ↔ requirements, predicts missing severity/priority, clusters failures.
5. **Reports**: coverage statistics by severity / priority / component, a
   **traceability matrix**, a dashboard with charts, HTML/PDF/XLSX export.

**Principle:** this is *not an LLM wrapper*. The core is our own models trained on top of
pre-trained encoders (transfer learning) plus classic ML. No external LLM APIs in the
runtime loop; everything runs locally.

### Constraints

- **English only** — test cases, requirements, code, docs. English encoders are used
  (no multilingual models needed).
- **No real TestRail access.** Data comes from the bundled `demo-app` (a small web shop with
  a requirement set and ~30 manual test cases in TestRail CSV export format), synthetic
  generators and public datasets. The TestRail API connector is built against the public API
  docs and tested with recorded fixtures.
- **CPU-first.** The dev machine has no NVIDIA GPU (AMD Radeon 860M iGPU, 16 cores, 60 GB RAM).
  See §8.1.

## 2. Overview

```mermaid
flowchart LR
  subgraph Sources
    CSV[TestRail CSV export]
    TRAPI[TestRail API - later]
    REQ[Requirements CSV / Jira - later]
  end

  subgraph Ingestion
    CON[Connectors] --> NORM[Normalizer<br/>canonical schema]
  end

  subgraph ML["ML core (own models)"]
    SP[M1 Step Parser<br/>DeBERTa fine-tune + CRF]
    GR[M2 Element Grounder<br/>bi-encoder + LTR ranker]
    TL[M3 Trace Linker<br/>fine-tuned bi-encoder]
    RP[M4 Risk/Priority model<br/>LightGBM]
    FC[M5 Failure Clusterer<br/>CLIP + text emb + HDBSCAN]
  end

  subgraph Exec["Execution"]
    PLAN[Action plan compiler] --> PW[Playwright runner<br/>trace + screenshots]
  end

  subgraph Platform
    API[FastAPI] --- DB[(Postgres)]
    API --- OBJ[(Artifacts: traces,<br/>screenshots)]
    API --- Q[[Redis queue / workers]]
    MLF[(MLflow registry)]
  end

  UI[React UI<br/>dashboard, matrix, review]

  CSV & TRAPI & REQ --> CON
  NORM --> SP --> PLAN
  PW <--> GR
  NORM --> TL
  NORM --> RP
  PW --> FC
  PW --> API
  TL & RP & FC --> API
  API --> UI
  UI -- corrections --> API -- training data --> MLF
```

## 3. Canonical data model

```
Requirement(id, key, title, description, priority, component)
TestCase(id, external_id, title, section, preconditions, priority, severity,
         type, refs[], steps[])
Step(idx, action, expected)
ParsedStep(step_id, action_type, target_text, value, assertion, confidence)   <- M1
Run(id, test_case_id, env, started_at, status)
StepResult(run_id, step_idx, status, element_selector, grounding_conf,
           screenshot_uri, trace_uri, error)                                 <- M2
TraceLink(requirement_id, test_case_id, source[tms|ml], confidence)          <- M3
Prediction(test_case_id, field, value, confidence, model_version)            <- M4
FailureCluster(id, label, run_ids[])                                         <- M5
Label(entity, entity_id, field, value, user, created_at)   <- review queue -> training
```

`action_type` ∈ {navigate, click, fill, select, check, hover, upload, press_key,
wait, assert_visible, assert_text, assert_url, assert_state}.

Priority scale (TestRail default): `Critical`, `High`, `Medium`, `Low`.
Severity (TestRail custom field): `Blocker`, `Critical`, `Major`, `Minor`, `Trivial`.

## 4. ML components (the core of the project)

Same recipe everywhere: **pre-trained encoder (off the shelf) + our own head / model
(trained by us) + human-in-the-loop labels from the UI**.

### M1. Step Parser — step text → structured action

| | |
|---|---|
| Task | Action classification (sequence classification) + entity extraction (token classification: `TARGET`, `VALUE`, `URL`, `EXPECTED`) |
| Pre-trained | `microsoft/deberta-v3-small` (fallback: `all-MiniLM-L6-v2`-sized encoder if CPU training is too slow) |
| Ours | Multi-task head (CLS → action_type, tokens → BIO tags) + CRF layer, fine-tuned on our data |
| Data | (1) synthetic template generator with paraphrasing ("Click on *Login*", "Press the Login button", "Hit *Sign in*"…); (2) demo-app cases labelled in the UI; (3) active learning — least confident steps are labelled first |
| Baseline | Rules/regex + spaCy, so model gains are measurable (macro-F1 for action, entity-F1 for spans) |
| Inference | ONNX export, CPU |

### M2. Element Grounder — "the Login button" → a concrete DOM element

The most interesting and hardest part. Two stages:

1. **Candidate retrieval (off the shelf):** collect interactive elements from the Playwright
   accessibility tree + DOM, serialise each (`role | name | label | placeholder | text |
   aria-* | data-testid`), encode with `BAAI/bge-small-en-v1.5`, take top-K by cosine
   similarity to `target_text`.
2. **Re-ranking (ours):** learning-to-rank model (LightGBM LambdaRank). Features: embedding
   similarity, fuzzy text/label match, role ↔ action_type compatibility (fill → textbox),
   visible/enabled, viewport position, DOM depth, proximity to the previously used element,
   presence of `data-testid`. Later: fine-tuned cross-encoder on our own (step, element) pairs.
3. **Calibration** (isotonic / temperature) → `grounding_conf`. Below threshold τ the step is
   `needs_review`; the UI shows the top-3 candidates on the screenshot, the user clicks the
   right one, and that becomes a new training example.

Bootstrap data: public **Mind2Web** (instruction → element on real websites) to pre-train
the ranker, then demo-app runs and review-queue corrections.
Metrics: top-1 / top-3 accuracy, % of steps executed without a human.

The chosen element becomes a stable selector (preference: `getByTestId` →
`getByRole(name)` → `getByLabel` → CSS) and is cached per (page signature, step), so repeated
runs do not re-run the model. The demo-app deliberately gives `data-testid` to only some
elements so grounding is not trivial.

### M3. Trace Linker — test ↔ requirement (feeds the traceability matrix)

| | |
|---|---|
| Task | For each requirement find the tests that cover it (and vice versa) |
| Pre-trained | sentence-transformer (`bge-small-en-v1.5`) |
| Ours | Fine-tune the bi-encoder with a contrastive loss (MultipleNegativesRanking) using existing `refs` as positives + hard negatives from the same component; on top, a logistic "link / no link" classifier (cosine, keyword overlap, same component/section) |
| Output | Confirmed links (from the TMS) + **suggested** links with confidence; requirements with no tests = coverage gaps |
| Metrics | Recall@5, precision at a chosen threshold; evaluated on held-out existing refs |

### M4. Risk / Priority model

- **Predict missing fields:** severity / priority where empty or suspicious (a case marked
  `Low` that looks like critical checkout cases). LightGBM on: TF-IDF/embedding of the text
  (SVD-compressed), section, step count, action types, requirement component, history.
- **Failure risk:** probability that a test fails on the next run (run history, requirement
  churn, flakiness) → which tests to run first.
- Explainability: SHAP values in the UI ("why the model thinks this is Critical").

### M5. Failure Clusterer (unsupervised)

Failure embedding = error text + stack (text encoder) ⊕ screenshot at failure
(pre-trained `CLIP ViT-B/32`) → UMAP → HDBSCAN. Turns "20 red tests" into "3 real causes"
(e.g. "login form did not load", "API timeout"). The demo-app ships with a few seeded bugs
so there is something to cluster.

### Deliberately out of scope (for now)

- Generating test cases / code from scratch with an LLM.
- Visual verification of expected results from screenshots (v2 candidate: OCR + CLIP
  classifier "expected state reached / not").

## 5. Execution engine

1. **Plan compiler:** ParsedStep[] → action plan (JSON); preconditions can map to reusable
   fixtures (login, test data) defined in the project config.
2. **Runner:** Playwright (Python, async), Chromium by default; per step — grounding → action
   → screenshot; per run — Playwright trace (`trace.zip`).
3. **Assertions:** `assert_*` steps → Playwright `expect` (visible/text/url); if the expected
   result could not be parsed the step becomes `manual_check`.
4. **Step statuses:** `passed | failed | needs_review | manual_check | skipped`.
5. **Codegen:** after a successful run, export a stable `test_*.py` / `*.spec.ts` so the case
   can move into a regular automated suite.
6. Parallelism via workers (Redis queue); each case uses an isolated browser context.
7. **Ambiguity guard:** an action runs only if grounding confidence ≥ τ *and* the top-1/top-2
   margin ≥ a minimum; otherwise `needs_review`. This prevents silent wrong actions
   (see BASELINE.md).
8. **Project config** (`project.yaml`): base URL, known page routes, and precondition
   fixtures that map text such as "User is logged in as X" to reusable plain-English steps,
   which are parsed and grounded like any other step.

Implemented in M1: `executor/parsing.py` (rule baseline), `executor/dom.py` (candidate
extraction), `executor/grounding.py` (bge-small via fastembed/ONNX + cosine),
`executor/runner.py`, `execution.py` (run orchestration), `worker.py` (arq). Step results
are stored as a JSON document per case run (`case_runs.steps`), including the top-5
grounding candidates; they move to per-step rows when the M3 review queue needs them.
Codegen (point 5) is deferred to M3, once the selectors are reviewed. Known gap: a selector
for repeated elements ("Add to cart" per product) still needs the context filter added.

## 6. Reports and coverage metrics

| Metric | Definition |
|---|---|
| Requirement coverage | requirements with ≥1 test / all requirements |
| Execution coverage | executed tests / all tests (per run, per release) |
| Pass rate | passed / executed |
| Automatability | steps executed without a human (conf ≥ τ) / all steps |
| Weighted coverage | coverage weighted by priority (Critical/High count more) |
| Risk gap | high-priority requirements with 0 tests or only failing tests |

Slices: severity, priority, component/section, release, environment.

**Traceability matrix:** rows = requirements, columns = test cases, cell = status of the
latest run (pass/fail/not run) + link source marker (TMS vs ML suggestion with confidence).
Export: interactive in the UI, XLSX, HTML/PDF.

## 7. UI

React + TypeScript + Vite, **Apache ECharts** for charts, TanStack Table for the matrix.

- **Dashboard:** KPI tiles (coverage, pass rate, automatability), severity × priority
  heatmap, run trend, top risky requirements.
- **Traceability matrix:** filters, status colours, confirm/reject an ML link in one click.
- **Run viewer:** steps with screenshots, highlighted grounded element, confidence, link to
  the Playwright trace viewer.
- **Review queue:** `needs_review` steps and doubtful predictions → corrections become
  training data.
- **Failure clusters:** failure groups with example screenshots.
- **Models:** versions, validation metrics, training date, retrain button.

## 8. Stack

| Layer | Choice |
|---|---|
| Language / packaging | Python 3.12, `uv`; frontend — Node 22, npm (built in Docker; Node is not installed on the host) |
| API | FastAPI + Pydantic v2, SQLAlchemy 2 (Alembic from M1 on) |
| DB | Postgres in Docker; SQLite for local dev and tests |
| Queue | Redis + `arq` async workers (added in M1 when runs exist) |
| Artifacts | local filesystem → MinIO/S3-compatible later |
| Execution | Playwright (Python) |
| ML | PyTorch (CPU build), HF Transformers, sentence-transformers, LightGBM, scikit-learn, HDBSCAN/UMAP, SHAP |
| MLOps | MLflow (tracking + registry, added in M2), DVC for datasets, ONNX Runtime for inference |
| Labelling | built-in review queue (no separate Label Studio) |
| Deploy | Docker Compose |

### 8.1 Compute plan (no NVIDIA GPU)

| Workload | Where | Notes |
|---|---|---|
| M1 fine-tune `deberta-v3-small` (~44M params) on ~10–20k short steps | local CPU | a few epochs ≈ tens of minutes on 16 cores; sequences are short (≤64 tokens) |
| M2 LightGBM ranker, M4 LightGBM | local CPU | seconds to minutes |
| M3 bi-encoder fine-tune (`bge-small`, 33M) | local CPU | small pair set, feasible |
| Embedding Mind2Web / CLIP over many screenshots, cross-encoder fine-tune | Google Colab / Kaggle free GPU | optional; export artefacts back into MLflow |
| All inference | local CPU via ONNX Runtime | |

The AMD iGPU (RDNA 3.5) is not officially supported by ROCm, so it is not part of the plan.

## 9. Repository layout

```
ml-ui-test-coverage-analyzer/
├── backend/                 Python package `tca` (uv project)
│   ├── src/tca/
│   │   ├── domain/          canonical Pydantic models + enums
│   │   ├── connectors/      testrail_csv.py, requirements_csv.py (testrail_api.py later)
│   │   ├── core/            coverage metrics, traceability matrix, reports
│   │   ├── db/              SQLAlchemy models, session, repository
│   │   ├── api/             FastAPI app and routers
│   │   ├── db/migrations/   Alembic revisions (applied on startup)
│   │   ├── executor/        parsing, dom candidates, grounding, runner, project config
│   │   ├── ml/              (M2+) step_parser, grounding ranker, trace_linker, risk, failure_cluster
│   │   ├── execution.py     run orchestration; worker.py = arq worker
│   │   ├── evaluation.py    run vs expected outcomes
│   │   └── cli.py           `tca`: init-db, import, seed-demo, run, eval-run
│   └── tests/
├── web/                     React UI (Vite + TS + ECharts)
├── demo-app/                small web shop under test + manual test cases + requirements
│   ├── site/                static HTML/JS app
│   └── testcases/           testrail_export.csv, requirements.csv, project.yaml,
│                            expected_outcomes.csv
├── data/                    (gitignored) raw / processed / labels — DVC-tracked later
├── docker-compose.yml
└── docs/
```

## 10. Roadmap

| Milestone | Outcome |
|---|---|
| **M0 Scaffold** ✅ | Repo skeleton, Docker Compose, canonical schema, CSV import, demo-app with ~30 cases, API + dashboard showing static coverage (requirements ↔ refs, by priority/severity) |
| **M1 Baseline end-to-end** ✅ | Rule-based parser + embedding-only grounding + Playwright runner + run report. Gives baseline metrics the models must beat |
| **M2 Step Parser** | Synthetic generator, DeBERTa fine-tune, eval harness, MLflow, ONNX |
| **M3 Grounder** | LTR ranker (Mind2Web + demo-app), calibration, review queue in the UI |
| **M4 Traceability** | Trace Linker, matrix view, XLSX/HTML export, TestRail API connector (fixture-tested) |
| **M5 Analytics** | Risk/Priority model + SHAP, failure clustering, full dashboard |
| **M6 Learning loop** | Retrain from UI corrections, model registry, version comparison |

## 11. Decisions log

| Date | Decision |
|---|---|
| 2026-12-11 | English only for cases, code and docs → English encoders |
| 2026-12-11 | No real TestRail access → demo-app + TestRail CSV export format as primary input |
| 2026-12-11 | No NVIDIA GPU → CPU-first models, Colab/Kaggle for optional heavy jobs |
| 2026-12-11 | Single Python package `tca` instead of a multi-package workspace (simpler for now) |
| 2026-12-11 | Embeddings via fastembed (ONNX, no PyTorch) for inference; PyTorch arrives with training in M2 |
| 2026-12-11 | Ambiguity margin rule: prefer `needs_review` to acting on a near-tie |
| 2026-12-11 | End-to-end metric = verdicts vs. seeded-bug ground truth (`expected_outcomes.csv`) |
| 2026-12-11 | Host ports 8700 (UI) / 8710 (API) / 8711 (demo): 8000/8080/5432 are taken on the dev machine |

## 12. Open questions

1. Authentication in apps under test (SSO/2FA) — plan: Playwright `storageState`.
2. Whether to publish trained models to Hugging Face Hub with the portfolio.
