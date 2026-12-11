# ML UI Test Coverage Analyzer

Takes manual test scenarios from a test management system (TestRail CSV export first),
understands their steps with its own ML models, runs them with Playwright, and produces
coverage analytics by severity / priority plus a requirements ↔ tests traceability matrix.

Not an LLM wrapper: custom models trained on top of pre-trained encoders
(DeBERTa, sentence-transformers, CLIP) plus classic ML (LightGBM learning-to-rank, HDBSCAN),
running locally on CPU.

Design and roadmap: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <img alt="Architecture: inputs flow into import and coverage metrics, then a Playwright run (step parser, element grounder, act and check), then results and the dashboard. The element grounder is the only ML today; trace linker, risk model and failure clusters are planned own models." src="docs/architecture-light.svg" width="720">
</picture>

Gray boxes are rules and plain code, teal is ML in use now, and dashed purple boxes are
our own trained models planned for M2–M5.

Today the only ML is the element grounder: pre-trained `BAAI/bge-small-en-v1.5`
embeddings (ONNX, CPU) match a step's target text to page elements, with confidence and
ambiguity checks so it never guesses. Every grounding decision is stored with its top
candidates, which is the training data for the M3 ranker.

## Status

- **M0 (scaffold): done.** TestRail CSV and requirements CSV import, coverage metrics, a
  dashboard, and a demo web shop with 31 manual test cases.
- **M1 (baseline end-to-end): done.** A rule-based step parser and embedding-similarity
  element grounding (bge-small, ONNX, CPU) execute the manual cases in Chromium with
  Playwright through a Redis-queued worker. Runs record screenshots, Playwright traces, and
  every grounding decision with its candidates. The UI shows runs, per-step results, and
  last-run status per requirement.
- **Baseline on the demo set:** 5/5 seeded bugs caught, 0 false failures, 77% end-to-end
  accuracy, 87% of steps automated. See [docs/BASELINE.md](docs/BASELINE.md). The ML
  milestones (M2 parser, M3 ranker) are measured against these numbers.

## Quick start (Docker)

```bash
docker compose up -d --build
```

| Service | URL | Notes |
|---|---|---|
| Dashboard | <http://localhost:8700> | no login |
| API | <http://localhost:8710/docs> | OpenAPI UI |
| Demo Shop (app under test) | <http://localhost:8711> | `standard_user` / `demo_pass123` (`locked_user` is refused on purpose) |

The API seeds the `demo-shop` project from `demo-app/testcases/` on every start (idempotent).
Open **Runs → Run all test cases**. The worker executes them against the demo app; the
first run also downloads the embedding model (~70 MB, cached in a volume).
To change host ports, copy `.env.example` to `.env` and edit them.

## Local development

Backend (Python 3.12, [uv](https://docs.astral.sh/uv/)), using SQLite at `data/tca.db`:

```bash
cd backend
uv sync
uv run playwright install chromium   # once
uv run tca seed-demo
uv run uvicorn tca.api.main:app --reload --port 8710
uv run pytest                          # unit + API tests
uv run pytest -m e2e                   # real browser + model against the demo site
uv run ruff check . && uv run ruff format --check .
```

Without `TCA_REDIS_URL`, runs started from the API execute inside the API process, so no
Redis is needed locally.

Run and score the demo cases from the command line (the Demo Shop must be running, e.g.
`docker compose up -d demo-app`):

```bash
uv run tca run --eval ../demo-app/testcases/expected_outcomes.csv
uv run tca run --cases C101 C305 --headed   # watch the browser
```

Import your own files:

```bash
uv run tca import --project my-app --requirements reqs.csv --testcases testrail_export.csv
```

Frontend (Node 22). Vite proxies `/api` to `localhost:8710`:

```bash
cd web
npm install
npm run dev
```

## Input formats

- **TestRail CSV export**, "Test Case (Steps)" template. Two layouts are supported: one row
  per step (`Steps (Step)` / `Steps (Expected Result)`), or numbered text in `Steps` /
  `Expected Result`. Used columns: `ID`, `Title`, `Section`, `Type`, `Priority`, `Severity`,
  `References`, `Preconditions`.
- **Requirements CSV**: `Key`, `Title`, `Description`, `Priority`, `Component`.
- **Project config** (`project.yaml`, see `demo-app/testcases/project.yaml`): base URL, page
  routes, and precondition fixtures written as plain steps. Import it with
  `tca import --project X --config project.yaml`.

## Layout

```
backend/    Python package `tca`: domain, connectors, metrics, db + migrations, executor
            (parser, grounder, Playwright runner), api, arq worker, cli
web/        React + TypeScript + ECharts dashboard
demo-app/   Demo Shop under test, its requirements and manual test cases, seeded bugs
docs/       architecture, decisions, baseline numbers
```
