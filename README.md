# ML UI Test Coverage Analyzer

Turns manual test cases into real browser runs and tells you what your tests actually cover.

## What it tells you

| Question | Where |
|---|---|
| Which requirements have no tests at all? | Coverage page, gaps |
| How is coverage spread across priority and severity? | Coverage page, charts |
| Do the manual cases pass in the real app today? | Runs page |
| Which step failed, and what did the page show instead? | Run details, per-step screenshots |
| Which steps still need a human to look at them? | Run details, needs review / manual check |

## Quick start

```bash
docker compose up -d --build
```

| | |
|---|---|
| Dashboard | <http://localhost:8700> |
| API docs | <http://localhost:8710/docs> |
| Demo Shop (app under test) | <http://localhost:8711>, login `standard_user` / `demo_pass123` |

The demo project is loaded on start. Open **Runs → Run all test cases** to execute its 31 manual
cases. The first run downloads a small embedding model (~70 MB).

Bring your own cases with a TestRail CSV export (Test Case (Steps) template), a requirements
CSV (`Key, Title, Description, Priority, Component`) and a `project.yaml` like
[the demo one](demo-app/testcases/project.yaml):

```bash
cd backend
uv run tca import --project my-app --testcases export.csv --requirements reqs.csv --config project.yaml
```

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img alt="Inputs flow into import and coverage metrics, then a Playwright run (step parser, element grounder, act and check), then results and the dashboard. The step parser and element grounder use ML; trace linker, risk model and failure clusters are planned models." src="assets/architecture-light.svg" width="720">
</picture>

Each manual step is read by a fine-tuned ELECTRA-small tagger (14 MB int8 ONNX, CPU) that
marks the verb, target, value and expected text, so "Fill in valid name, city and ZIP 12345"
becomes three fills using the project's test data. The element grounder then finds the right
element on the live page with sentence embeddings (bge-small), and Playwright performs the
action and checks the expected result. When the match is weak or two elements are nearly
tied, the step goes to review instead of guessing.

On the demo set it catches all 5 planted bugs with no false failures, gets 94% of verdicts
right without a human, and runs 96% of steps automatically.

## Development

```bash
cd backend
uv sync && uv run playwright install chromium
uv run tca seed-demo
uv run uvicorn tca.api.main:app --reload --port 8710
uv run pytest            # add -m e2e for real-browser tests
```

```bash
cd web
npm install && npm run dev
```

Without `TCA_REDIS_URL`, runs execute inside the API process, so Redis isn't needed locally.

### Step parser model

The trained parser isn't stored in git. Train it once (about 11 minutes on a CPU); until
then runs use the built-in rule parser.

```bash
cd backend
uv sync --group train
uv run tca train-parser     # writes data/models/step-parser
uv run tca eval-parser      # rules vs model on the labelled sets in eval/
```

**Limitation:** the parser learns from generated examples, so unusual phrasing still slips
through (it gets about 87% of unseen wordings exactly right) and those steps go to review.
