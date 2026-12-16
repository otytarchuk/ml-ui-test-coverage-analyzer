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
| Which element did an unclear step mean? | Review page: point at it once, later runs reuse it |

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
element on the live page: a LightGBM ranker combines sentence-embedding similarity
(bge-small) with cues the embeddings miss, such as shared words, icon-only links, the same
button repeated on every card, and where the element sits. It reports a calibrated
probability that its pick is right, and Playwright performs the action and checks the
expected result. When that probability is low or two elements are nearly tied, the step
goes to the review queue instead of guessing. The element you pick there is remembered for
that step and page, and becomes training data for the ranker.

On the demo set it catches all 5 planted bugs with no false failures and gets all 31
verdicts right without a human. On held-out generated pages the ranker picks the right
element 98.7% of the time, against 91.4% for embeddings alone.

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

### Models

Neither trained model is stored in git. Until you train them, runs use the built-in rule
parser and plain embedding similarity.

```bash
cd backend
uv sync --group train
uv run tca train-parser     # step parser, about 11 minutes on a CPU -> data/models/step-parser
uv run tca train-ranker     # element ranker, about 2 minutes -> data/models/grounding-ranker
uv run tca eval-parser      # rules vs model on the labelled step sets in eval/
uv run tca eval-grounder    # embeddings vs ranker on synthetic pages and the demo gold set
```

The ranker trains on 3,000 generated web pages rendered in Chromium (product grids, tables,
forms, icon-only nav links), none of which use the demo shop's labels. Add
`--include-labels demo-shop` to also learn from your review answers.

**Limitations:** both models learn from generated examples. Unusual phrasing still slips
through the parser (it gets about 87% of unseen wordings exactly right), and page layouts
unlike the generated ones can confuse the ranker; both cases go to review rather than being
guessed.
