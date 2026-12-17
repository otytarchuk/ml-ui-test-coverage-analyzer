# ML UI Test Coverage Analyzer

Turns manual test cases into real browser runs and tells you what your tests actually cover.

## What it tells you

| Question | Where |
|---|---|
| Which requirements have no tests at all? | Coverage page, gaps |
| Which tests probably cover a requirement nobody linked? | Traceability page: accept or reject each suggestion |
| Which requirement links in the TMS look wrong? | Traceability page, doubtful links |
| Can I hand the matrix to someone? | Traceability page: Excel or HTML export |
| How is coverage spread across priority and severity? | Coverage page, charts |
| Do the manual cases pass in the real app today? | Runs page |
| Which step failed, and what did the page show instead? | Run details, per-step screenshots |
| Which steps still need a human to look at them? | Run details, needs review / manual check |
| Which element did an unclear step mean? | Review page: point at it once, later runs reuse it |
| Which test cases have a missing or doubtful priority? | Analytics page: accept or keep each suggestion, with the reasons |
| Are these 20 red tests 20 problems or 3? | Analytics page, failure groups per run |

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

Or read the cases straight from TestRail (Import panel in the dashboard, or the command
below). The API key is used for that one request and isn't stored.

```bash
TCA_TESTRAIL_API_KEY=... uv run tca import-testrail --project my-app \
  --url https://example.testrail.io --user you@example.com --project-id 3 --suite-id 11
```

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img alt="Inputs flow into import and coverage metrics, then a Playwright run (step parser, element grounder, act and check), then results and the dashboard. The step parser, element grounder, trace linker, risk model and failure clusterer use ML." src="assets/architecture-light.svg" width="720">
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

The trace linker reads every requirement against every test case and suggests the links
the TMS is missing. It is a small logistic model over sentence-embedding and keyword
similarity, the section name, and how clearly one requirement beats the others for that
case. A case usually tests one requirement, so a second link needs much stronger evidence.
Accepted suggestions count towards coverage right away, and a TMS link the model finds
very unlikely is flagged for a second look.

The risk model suggests a priority and severity for every test case and flags the ones that
are empty or look wrong, such as a Low case that reads like the main flow of a Critical
requirement. It is LightGBM over the case's wording (bge-small, compressed), its steps,
the priority of its requirement and what the team gave the neighbouring cases; the case's
own value is never an input. Each suggestion shows why: LightGBM's own SHAP contributions,
added up into a few readable reasons.

Failure groups sort the failing cases of a run by cause. A small logistic model says how
likely two failures share a cause (error text and step similarity, same element, same
error template, same case in an earlier run), and hierarchical clustering groups them. Each
group says whether the same cause already failed in one of the five previous runs.

On the demo set it catches all 5 planted bugs with no false failures and gets all 31
verdicts right without a human. On held-out generated pages the ranker picks the right
element 98.7% of the time, against 91.4% for embeddings alone. On test suites from app
domains it never trained on, the trace linker finds links with 88% F1 against 80% for
embeddings alone; on the demo's 30 real TMS links both reach 86%, and the right
requirement is in the linker's top three for every case. On unseen domains the risk model
gets 59% of priorities exactly right (50% for "copy the requirement's priority") and finds
wrong priorities with 69% precision against 24%. On the demo's 29 rated cases it is no better
than that heuristic (52% vs 55% exact, 86% vs 83% within one level). Failure groups match the
true causes with 97.7% B-cubed F1 on generated runs, a small step up from grouping by error
signature (96.1%).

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

No trained model is stored in git. Until you train them, the app uses the built-in rule
parser, plain embedding similarity, a requirement/section heuristic for priorities and
error signatures for failure groups.

```bash
cd backend
uv sync --group train
uv run tca train-parser     # step parser, about 11 minutes on a CPU -> data/models/step-parser
uv run tca train-ranker     # element ranker, about 2 minutes -> data/models/grounding-ranker
uv run tca eval-parser      # rules vs model on the labelled step sets in eval/
uv run tca eval-grounder    # embeddings vs ranker on synthetic pages and the demo gold set
uv run tca train-linker     # trace linker, about 1 minute -> data/models/trace-linker
uv run tca eval-linker      # embeddings vs linker on unseen domains and the demo's TMS links
uv run tca train-risk       # priority / severity model, under a minute -> data/models/risk
uv run tca eval-risk        # heuristic vs model on unseen domains and the demo's priorities
uv run tca train-clusterer  # failure clusterer, under a minute -> data/models/failure-clusterer
uv run tca eval-clusterer   # error signature vs embeddings vs clusterer, incl. eval/failures_demo.jsonl
```

The ranker trains on 3,000 generated web pages rendered in Chromium (product grids, tables,
forms, icon-only nav links), none of which use the demo shop's labels. Add
`--include-labels demo-shop` to also learn from your review answers. The trace linker
trains on 240 generated test suites from eight app domains (banking, travel, HR and so
on, none of them a shop), each with missing requirements, untested ones, messy section
names, cases that cover two requirements and smoke tests that cover none. The risk model
and the failure clusterer train on the same domains: priorities follow a hand-rated
importance per requirement with a real team's noise (empty values, a few wrong ones), and
failing runs carry planted causes such as broken sign-in, a component that is down, a wrong
total or a renamed button.

**Limitations:** both models learn from generated examples. Unusual phrasing still slips
through the parser (it gets about 87% of unseen wordings exactly right), and page layouts
unlike the generated ones can confuse the ranker; both cases go to review rather than being
guessed. The trace linker often suggests a closely related second requirement (removing an
item from the cart also touches "add to cart"), so its suggestions are meant to be
reviewed, not accepted blindly. Priority is partly a team's judgement: the risk model leans on
the requirement's priority and tends to rate negative cases a level higher than the demo's
authors did. The demo runs have only one failure per planted bug, so the failure groups are
mostly checked on generated runs.
