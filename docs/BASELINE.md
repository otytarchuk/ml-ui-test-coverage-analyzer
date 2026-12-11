# Baselines

Every ML milestone is measured on the same demo set (31 manual test cases, 78 steps,
5 seeded bugs) with `tca run --eval demo-app/testcases/expected_outcomes.csv`, or
`tca eval-run <run_id>` for a run started from the UI.

## Metrics

| Metric | Meaning |
|---|---|
| Bugs caught / missed | Cases expected to fail that failed / passed |
| False failures | Cases expected to pass that failed: the tool blamed the app for its own mistake |
| Decided accuracy | Correct verdicts / cases decided automatically (passed or failed) |
| End-to-end accuracy | Correct verdicts / all cases (needs-review and manual-check count as not done) |
| Automated steps | Test steps executed and checked without a human / all test steps |

False failures and silent wrong actions are the most expensive errors, because a QA engineer
stops trusting the tool. The pipeline therefore prefers `needs_review` over guessing.

## M1 — rules + embedding similarity (2026-12-11)

`rules-v1` parser, `embedding-cosine:BAAI/bge-small-en-v1.5` grounder, τ = 0.6, margin = 0.02.
CPU only, about 50–75 s for the whole set.

| Metric | Value |
|---|---|
| Passed / failed / needs review / manual check | 19 / 5 / 5 / 2 |
| Bugs caught | **5 / 5** |
| Bugs missed | 0 |
| False failures | **0** |
| Decided accuracy | 100% |
| End-to-end accuracy | **77.4%** |
| Automated steps | **87%** of 78 |

Where the baseline needs a human, and what each case is a target for:

| Case | Status | Cause | Target |
|---|---|---|---|
| C303 | needs review | "Click the cart icon": four identical "Add to cart" buttons tie on similarity (margin 0) | M3 ranker (role/position features, not text only) |
| C503 | needs review | "Save the profile": "My account" link 0.726 vs "Save changes" button 0.716 | M3 ranker |
| C403 | needs review | "Complete the address fields with valid data": vague multi-field step | M2 parser + test-data fixtures |
| C405 | needs review | "Fill all address fields, using 12AB as ZIP code": multi-field step | M2 parser |
| C406 | needs review | "Fill in valid name, address, city and ZIP 12345": list of fields | M2 parser |
| C205 / C206 | manual check | Expected result is about order ("appears first"), which has no assertion type yet | assertion types (M2) |

### The ambiguity margin

Without the margin rule the same baseline **acted on the wrong element in 2 cases** (C303
clicked an "Add to cart" button for "the cart icon"; C503 clicked "My account" for "Save the
profile"). C303 then stalled, and C503 became a **false failure**. Refusing to act when top-1 and
top-2 are within 0.02 turned both silent mistakes into review items, without losing any
correct case. Every grounding decision stores its top-5 candidates and scores, which is the
training data for the M3 ranker.
