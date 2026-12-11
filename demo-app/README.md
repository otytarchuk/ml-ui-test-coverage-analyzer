# Demo Shop (app under test)

A small hash-routed web shop used as a reproducible target for executing manual test cases,
training/evaluating element grounding, and portfolio demos. No real TestRail is needed.

Run it with `docker compose up demo-app` → <http://localhost:8711>.

Test users (demo values, not real credentials):

| Username | Password | Notes |
|---|---|---|
| `standard_user` | `demo_pass123` | normal account |
| `locked_user` | `demo_pass123` | locked; sign-in is refused |

## Data

| File | Content |
|---|---|
| `testcases/requirements.csv` | 15 requirements across Auth, Catalog, Cart, Checkout, Account |
| `testcases/testrail_export.csv` | 31 manual test cases / 78 steps in TestRail "Export to CSV" layout (row per step) |

Step wording deliberately varies ("Click the Log in button", "Press Log in", "Hit the Log in
button", "Submit the login form") so the step parser and grounder have real work to do.
Only some elements carry `data-testid`.

Built-in coverage gaps for the reports:

- `REQ-14` (change password) and `REQ-15` (order history) have no test cases.
- `C307` has no requirement reference.
- `C504` references `REQ-99`, which does not exist (orphan ref), and tests a feature that is
  not implemented.
- `C105` has no priority; `C206` has neither priority nor severity.

## Seeded bugs (ground truth for evaluation)

Expected failures when the cases are executed — used later to evaluate failure clustering.
Do not "fix" them.

| Bug | Behaviour | Failing case |
|---|---|---|
| BUG-1 | Product search is case-sensitive | C202 |
| BUG-2 | Coupon `SAVE10` gives 1% instead of 10% | C305 |
| BUG-3 | Phone number is not saved on the profile | C502 |
| BUG-4 | Cart badge is not reset to 0 when the cart becomes empty | C304 |
| — | Wishlist feature does not exist | C504 |
