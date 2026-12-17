"""Generated failing runs with known causes, for training and scoring the clusterer.

Cases come from the trace linker's generated projects (8 non-shop domains). Each failure
set is one to three runs of one project with a few planted causes, written the way the
runner reports them:

* sign-in broken: every case with a sign-in precondition fails at that step;
* component down: cases of one component hit an error page; some fail an assertion, some
  can't find the element they wanted next (same cause, two symptoms);
* wrong value in one widget: element-text checks on the same target fail with different
  numbers;
* renamed or removed button: steps that click it go to review (low confidence);
* ambiguous element: steps go to review with a near-tie margin;
* infrastructure: browser / network errors anywhere;
* one-off bugs: a single case fails its own check (most failures in real runs).

Causes that are still there in the next run fail again on (mostly) the same cases. The
gold label of a failure is its cause id.
"""

import json
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from tca.domain import TestCase
from tca.ml.failures.records import FailureRecord
from tca.ml.trace.synth import SPECS, TraceProject
from tca.ml.trace.synth import generate as generate_trace

WIDGETS = ["Total", "Balance", "Counter", "Status", "Remaining", "Score", "Badge", "Summary"]
BUTTONS = ["Save", "Submit", "Confirm", "Continue", "Next", "Apply", "Send", "Done"]
BUTTON_STEPS = ["Click {b}", "Press the {b} button", "Click the {b} button", "Hit {b}"]
SIGN_IN = ["Sign in as {p}", "Log in as {p}", "Sign in with the test account"]
PERSONAS = ["an admin", "a standard user", "a manager", "a test user"]
ERROR_PAGES = [
    "something went wrong @ {u}",
    "500 internal server error @ {u}",
    "service unavailable @ {u}",
]
INFRA = [
    "net::ERR_CONNECTION_REFUSED at {u}",
    "Timeout {n}ms exceeded.",
    "Target page, context or browser has been closed",
    "net::ERR_NAME_NOT_RESOLVED at {u}",
]


@dataclass
class FailureSet:
    name: str
    records: list[FailureRecord]
    causes: list[str]  # gold cause id per record

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "records": [r.to_json() for r in self.records],
            "causes": self.causes,
        }

    @classmethod
    def from_json(cls, d: dict) -> "FailureSet":
        return cls(d["name"], [FailureRecord(**r) for r in d["records"]], list(d["causes"]))


def _url(rng: random.Random, component: str) -> str:
    return f"https://app.example.test/#/{component.lower().replace(' ', '-')}"


def _step(rng: random.Random, c: TestCase, after: int = 0):
    s = rng.choice(c.steps[after:] or c.steps)
    return s


def _base(run: int, c: TestCase, status: str, phase: str = "step") -> FailureRecord:
    return FailureRecord(run, c.external_id, c.title, status, c.section, phase)


class _Cause:
    """A planted cause: knows which cases it hits and how each failure reads."""

    def __init__(self, cid: str, cases: list[TestCase], make) -> None:
        self.cid, self.cases, self.make = cid, cases, make


def _causes(tp: TraceProject, rng: random.Random) -> list[_Cause]:
    specs = SPECS[tp.domain]
    comp_of = {
        c.external_id: specs[tp.origin[c.external_id][0]].component
        for c in tp.cases
        if tp.origin.get(c.external_id)
    }
    cases = [c for c in tp.cases if c.steps]
    out: list[_Cause] = []
    used: set[str] = set()

    def free(pool: list[TestCase]) -> list[TestCase]:
        return [c for c in pool if c.external_id not in used]

    kinds = ["signin", "component", "widget", "button", "ambiguous", "infra"]
    for kind in rng.sample(kinds, rng.randint(1, 4)):
        cid = f"{kind}-{len(out)}"
        if kind == "signin":
            hit = free([c for c in cases if "sign" in c.preconditions.lower()])
            if len(hit) < 2:
                hit = rng.sample(free(cases), min(len(free(cases)), rng.randint(2, 5)))
            text = rng.choice(SIGN_IN).format(p=rng.choice(PERSONAS))
            review = rng.random() < 0.5

            def make(run, c, text=text, review=review):
                r = _base(run, c, "needs_review" if review else "failed", "precondition")
                r.step_idx, r.step_text = 1, text
                if review:
                    r.kind, r.detail, r.target = "review", "click", "Sign in"
                    r.error = "low grounding confidence for 'Sign in'"
                else:
                    r.expected_text = "Dashboard is shown"
                    r.kind, r.detail, r.want = "assertion", "page", "Dashboard"
                    r.actual = "sign in @ https://app.example.test/#/login"
                return r

        elif kind == "component":
            comps = sorted(
                {comp_of[c.external_id] for c in free(cases) if c.external_id in comp_of}
            )
            if not comps:
                continue
            comp = rng.choice(comps)
            hit = [c for c in free(cases) if comp_of.get(c.external_id) == comp]
            page = rng.choice(ERROR_PAGES).format(u=_url(rng, comp))

            def make(run, c, page=page):
                s = _step(rng, c)
                r = _base(run, c, "failed")
                r.step_idx, r.step_text, r.expected_text = s.idx, s.action, s.expected
                if rng.random() < 0.65:
                    r.kind, r.detail = "assertion", rng.choice(["page", "text_visible"])
                    r.want = s.expected or s.action
                    r.actual = (
                        page
                        if r.detail == "page"
                        else "missing: " + " ".join((s.expected or s.action).lower().split()[:3])
                    )
                else:
                    r.status, r.kind, r.detail = "needs_review", "review", "click"
                    r.target = " ".join(s.action.split()[1:4])
                    r.error = f"low grounding confidence for {r.target!r}"
                return r

        elif kind == "widget":
            hit = rng.sample(free(cases), min(len(free(cases)), rng.randint(2, 5)))
            w = rng.choice(WIDGETS)

            def make(run, c, w=w):
                s = _step(rng, c)
                r = _base(run, c, "failed")
                want = str(rng.randint(1, 500))
                r.step_idx, r.step_text = s.idx, s.action
                r.expected_text = f"{w} shows {want}"
                r.kind, r.detail, r.target, r.want = "assertion", "element_text", w, want
                r.actual = str(int(want) + rng.choice([-10, 1, 3, 50]))
                return r

        elif kind in ("button", "ambiguous"):
            hit = rng.sample(free(cases), min(len(free(cases)), rng.randint(2, 4)))
            b = rng.choice(BUTTONS) if kind == "button" else rng.choice(WIDGETS) + " link"

            def make(run, c, b=b, kind=kind):
                s = _step(rng, c)
                r = _base(run, c, "needs_review")
                r.step_idx, r.step_text = s.idx, rng.choice(BUTTON_STEPS).format(b=b)
                r.kind, r.detail, r.target = "review", "click", b
                r.error = (
                    f"low grounding confidence for {b!r}"
                    if kind == "button"
                    else f"ambiguous target {b!r} (margin 0.0{rng.randint(0, 19):02d})"
                )
                return r

        else:  # infra
            hit = rng.sample(free(cases), min(len(free(cases)), rng.randint(2, 6)))
            tmpl = rng.choice(INFRA)

            def make(run, c, tmpl=tmpl):
                s = _step(rng, c)
                r = _base(run, c, "error", "")
                r.step_idx, r.step_text, r.expected_text = s.idx, s.action, s.expected
                r.kind = "case_error"
                r.error = tmpl.format(u="https://app.example.test/", n=rng.choice([5000, 30000]))
                return r

        if len(hit) >= 1:
            used.update(c.external_id for c in hit)
            out.append(_Cause(cid, hit, make))

    # One-off bugs.
    for k, c in enumerate(rng.sample(free(cases), min(len(free(cases)), rng.randint(1, 5)))):
        used.add(c.external_id)
        kind = rng.choice(["text_visible", "element_text", "page"])

        def make(run, c, kind=kind):
            s = next((st for st in c.steps if st.expected), c.steps[-1])
            r = _base(run, c, "failed")
            r.step_idx, r.step_text, r.expected_text = s.idx, s.action, s.expected
            r.kind, r.detail = "assertion", kind
            words = (s.expected or s.action).split()
            if kind == "element_text":
                r.target, r.want = " ".join(words[:2]), " ".join(words[-2:])
                r.actual = rng.choice(["", "0", "n/a", " ".join(words[-1:])])
            elif kind == "page":
                r.want, r.actual = " ".join(words[:3]), "home @ https://app.example.test/#/"
            else:
                r.want = s.expected or s.action
                r.actual = "missing: " + " ".join(w.lower() for w in words[-2:])
            return r

        out.append(_Cause(f"bug-{k}", [c], make))
    return out


def failure_set(tp: TraceProject, rng: random.Random) -> FailureSet:
    causes = _causes(tp, rng)
    records, gold = [], []
    for run in range(1, rng.randint(1, 3) + 1):
        for cause in causes:
            if run > 1 and rng.random() < 0.3:
                continue  # fixed before this run
            for c in cause.cases:
                if run > 1 and rng.random() < 0.15:
                    continue
                records.append(cause.make(run, c))
                gold.append(cause.cid)
    order = list(range(len(records)))
    rng.shuffle(order)
    return FailureSet(tp.name, [records[i] for i in order], [gold[i] for i in order])


def generate(n_per_domain: int, seed: int = 0) -> Iterator[FailureSet]:
    rng = random.Random(seed + 11)
    for tp in generate_trace(n_per_domain, seed=seed):
        fs = failure_set(tp, rng)
        if len(fs.records) >= 2:
            yield fs


def save(sets: list[FailureSet], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for s in sets:
            f.write(json.dumps(s.to_json()) + "\n")


def load(path: Path) -> list[FailureSet]:
    return [FailureSet.from_json(json.loads(line)) for line in path.open() if line.strip()]
