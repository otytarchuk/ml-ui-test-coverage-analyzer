"""Generated projects for training the trace linker.

Each project is one domain from `domains.py` with the usual mess of a real test suite:
some requirements are missing (their tests point nowhere), sections are named
inconsistently, some cases cover two requirements, and a few smoke tests cover none.
The gold links are known by construction; the linker never sees the `refs` field.
"""

import json
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from tca.domain import Requirement, Step, TestCase
from tca.ml.trace.domains import DOMAINS, PRECONDITIONS, STRAY_CASES

PERSONAS = ["an admin", "a standard user", "a new user", "a manager", "a test user"]
KEY_PREFIXES = ["REQ", "US", "FR", "STORY", "PRD"]
TITLE_PREFIXES = ["Verify that ", "Check ", "Test: ", "Ensure "]


@dataclass
class CaseSpec:
    title: str
    steps: list[str]
    expected: str


@dataclass
class ReqSpec:
    component: str
    title: str
    description: str
    cases: list[CaseSpec] = field(default_factory=list)


def parse_domain(text: str) -> list[ReqSpec]:
    reqs: list[ReqSpec] = []
    for line in text.strip().splitlines():
        if line.lstrip().startswith("- "):
            body = line.strip()[2:]
            title, _, rest = body.partition(" :: ")
            steps, _, expected = rest.partition(" => ")
            reqs[-1].cases.append(
                CaseSpec(title.strip(), [s.strip() for s in steps.split(";")], expected.strip())
            )
        elif line.strip():
            component, title, desc = (p.strip() for p in line.split("|"))
            reqs.append(ReqSpec(component, title, desc))
    return reqs


SPECS: dict[str, list[ReqSpec]] = {name: parse_domain(text) for name, text in DOMAINS.items()}


@dataclass
class TraceProject:
    name: str
    domain: str
    requirements: list[Requirement]
    cases: list[TestCase]
    gold: dict[str, list[str]]  # case id -> requirement keys it really tests
    # case id -> indices into SPECS[domain] the case was written from (risk model labels)
    origin: dict[str, list[int]] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "domain": self.domain,
            "requirements": [r.model_dump(mode="json") for r in self.requirements],
            "cases": [c.model_dump(mode="json") for c in self.cases],
            "gold": self.gold,
            "origin": self.origin,
        }

    @classmethod
    def from_json(cls, d: dict) -> "TraceProject":
        return cls(
            name=d["name"],
            domain=d["domain"],
            requirements=[Requirement.model_validate(r) for r in d["requirements"]],
            cases=[TestCase.model_validate(c) for c in d["cases"]],
            gold={k: list(v) for k, v in d["gold"].items()},
            origin={k: list(v) for k, v in d.get("origin", {}).items()},
        )


def _lower_first(s: str) -> str:
    return s[:1].lower() + s[1:]


def _section(rng: random.Random, spec: ReqSpec, components: list[str]) -> str:
    roll = rng.random()
    if roll < 0.35:
        return spec.component
    if roll < 0.6:
        words = re.findall(r"[A-Za-z]+", spec.title)
        return f"{spec.component} > {' '.join(words[-2:]).capitalize()}"
    if roll < 0.75:
        return rng.choice(["Regression", "Smoke", "Sprint 14", "Release 2.3"])
    if roll < 0.9:
        return ""
    return rng.choice(components)  # filed under the wrong section


def _steps(rng: random.Random, spec: ReqSpec, case: CaseSpec) -> list[Step]:
    actions = list(case.steps)
    if rng.random() < 0.35:
        actions.insert(0, f"Open the {spec.component} page")
    if rng.random() < 0.25:
        actions.insert(0, f"Sign in as {rng.choice(PERSONAS)}")
    steps = [Step(idx=i + 1, action=a) for i, a in enumerate(actions)]
    steps[-1].expected = case.expected
    return steps


def generate_project(domain: str, rng: random.Random, name: str) -> TraceProject:
    specs = SPECS[domain]
    components = sorted({s.component for s in specs})
    prefix = rng.choice(KEY_PREFIXES)
    order = list(range(len(specs)))
    rng.shuffle(order)
    keys = {i: f"{prefix}-{n + 1}" for n, i in enumerate(order)}
    kept = {i for i in range(len(specs)) if rng.random() < 0.85}
    # Requirements nobody wrote a test for yet (the coverage gaps).
    untested = {i for i in kept if rng.random() < 0.15}

    requirements = []
    for i in sorted(kept, key=lambda i: order.index(i)):
        s = specs[i]
        roll = rng.random()
        title = f"{s.component}: {s.title}" if roll < 0.2 else s.title
        desc = "" if rng.random() < 0.25 else s.description
        requirements.append(
            Requirement(key=keys[i], title=title, description=desc, component=s.component)
        )

    drafts: list[tuple[str, str, list[Step], str, list[str], list[int]]] = []
    for i, s in enumerate(specs):
        gold = [keys[i]] if i in kept else []
        if i in untested:
            continue
        for c in s.cases:
            if rng.random() > 0.8:
                continue
            title = c.title
            if rng.random() < 0.25:
                title = rng.choice(TITLE_PREFIXES) + _lower_first(title)
            pre = rng.choice(PRECONDITIONS).format(persona=rng.choice(PERSONAS))
            drafts.append((title, _section(rng, s, components), _steps(rng, s, c), pre, gold, [i]))

    # A few cases exercise two requirements in one flow.
    for _ in range(rng.randint(0, 2)):
        a, b = rng.sample([i for i in range(len(specs)) if i not in untested], 2)
        ca, cb = rng.choice(specs[a].cases), rng.choice(specs[b].cases)
        steps = _steps(rng, specs[a], ca) + _steps(rng, specs[b], cb)
        for n, st in enumerate(steps, start=1):
            st.idx = n
        gold = [keys[j] for j in (a, b) if j in kept]
        title = f"{ca.title}, then {_lower_first(cb.title)}"
        drafts.append((title, specs[a].component, steps, "", gold, [a, b]))

    for title, actions, expected in rng.sample(STRAY_CASES, rng.randint(0, 2)):
        steps = [Step(idx=i + 1, action=a) for i, a in enumerate(actions)]
        steps[-1].expected = expected
        drafts.append((title, rng.choice(["Smoke", "General", ""]), steps, "", [], []))

    rng.shuffle(drafts)
    cases, gold_map, origin = [], {}, {}
    for n, (title, section, steps, pre, gold, src) in enumerate(drafts, start=1):
        cid = f"C{n}"
        cases.append(
            TestCase(external_id=cid, title=title, section=section, preconditions=pre, steps=steps)
        )
        gold_map[cid] = gold
        origin[cid] = src
    return TraceProject(name, domain, requirements, cases, gold_map, origin)


def generate(n_per_domain: int, seed: int = 0) -> Iterator[TraceProject]:
    rng = random.Random(seed)
    for domain in sorted(SPECS):
        for k in range(n_per_domain):
            yield generate_project(domain, rng, f"{domain}-{k}")


def save(projects: list[TraceProject], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in projects:
            f.write(json.dumps(p.to_json()) + "\n")


def load(path: Path) -> list[TraceProject]:
    return [TraceProject.from_json(json.loads(line)) for line in path.open() if line.strip()]


def from_refs(name: str, requirements: list[Requirement], cases: list[TestCase]) -> TraceProject:
    """A real project whose TMS refs serve as gold (refs to unknown keys are dropped)."""
    known = {r.key for r in requirements}
    gold = {c.external_id: [r for r in c.refs if r in known] for c in cases}
    return TraceProject(name, "real", requirements, cases, gold)
