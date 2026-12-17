"""Generated test suites with known "true" priorities, for the risk model.

Built on the trace linker's generated projects (8 non-shop domains). Each case gets the
priority its requirement deserves (`labels.py`), with the inconsistency of a real team:
negative and edge cases are often one level lower than the happy path, and some teams
rate a whole requirement a level up or down. Then the suite is made messy the way a
TMS export is:

* some cases have no priority (missing);
* a few have a wrong one, two or more levels off (a "Low" checkout case) - the
  suspicious ones the model should flag;
* refs are filled in for most cases, and only some projects give requirements a priority.

Severity is derived from the true priority with its own noise.
"""

import json
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from tca.domain import Priority, Requirement, Severity, TestCase
from tca.ml.risk.labels import REQUIREMENT_PRIORITY, STRAY_PRIORITY
from tca.ml.trace.synth import SPECS, TraceProject
from tca.ml.trace.synth import generate as generate_trace

PRIORITIES = [Priority.LOW, Priority.MEDIUM, Priority.HIGH, Priority.CRITICAL]
SEVERITIES = [Severity.TRIVIAL, Severity.MINOR, Severity.MAJOR, Severity.CRITICAL, Severity.BLOCKER]
# True priority -> severity distribution.
SEVERITY_OF = {
    Priority.CRITICAL: [(Severity.BLOCKER, 0.6), (Severity.CRITICAL, 0.4)],
    Priority.HIGH: [(Severity.CRITICAL, 0.35), (Severity.MAJOR, 0.65)],
    Priority.MEDIUM: [(Severity.MAJOR, 0.5), (Severity.MINOR, 0.5)],
    Priority.LOW: [(Severity.MINOR, 0.55), (Severity.TRIVIAL, 0.45)],
}


def shift(p: Priority, k: int) -> Priority:
    return PRIORITIES[min(3, max(0, PRIORITIES.index(p) + k))]


@dataclass
class RiskProject:
    name: str
    domain: str
    requirements: list[Requirement]
    cases: list[TestCase]  # priority / severity as "in the TMS": may be missing or wrong
    true_priority: dict[str, Priority]
    true_severity: dict[str, Severity]
    corrupted: set[str] = field(default_factory=set)  # cases whose TMS priority is wrong

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "domain": self.domain,
            "requirements": [r.model_dump(mode="json") for r in self.requirements],
            "cases": [c.model_dump(mode="json") for c in self.cases],
            "true_priority": {k: v.value for k, v in self.true_priority.items()},
            "true_severity": {k: v.value for k, v in self.true_severity.items()},
            "corrupted": sorted(self.corrupted),
        }

    @classmethod
    def from_json(cls, d: dict) -> "RiskProject":
        return cls(
            name=d["name"],
            domain=d["domain"],
            requirements=[Requirement.model_validate(r) for r in d["requirements"]],
            cases=[TestCase.model_validate(c) for c in d["cases"]],
            true_priority={k: Priority(v) for k, v in d["true_priority"].items()},
            true_severity={k: Severity(v) for k, v in d["true_severity"].items()},
            corrupted=set(d.get("corrupted", [])),
        )


def _pick(rng: random.Random, options: list[tuple[Severity, float]]) -> Severity:
    return rng.choices([o for o, _ in options], [w for _, w in options])[0]


def from_trace(tp: TraceProject, rng: random.Random) -> RiskProject:
    specs = SPECS[tp.domain]
    tiers = REQUIREMENT_PRIORITY[tp.domain]
    # This team's view of each requirement: mostly the hand label, sometimes a level off.
    team = {
        i: shift(tiers[s.title], rng.choice([-1, 1]) if rng.random() < 0.15 else 0)
        for i, s in enumerate(specs)
    }
    seen: set[int] = set()
    true_p: dict[str, Priority] = {}
    # Cases come shuffled; the happy path is the first case listed for its requirement.
    first_case = {i: specs[i].cases[0].title for i in range(len(specs))}
    for c in tp.cases:
        src = tp.origin.get(c.external_id, [])
        if not src:
            stray = next((v for k, v in STRAY_PRIORITY.items() if k == c.title), Priority.LOW)
            true_p[c.external_id] = stray
            continue
        levels = []
        for i in src:
            p = team[i]
            happy = first_case[i].lower() in c.title.lower()
            if not happy and len(src) == 1:
                roll = rng.random()
                p = shift(p, -1) if roll < 0.4 else shift(p, 1) if roll < 0.45 else p
            levels.append(p)
            seen.add(i)
        true_p[c.external_id] = max(levels, key=PRIORITIES.index)

    true_s = {cid: _pick(rng, SEVERITY_OF[p]) for cid, p in true_p.items()}

    # Requirement priorities: some projects never fill them in.
    req_prio = rng.random() < 0.6
    key_spec = {}
    for i, s in enumerate(specs):
        for r in tp.requirements:
            if r.title.endswith(s.title):
                key_spec[r.key] = i
    requirements = [
        r.model_copy(
            update={
                "priority": team[key_spec[r.key]]
                if req_prio and r.key in key_spec and rng.random() < 0.9
                else None
            }
        )
        for r in tp.requirements
    ]

    cases, corrupted = [], set()
    refs_rate = rng.uniform(0.6, 1.0)
    for c in tp.cases:
        cid = c.external_id
        p: Priority | None = true_p[cid]
        roll = rng.random()
        if roll < 0.1:
            p = None
        elif roll < 0.18:
            k = PRIORITIES.index(true_p[cid])
            far = [q for j, q in enumerate(PRIORITIES) if abs(j - k) >= 2]
            p = rng.choice(far)
            corrupted.add(cid)
        s: Severity | None = true_s[cid]
        roll = rng.random()
        if roll < 0.1:
            s = None
        elif roll < 0.15:
            k = SEVERITIES.index(true_s[cid])
            s = rng.choice([q for j, q in enumerate(SEVERITIES) if abs(j - k) >= 2])
        refs = list(tp.gold.get(cid, [])) if rng.random() < refs_rate else []
        cases.append(c.model_copy(update={"priority": p, "severity": s, "refs": refs}))
    return RiskProject(tp.name, tp.domain, requirements, cases, true_p, true_s, corrupted)


def generate(n_per_domain: int, seed: int = 0) -> Iterator[RiskProject]:
    rng = random.Random(seed + 7)
    for tp in generate_trace(n_per_domain, seed=seed):
        yield from_trace(tp, rng)


def save(projects: list[RiskProject], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in projects:
            f.write(json.dumps(p.to_json()) + "\n")


def load(path: Path) -> list[RiskProject]:
    return [RiskProject.from_json(json.loads(line)) for line in path.open() if line.strip()]


def from_tms(name: str, requirements: list[Requirement], cases: list[TestCase]) -> RiskProject:
    """A real project whose TMS priorities serve as gold (cases without one are left out of
    scoring but still give context)."""
    return RiskProject(
        name,
        "real",
        requirements,
        cases,
        {c.external_id: c.priority for c in cases if c.priority},
        {c.external_id: c.severity for c in cases if c.severity},
    )
