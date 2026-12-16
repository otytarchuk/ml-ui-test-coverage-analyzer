"""Log every grounding decision of a real run, to build a hand-checked gold set."""

import json
from pathlib import Path

from tca.connectors import parse_testrail_csv
from tca.executor.config import ProjectConfig
from tca.executor.grounding import Grounder


def collect_decisions(
    testcases: Path,
    config: ProjectConfig,
    grounder: Grounder,
    out: Path,
    artifacts: Path,
    base_url: str | None = None,
    cases: list[str] | None = None,
) -> int:
    """Run the cases and write one JSON line per distinct grounding decision.

    `gold` is proposed as the element the grounder chose when it was confident enough to
    act, and left empty when the step went to review; every row still needs a human check.
    Identical decisions (same page, query and candidates) are written once.
    """
    from tca.execution import make_parser
    from tca.executor.runner import Runner

    decisions: list[dict] = []
    runner = Runner(
        make_parser(config),
        grounder,
        config,
        artifacts,
        base_url=base_url,
        on_decision=decisions.append,
    )
    test_cases = parse_testrail_csv(testcases).test_cases
    if cases:
        test_cases = [c for c in test_cases if c.external_id in set(cases)]
    runner.run(test_cases, artifacts / "collect")

    seen: set[str] = set()
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as fh:
        for d in decisions:
            names = [(c["role"], c["aria_label"], c["text"], c["elem_id"]) for c in d["candidates"]]
            path = d["url"].split("#", 1)[1] if "#" in d["url"] else ""
            key = json.dumps([d["kind"], d["target"].lower(), d["context"], path, names])
            if key in seen:
                continue
            seen.add(key)
            confident = d["confidence"] >= runner.threshold and d["margin"] >= runner.margin
            row = {
                "id": f"{d['case']}-{d['phase'][0]}{d['step']}-{n}",
                "step_text": d["text"],
                "url_path": path,
                "kind": d["kind"],
                "target": d["target"],
                "context": d["context"],
                "value": d["value"],
                "gold": d["chosen"] if confident else None,
                "candidates": d["candidates"],
            }
            fh.write(json.dumps(row) + "\n")
            n += 1
    return n
