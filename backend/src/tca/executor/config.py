"""Per-project execution config: base URL, known pages, precondition fixtures."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class Fixture(BaseModel):
    """If a test case's preconditions match `match`, run `steps` first.

    Steps are plain-English manual steps, parsed and grounded like any other step.
    Named groups from `match` (and `ProjectConfig.defaults`) fill `{placeholders}`.
    """

    match: str
    steps: list[str]


class ProjectConfig(BaseModel):
    base_url: str = ""  # origin the test cases were written against
    run_base_url: str = ""  # where runs go by default, if different (URLs are rewritten)
    pages: dict[str, str] = Field(default_factory=dict)
    defaults: dict[str, str] = Field(default_factory=dict)
    preconditions: list[Fixture] = Field(default_factory=list)
    # "auto": trained ranker if installed, else embeddings. Or force "embedding" / "ranker".
    grounder: str = "auto"
    # Below this confidence / margin a step goes to review. Unset = the grounder's defaults
    # (cosine 0.6 / 0.02 for embeddings, calibrated probability 0.7 / 0.2 for the ranker).
    grounding_threshold: float | None = None
    grounding_margin: float | None = None
    # "auto": trained parser if a model is installed, else rules. Or force "rules" / "model".
    parser: str = "auto"
    # Values used when a step says "valid data", keyed by field label.
    test_data: dict[str, str] = Field(default_factory=dict)
    # Named groups of fields, e.g. "address" -> [Full name, Street address, City, ZIP code].
    field_groups: dict[str, list[str]] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "ProjectConfig":
        return cls.model_validate(yaml.safe_load(path.read_text()) or {})

    def fixture_steps(self, preconditions: str, base_url: str) -> list[str]:
        steps: list[str] = []
        for fixture in self.preconditions:
            m = re.search(fixture.match, preconditions, re.I)
            if not m:
                continue
            values = {**self.defaults, "base_url": base_url}
            values.update({k: v for k, v in m.groupdict().items() if v})
            steps.extend(s.format(**values) for s in fixture.steps)
        return steps
