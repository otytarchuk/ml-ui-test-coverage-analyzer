"""Read test cases straight from TestRail (API v2), instead of a CSV export.

Only reads. Handles paging (`_links.next`, TestRail 6.7+, and the older bare lists),
HTTP 429 with `Retry-After`, nested sections, separated and text steps, and a dropdown
custom field for severity (`custom_severity` by default).
"""

import time
from collections.abc import Iterator
from typing import Any

import httpx

from tca.connectors._common import parse_enum, split_refs
from tca.connectors.testrail_csv import ImportResult, _split_numbered
from tca.domain import Priority, Severity, Step, TestCase


class TestRailError(RuntimeError):
    __test__ = False


class TestRailClient:
    __test__ = False

    def __init__(
        self,
        base_url: str,
        user: str,
        api_key: str,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self._http = httpx.Client(
            auth=(user, api_key),
            headers={"Content-Type": "application/json"},
            transport=transport,
            timeout=timeout,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "TestRailClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def get(self, endpoint: str) -> Any:
        """GET `index.php?/api/v2/<endpoint>`; endpoint may carry `&key=value` parameters."""
        endpoint = endpoint.removeprefix("/api/v2/")
        url = f"{self.base_url}/index.php?/api/v2/{endpoint}"
        for attempt in range(self.max_retries + 1):
            try:
                r = self._http.get(url)
            except httpx.HTTPError as e:
                raise TestRailError(f"cannot reach TestRail: {e}") from e
            if r.status_code == 429 and attempt < self.max_retries:
                time.sleep(float(r.headers.get("Retry-After", "1") or 1))
                continue
            if r.status_code in (401, 403):
                raise TestRailError(f"TestRail refused the credentials ({r.status_code})")
            if r.status_code >= 400:
                try:
                    detail = r.json().get("error", r.text)
                except ValueError:
                    detail = r.text
                raise TestRailError(f"TestRail {r.status_code}: {detail}")
            return r.json()
        raise TestRailError("TestRail rate limit: too many retries")

    def get_all(self, endpoint: str, key: str) -> Iterator[dict]:
        """Follow `_links.next` until the last page."""
        page: str | None = endpoint
        while page:
            data = self.get(page)
            if isinstance(data, list):  # TestRail before 6.7: no paging
                yield from data
                return
            yield from data.get(key, [])
            page = (data.get("_links") or {}).get("next")


def _dropdown(fields: list[dict], system_name: str, project_id: int) -> dict[int, str]:
    """Option id -> label of a dropdown custom field, for this project's config."""
    for f in fields:
        if f.get("system_name") != system_name:
            continue
        for cfg in f.get("configs", []):
            ctx = cfg.get("context", {})
            if ctx.get("is_global") or project_id in (ctx.get("project_ids") or []):
                items = (cfg.get("options") or {}).get("items", "")
                options = {}
                for line in items.splitlines():
                    key, _, label = line.partition(",")
                    if key.strip().isdigit():
                        options[int(key)] = label.strip()
                return options
    return {}


def _section_paths(sections: list[dict]) -> dict[int, str]:
    by_id = {s["id"]: s for s in sections}
    paths: dict[int, str] = {}

    def path(sid: int) -> str:
        if sid not in paths:
            s = by_id[sid]
            parent = s.get("parent_id")
            paths[sid] = f"{path(parent)} > {s['name']}" if parent in by_id else s["name"]
        return paths[sid]

    for sid in by_id:
        path(sid)
    return paths


def _steps(case: dict) -> list[Step]:
    separated = case.get("custom_steps_separated")
    if separated:
        return [
            Step(idx=i + 1, action=(s.get("content") or "").strip(), expected=(s.get("expected") or "").strip())
            for i, s in enumerate(separated)
            if (s.get("content") or "").strip()
        ]  # fmt: skip
    actions = _split_numbered(case.get("custom_steps") or "")
    expected = _split_numbered(case.get("custom_expected") or "")
    return [
        Step(idx=i + 1, action=a, expected=expected[i] if i < len(expected) else "")
        for i, a in enumerate(actions)
    ]


def fetch_cases(
    client: TestRailClient,
    project_id: int,
    suite_id: int | None = None,
    severity_field: str = "custom_severity",
) -> ImportResult:
    """All cases of a project (or one suite of it) in the canonical model."""
    result = ImportResult()
    suite = f"&suite_id={suite_id}" if suite_id else ""
    priorities = {}
    for p in client.get("get_priorities"):
        priorities[p["id"]] = parse_enum(Priority, p.get("name", "")) or parse_enum(
            Priority, p.get("short_name", "")
        )
        if priorities[p["id"]] is None:
            result.warnings.append(f"priority {p.get('name')!r} has no match, left empty")
    types = {t["id"]: t["name"] for t in client.get("get_case_types")}
    severities = _dropdown(client.get("get_case_fields"), severity_field, project_id)
    sections = _section_paths(list(client.get_all(f"get_sections/{project_id}{suite}", "sections")))

    for c in client.get_all(f"get_cases/{project_id}{suite}", "cases"):
        cid = f"C{c['id']}"
        raw_sev = severities.get(c.get(severity_field) or -1, "")
        severity = parse_enum(Severity, raw_sev)
        if raw_sev and severity is None:
            result.warnings.append(f"{cid}: unknown severity {raw_sev!r}")
        case = TestCase(
            external_id=cid,
            title=c.get("title") or "",
            section=sections.get(c.get("section_id") or -1, ""),
            test_type=types.get(c.get("type_id") or -1, ""),
            priority=priorities.get(c.get("priority_id") or -1),
            severity=severity,
            preconditions=(c.get("custom_preconds") or "").strip(),
            refs=split_refs(c.get("refs") or ""),
            steps=_steps(c),
        )
        if not case.title:
            result.warnings.append(f"{cid}: no title, skipped")
            continue
        if not case.steps:
            result.warnings.append(f"{cid}: no steps")
        result.test_cases.append(case)
    return result
