"""Execute manual test cases in a real browser with Playwright.

For each step: parse -> (for each action) collect candidates -> ground -> act -> check the
expected result -> screenshot. Low grounding confidence never guesses: the step becomes
`needs_review` and the rest of the case is skipped.
"""

import re
import time
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Browser, Page, sync_playwright
from playwright.sync_api import Error as PlaywrightError
from pydantic import BaseModel, Field

from tca.domain import TestCase
from tca.executor.config import ProjectConfig
from tca.executor.dom import COLLECT_JS, Candidate
from tca.executor.grounding import Grounder, GroundingResult, Scored
from tca.executor.memory import SelectorMemory, url_key
from tca.executor.parsing import (
    VALID_DATA,
    Action,
    ActionType,
    Assertion,
    AssertionType,
    ParsedStep,
    StepParser,
    content_tokens,
)

_GROUP_WORDS = {"fields", "form", "details", "section", "information", "data"}

FIRST_IN_LIST_JS = r"""
(text) => {
  const want = text.trim().toLowerCase();
  const visible = (el) => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const hits = [...document.querySelectorAll('body *')].filter(el =>
    visible(el) && el.innerText && el.innerText.trim().toLowerCase().includes(want) &&
    ![...el.children].some(c => c.innerText && c.innerText.trim().toLowerCase().includes(want)));
  if (!hits.length) return { found: false };
  // Climb to the repeated item: an ancestor whose parent has several same-tag children.
  let item = hits[0];
  while (item.parentElement && item.parentElement !== document.body) {
    const sibs = [...item.parentElement.children].filter(c => c.tagName === item.tagName && visible(c));
    if (sibs.length >= 2) {
      return { found: true, first: sibs[0] === item, first_text: sibs[0].innerText.trim().split(/\r?\n/)[0] };
    }
    item = item.parentElement;
  }
  return { found: true, first: false, first_text: '' };
}
"""


def expand_test_data(actions: list[Action], config: ProjectConfig) -> list[Action]:
    """Replace "valid data" fills with concrete values from the project's test data."""
    out: list[Action] = []
    groups = {k.lower(): v for k, v in config.field_groups.items()}
    data = config.test_data
    for a in actions:
        if a.type is not ActionType.FILL or a.value != VALID_DATA:
            out.append(a)
            continue
        tokens = set(content_tokens(a.target))
        group = next(
            (g for g in groups if set(content_tokens(g)) <= tokens and tokens & _GROUP_WORDS), None
        )
        if group:
            out.extend(
                a.model_copy(update={"target": f, "value": data.get(f, "")}) for f in groups[group]
            )
            continue
        scored = sorted(
            ((len(tokens & set(content_tokens(k))), -len(k), k) for k in data),
            reverse=True,
        )
        if scored and scored[0][0] > 0:
            key = scored[0][2]
            out.append(a.model_copy(update={"target": key, "value": data[key]}))
        else:
            out.append(Action(type=ActionType.UNSUPPORTED, raw=a.raw))
    return out


class Status(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NEEDS_REVIEW = "needs_review"
    MANUAL_CHECK = "manual_check"
    SKIPPED = "skipped"
    ERROR = "error"


# Worst first: the case status is the worst step status.
SEVERITY_ORDER = [
    Status.ERROR,
    Status.FAILED,
    Status.NEEDS_REVIEW,
    Status.MANUAL_CHECK,
    Status.PASSED,
    Status.SKIPPED,
]


def worst(statuses: list[Status]) -> Status:
    for s in SEVERITY_ORDER:
        if s in statuses:
            return s
    return Status.PASSED


class ActionResult(BaseModel):
    action: Action
    status: Status
    confidence: float | None = None
    margin: float | None = None
    selector: str = ""
    element: str = ""
    ranked: list[Scored] = Field(default_factory=list)
    # "memory" when a reviewed answer picked the element instead of the grounder.
    source: str = ""
    # Kept only for steps sent to review: the page and every candidate, so a reviewer's
    # answer can become ranker training data.
    url_path: str = ""
    candidates: list[dict] = Field(default_factory=list)
    error: str = ""


class AssertionResult(BaseModel):
    assertion: Assertion
    status: Status
    actual: str = ""
    confidence: float | None = None
    error: str = ""


class StepRun(BaseModel):
    phase: str  # "precondition" | "step"
    idx: int
    action_text: str
    expected_text: str = ""
    parsed: ParsedStep
    status: Status
    actions: list[ActionResult] = Field(default_factory=list)
    assertions: list[AssertionResult] = Field(default_factory=list)
    screenshot: str = ""
    duration_ms: int = 0


class CaseRun(BaseModel):
    external_id: str
    title: str
    status: Status
    steps: list[StepRun]
    trace: str = ""
    error: str = ""
    duration_ms: int = 0


_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


class Runner:
    def __init__(
        self,
        parser: StepParser,
        grounder: Grounder,
        config: ProjectConfig,
        artifacts_dir: Path,
        base_url: str | None = None,
        threshold: float | None = None,
        margin: float | None = None,
        action_timeout_ms: int = 5000,
        assert_timeout_s: float = 2.5,
        on_decision: Callable[[dict], None] | None = None,
        memory: SelectorMemory | None = None,
    ) -> None:
        self.parser = parser
        self.grounder = grounder
        self.config = config
        self.base_url = (base_url or config.base_url).rstrip("/")
        self.threshold = next(
            v for v in (threshold, config.grounding_threshold, grounder.threshold) if v is not None
        )
        self.margin = next(
            v for v in (margin, config.grounding_margin, grounder.margin) if v is not None
        )
        self.artifacts_dir = artifacts_dir
        self.action_timeout_ms = action_timeout_ms
        self.assert_timeout_s = assert_timeout_s
        # Opt-in: called with every grounding decision and its full candidate list.
        self.on_decision = on_decision
        self._where: dict[str, str | int] = {}
        self.memory = memory or SelectorMemory()
        self._last_candidates: list[Candidate] = []

    # ------------------------------------------------------------------ helpers
    def _url(self, url: str) -> str:
        """Rewrite the origin the cases were written for to the run's base URL."""
        if url.startswith("#"):
            return f"{self.base_url}/{url}"
        if url.startswith("/"):
            return self.base_url + url
        src = urlsplit(self.config.base_url) if self.config.base_url else None
        parts = urlsplit(url)
        if src and (parts.scheme, parts.netloc) == (src.scheme, src.netloc):
            return self.base_url + url[len(f"{src.scheme}://{src.netloc}") :]
        return url

    @staticmethod
    def _candidates(page: Page) -> list[Candidate]:
        return [Candidate.model_validate(c) for c in page.evaluate(COLLECT_JS)]

    def _remembered(self, page: Page, action: Action) -> Candidate | None:
        """The element a reviewer picked for this step on this page, if it is still there."""
        if not self.memory:
            return None
        selector = self.memory.lookup(action.type, action.target, action.context, page.url)
        if selector is None:
            return None
        matches = [c for c in self._candidates(page) if c.stable_selector() == selector]
        return matches[0] if len(matches) == 1 else None

    def _ground(
        self,
        page: Page,
        kind: ActionType | str,
        target: str,
        context: str = "",
        value: str = "",
        log: bool = True,
    ) -> GroundingResult:
        candidates = self._candidates(page)
        self._last_candidates = candidates
        g = self.grounder.ground(kind, target, candidates, context, value)
        if self.on_decision and log:
            self.on_decision(
                {
                    **self._where,
                    "url": page.url,
                    "kind": str(kind),
                    "target": target,
                    "context": context,
                    "value": value,
                    "chosen": g.candidate.tca_id if g.candidate else None,
                    "confidence": g.confidence,
                    "margin": g.margin,
                    "candidates": [c.model_dump() for c in candidates],
                }
            )
        return g

    def _poll(self, check: Callable[[], tuple[bool, str]]) -> tuple[bool, str]:
        deadline = time.monotonic() + self.assert_timeout_s
        ok, actual = check()
        while not ok and time.monotonic() < deadline:
            time.sleep(0.25)
            ok, actual = check()
        return ok, actual

    # ------------------------------------------------------------------ actions
    def _select_option(self, page: Page, cand: Candidate, value: str) -> None:
        v = value.lower()
        label = next((o for o in cand.options if o.lower() == v), None) or next(
            (o for o in cand.options if v in o.lower()), None
        )
        if label is None:
            raise PlaywrightError(f"no option matching {value!r} in {cand.options}")
        page.locator(f'[data-tca-id="{cand.tca_id}"]').select_option(label=label)

    def _do(self, page: Page, action: Action) -> ActionResult:
        kind = action.type
        if kind is ActionType.UNSUPPORTED:
            return ActionResult(
                action=action, status=Status.NEEDS_REVIEW, error="step not understood"
            )
        if kind is ActionType.OBSERVE:
            return ActionResult(action=action, status=Status.PASSED)
        if kind is ActionType.NAVIGATE:
            page.goto(self._url(action.url), wait_until="load")
            return ActionResult(action=action, status=Status.PASSED, confidence=1.0)
        if kind is ActionType.RELOAD:
            page.reload(wait_until="load")
            return ActionResult(action=action, status=Status.PASSED, confidence=1.0)

        remembered = self._remembered(page, action)
        if remembered is not None:
            cand = remembered
            result = ActionResult(
                action=action, status=Status.PASSED, confidence=1.0, margin=1.0, source="memory"
            )
        else:
            g = self._ground(page, kind, action.target, action.context, action.value)
            result = ActionResult(
                action=action,
                status=Status.PASSED,
                confidence=g.confidence,
                margin=g.margin,
                ranked=g.ranked,
            )
            cand = g.candidate
            if cand is None or g.confidence < self.threshold or g.margin < self.margin:
                result.status = Status.NEEDS_REVIEW
                result.error = (
                    f"ambiguous target {action.target!r} (margin {g.margin:.3f})"
                    if cand is not None and g.confidence >= self.threshold
                    else f"low grounding confidence for {action.target!r}"
                )
                result.url_path = url_key(page.url)
                result.candidates = [c.model_dump() for c in self._last_candidates]
                return result
        result.selector = cand.stable_selector()
        result.element = cand.describe()

        loc = page.locator(f'[data-tca-id="{cand.tca_id}"]')
        t = self.action_timeout_ms
        if kind is ActionType.CLICK:
            loc.click(timeout=t)
        elif kind in (ActionType.FILL, ActionType.SELECT) and cand.tag == "select":
            self._select_option(page, cand, action.value)
        elif kind is ActionType.FILL and cand.role in {"checkbox", "radio"}:
            loc.check(timeout=t)
        elif kind is ActionType.FILL:
            loc.fill(action.value, timeout=t)
            loc.dispatch_event("change")
        elif kind is ActionType.SELECT:
            loc.click(timeout=t)
        elif kind is ActionType.CHECK:
            loc.check(timeout=t)
        elif kind is ActionType.UNCHECK:
            loc.uncheck(timeout=t)
        page.wait_for_timeout(150)
        return result

    # ------------------------------------------------------------------ assertions
    def _check(self, page: Page, a: Assertion) -> AssertionResult:
        if a.type is AssertionType.UNSUPPORTED:
            return AssertionResult(assertion=a, status=Status.MANUAL_CHECK)

        if a.type is AssertionType.TEXT_VISIBLE:
            want = _norm(a.text)

            def check() -> tuple[bool, str]:
                body = _norm(page.inner_text("body"))
                if a.exact:
                    return want in body, ""
                tokens = set(content_tokens(body))
                missing = [t for t in content_tokens(want) if t not in tokens]
                return not missing, f"missing: {', '.join(missing)}" if missing else ""

            ok, actual = self._poll(check)
            return AssertionResult(
                assertion=a, status=Status.PASSED if ok else Status.FAILED, actual=actual
            )

        if a.type is AssertionType.PAGE:
            want = _norm(a.text)

            def check() -> tuple[bool, str]:
                headings = _norm(" ".join(page.locator("h1, h2").all_inner_texts()))
                url = page.url.lower()
                # Words may be split across heading and URL: "Order confirmation" ->
                # heading "Thank you for your order!" + URL "#/confirmation".
                seen = headings + " " + url
                found = all(t in seen for t in content_tokens(want))
                return want in headings or found, f"{headings} @ {page.url}"

            ok, actual = self._poll(check)
            return AssertionResult(
                assertion=a, status=Status.PASSED if ok else Status.FAILED, actual=actual
            )

        if a.type is AssertionType.ORDER_FIRST:

            def check() -> tuple[bool, str]:
                r = page.evaluate(FIRST_IN_LIST_JS, a.text)
                if not r.get("found"):
                    return False, "<not found>"
                return bool(r.get("first")), f"first is {r.get('first_text', '')!r}"

            ok, actual = self._poll(check)
            return AssertionResult(
                assertion=a, status=Status.PASSED if ok else Status.FAILED, actual=actual
            )

        # ELEMENT_TEXT
        want = _norm(a.value)
        state: dict[str, float | None] = {"conf": None}

        def check() -> tuple[bool, str]:
            g = self._ground(page, "assert", a.target, log=False)
            state["conf"] = g.confidence
            if g.candidate is None or g.confidence < self.threshold:
                return False, "<not found>"
            actual = _norm(g.candidate.current_text())
            return actual == want or (len(want) > 3 and want in actual), actual

        ok, actual = self._poll(check)
        if self.on_decision:
            self._ground(page, "assert", a.target)  # log the final decision once
        conf = state["conf"]
        if not ok and (conf is None or conf < self.threshold):
            return AssertionResult(
                assertion=a, status=Status.MANUAL_CHECK, confidence=conf,
                error=f"could not locate {a.target!r}",
            )  # fmt: skip
        return AssertionResult(
            assertion=a,
            status=Status.PASSED if ok else Status.FAILED,
            actual=actual,
            confidence=conf,
        )

    # ------------------------------------------------------------------ steps / cases
    def _step(
        self, page: Page, phase: str, idx: int, text: str, expected: str, shot: Path
    ) -> StepRun:
        start = time.monotonic()
        self._where = {"case": shot.parent.name, "phase": phase, "step": idx, "text": text}
        parsed = self.parser.parse(text, expected)
        step = StepRun(
            phase=phase, idx=idx, action_text=text, expected_text=expected,
            parsed=parsed, status=Status.PASSED,
        )  # fmt: skip
        for action in expand_test_data(parsed.actions, self.config):
            try:
                res = self._do(page, action)
            except PlaywrightError as exc:
                res = ActionResult(
                    action=action, status=Status.FAILED, error=str(exc).splitlines()[0]
                )
            step.actions.append(res)
            if res.status is not Status.PASSED:
                break
        action_status = worst([r.status for r in step.actions]) if step.actions else Status.PASSED
        if action_status is Status.PASSED:
            step.assertions = [self._check(page, a) for a in parsed.assertions]
        statuses = [action_status, *(r.status for r in step.assertions)]
        step.status = worst(statuses)
        try:
            shot.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=shot)
            step.screenshot = str(shot.relative_to(self.artifacts_dir))
        except PlaywrightError:
            pass
        step.duration_ms = int((time.monotonic() - start) * 1000)
        return step

    def run_case(self, browser: Browser, case: TestCase, out_dir: Path) -> CaseRun:
        start = time.monotonic()
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        context.tracing.start(screenshots=True, snapshots=True)
        page = context.new_page()
        steps: list[StepRun] = []
        error = ""
        case_dir = out_dir / case.external_id
        try:
            page.goto(self.base_url, wait_until="load")
            plan = [
                ("precondition", i + 1, s, "")
                for i, s in enumerate(self.config.fixture_steps(case.preconditions, self.base_url))
            ] + [("step", s.idx, s.action, s.expected) for s in case.steps]
            blocked = False
            for phase, idx, text, expected in plan:
                if blocked:
                    steps.append(
                        StepRun(
                            phase=phase,
                            idx=idx,
                            action_text=text,
                            expected_text=expected,
                            parsed=self.parser.parse(text, expected),
                            status=Status.SKIPPED,
                        )  # fmt: skip
                    )
                    continue
                shot = case_dir / f"{phase}-{idx}.png"
                step = self._step(page, phase, idx, text, expected, shot)
                steps.append(step)
                blocked = step.status in {Status.FAILED, Status.NEEDS_REVIEW, Status.ERROR}
        except PlaywrightError as exc:
            error = str(exc).splitlines()[0]
        finally:
            trace = case_dir / "trace.zip"
            case_dir.mkdir(parents=True, exist_ok=True)
            context.tracing.stop(path=trace)
            context.close()

        status = Status.ERROR if error else worst([s.status for s in steps])
        return CaseRun(
            external_id=case.external_id,
            title=case.title,
            status=status,
            steps=steps,
            trace=str(trace.relative_to(self.artifacts_dir)),
            error=error,
            duration_ms=int((time.monotonic() - start) * 1000),
        )

    def run(
        self,
        cases: list[TestCase],
        out_dir: Path,
        on_case: Callable[[CaseRun], None] | None = None,
        headless: bool = True,
    ) -> list[CaseRun]:
        results: list[CaseRun] = []
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=headless)
            try:
                for case in cases:
                    result = self.run_case(browser, case, out_dir)
                    results.append(result)
                    if on_case:
                        on_case(result)
            finally:
                browser.close()
        return results
