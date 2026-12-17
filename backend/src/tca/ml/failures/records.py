"""What went wrong in one case run, in a form that can be compared with other failures.

A record is taken from the first step that did not pass: the action that failed or went to
review, or else the first failed assertion, or the case-level error (browser / network).
"""

import re
from dataclasses import asdict, dataclass

FAILING = ("failed", "error", "needs_review")

_QUOTED = re.compile(r"(['\"]).*?\1")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_URL = re.compile(r"https?://\S+")
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Error template: URLs, quoted strings and numbers replaced, lower-case."""
    t = _URL.sub("<url>", text or "")
    t = _QUOTED.sub("<q>", t)
    t = _NUM.sub("<n>", t)
    return _WS.sub(" ", t).strip().lower()


@dataclass
class FailureRecord:
    run_id: int
    case: str
    title: str
    status: str  # failed | error | needs_review
    section: str = ""
    phase: str = ""  # precondition | step | "" (case-level error)
    step_idx: int = 0
    step_text: str = ""
    expected_text: str = ""
    kind: str = ""  # assertion | action | review | case_error
    detail: str = ""  # assertion type or action type
    target: str = ""
    want: str = ""
    actual: str = ""
    error: str = ""
    screenshot: str = ""

    def summary(self) -> str:
        if self.kind == "assertion":
            if self.detail == "element_text":
                return f"{self.target or 'element'} shows {self.actual or 'nothing'!r}, expected {self.want!r}"
            if self.detail == "page":
                return f"expected page {self.want!r}, got {self.actual!r}"
            if self.detail == "order_first":
                return f"expected {self.want!r} first, {self.actual}"
            return (
                f"text {self.want!r} not shown ({self.actual})"
                if self.actual
                else (f"text {self.want!r} not shown")
            )
        if self.kind in ("action", "review"):
            return f"{self.detail} {self.target!r}: {self.error}" if self.target else self.error
        return self.error

    def error_text(self) -> str:
        """What the embedding of "the error" sees."""
        return f"{self.kind} {self.detail}: {self.summary()}"

    def step(self) -> str:
        return f"{self.step_text}. {self.expected_text}".strip(" .")

    def signature(self) -> str:
        """Classic dedup key: kind + type + target + error template."""
        return "|".join(
            [self.kind, self.detail, self.target.lower().strip(), normalize(self.error_text())]
        )

    def to_json(self) -> dict:
        return asdict(self)


def from_case_run(
    run_id: int,
    case: str,
    title: str,
    status: str,
    error: str,
    steps: list[dict],
    section: str = "",
) -> FailureRecord | None:
    if status not in FAILING:
        return None
    rec = FailureRecord(run_id, case, title, status, section)
    bad = next((s for s in steps if s.get("status") in FAILING), None)
    if bad is None:
        rec.kind, rec.error = "case_error", error or status
        last = next((s for s in reversed(steps) if s.get("status") != "skipped"), None)
        if last:
            rec.phase, rec.step_idx = last.get("phase", ""), int(last.get("idx", 0))
            rec.step_text, rec.expected_text = (
                last.get("action_text", ""),
                last.get("expected_text", ""),
            )
        return rec
    rec.phase, rec.step_idx = bad.get("phase", ""), int(bad.get("idx", 0))
    rec.step_text, rec.expected_text = bad.get("action_text", ""), bad.get("expected_text", "")
    rec.screenshot = bad.get("screenshot", "")
    act = next((a for a in bad.get("actions", []) if a.get("status") != "passed"), None)
    if act is not None:
        a = act.get("action", {})
        rec.kind = "review" if act.get("status") == "needs_review" else "action"
        rec.detail, rec.target = a.get("type", ""), a.get("target", "")
        rec.want, rec.error = a.get("value", ""), act.get("error", "") or act.get("status", "")
        return rec
    asr = next((a for a in bad.get("assertions", []) if a.get("status") in FAILING), None)
    if asr is not None:
        a = asr.get("assertion", {})
        rec.kind, rec.detail = "assertion", a.get("type", "")
        rec.target = a.get("target", "")
        rec.want = a.get("value") or a.get("text", "")
        rec.actual, rec.error = asr.get("actual", ""), asr.get("error", "")
        return rec
    rec.kind, rec.error = "case_error", error or bad.get("status", "")
    return rec
