"""Step parsing: free-text manual step -> structured actions + assertions.

`RuleStepParser` is the **baseline**. It is deliberately simple (regex patterns over common
phrasings) so that a learned parser has a measurable target to beat. Anything it
cannot interpret becomes `UNSUPPORTED` (action) or `UNSUPPORTED` (assertion) instead of a
guess, which the runner turns into `needs_review` / `manual_check`.
"""

import re
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel


class ActionType(StrEnum):
    NAVIGATE = "navigate"
    CLICK = "click"
    FILL = "fill"
    SELECT = "select"
    CHECK = "check"
    UNCHECK = "uncheck"
    RELOAD = "reload"
    OBSERVE = "observe"  # "Look at the cart counter" - nothing to do, only assertions
    UNSUPPORTED = "unsupported"


class AssertionType(StrEnum):
    TEXT_VISIBLE = "text_visible"  # text is on the page
    ELEMENT_TEXT = "element_text"  # a specific element shows / contains a value
    PAGE = "page"  # a page/form is displayed (heading or URL)
    ORDER_FIRST = "order_first"  # an item comes first in its list
    UNSUPPORTED = "unsupported"


# Fill value meaning "use the project's test data for this field".
VALID_DATA = "<valid>"


class Action(BaseModel):
    type: ActionType
    target: str = ""
    value: str = ""
    context: str = ""  # disambiguates repeated elements: "Add to cart" *for Coffee Mug*
    url: str = ""
    raw: str = ""


class Assertion(BaseModel):
    type: AssertionType
    text: str = ""
    exact: bool = False  # quoted text must match as a substring; otherwise token match
    target: str = ""
    value: str = ""
    raw: str = ""


class ParsedStep(BaseModel):
    actions: list[Action]
    assertions: list[Assertion]
    parser: str


class StepParser(Protocol):
    name: str

    def parse(self, action: str, expected: str = "") -> ParsedStep: ...


# --------------------------------------------------------------------------------- helpers

_URL = re.compile(r"https?://\S+")
_QUOTED = re.compile(r"'([^']+)'|\"([^\"]+)\"")
_VERBS = (
    r"click|press|hit|tap|type|enter|input|fill|select|choose|pick|check|tick|uncheck|leave|"
    r"accept|place|submit|open|go|navigate|save|apply|clear|set|change|replace|search|"
    r"proceed|look|verify|add|remove"
)
_SPLIT_BEFORE_VERB = re.compile(rf"\s*(?:,\s*then|,?\s+and(?:\s+then)?)\s+(?=(?:{_VERBS})\b)", re.I)
_SPLIT_BEFORE_QUOTE = re.compile(r"\s+and\s+(?=['\"])", re.I)
_GENERIC_NOUNS = re.compile(
    r"\b(?:field|input|box|textbox|text box|checkbox|dropdown|drop-down|list|button|link|option|"
    r"control|element)s?\b",
    re.I,
)
_LOCATION = re.compile(
    r"\s+(?:in|on|at) the (?:top ?bar|header|footer|sidebar|page|menu)\b.*$", re.I
)
_VAGUE = re.compile(r"\b(?:fields|all|valid data|valid values|appropriate|required data)\b", re.I)
_STOP = {
    "a", "an", "the", "is", "are", "be", "was", "of", "to", "and", "or", "with", "in", "on",
    "for", "it", "its", "this", "that", "still", "now", "message", "error", "saying",
    "displayed", "shown", "visible", "appears", "appear", "listed", "opens", "shows",
}  # fmt: skip


def _unquote(text: str) -> str:
    text = text.strip().rstrip(".").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    return text


def _clean_target(text: str) -> str:
    text = _unquote(text)
    text = _LOCATION.sub("", text)
    text = re.sub(r"\s+with\b.*$", "", text, flags=re.I)  # "Place order with all fields empty"
    text = re.sub(r"^(?:on\s+)?(?:the|a|an)\s+", "", text, flags=re.I)
    quoted = _QUOTED.search(text)
    if quoted:
        return quoted.group(1) or quoted.group(2)
    text = _GENERIC_NOUNS.sub("", text)
    return re.sub(r"\s{2,}", " ", text).strip(" ,.")


def content_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9$.+]+", text.lower()) if t not in _STOP]


# --------------------------------------------------------------------------------- patterns

V = r"(?P<v>'[^']*'|\"[^\"]*\"|.+?)"
T = r"(?P<t>.+?)"

_ACTION_PATTERNS: list[tuple[re.Pattern[str], ActionType]] = [
    (re.compile(r"^(?:reload|refresh)(?: the page)?$", re.I), ActionType.RELOAD),
    (re.compile(rf"^leave {T} unchecked$", re.I), ActionType.UNCHECK),
    (re.compile(rf"^(?:uncheck|untick|clear the checkbox) {T}$", re.I), ActionType.UNCHECK),
    (re.compile(rf"^(?:tick|accept) {T}$", re.I), ActionType.CHECK),
    (re.compile(r"^check (?P<t>.*\b(?:checkbox|box|terms|agree)\b.*)$", re.I), ActionType.CHECK),
    (re.compile(rf"^search(?: for)? {V}$", re.I), ActionType.FILL),
    (re.compile(rf"^clear {T}$", re.I), ActionType.FILL),
    (
        re.compile(rf"^(?:type|enter|input|write|put) {V} (?:in|into|inside|as|for) {T}$", re.I),
        ActionType.FILL,
    ),
    (re.compile(rf"^(?:type|enter|input|write) {V}$", re.I), ActionType.FILL),
    (
        re.compile(
            rf"^(?:fill(?: in| out)?|populate|complete|set|change|update|replace) {T} "
            rf"(?:with|to) {V}$",
            re.I,
        ),
        ActionType.FILL,
    ),
    (
        re.compile(rf"^(?:select|choose|pick) {V} (?:from|in|on|as) {T}$", re.I),
        ActionType.SELECT,
    ),
    (
        re.compile(r"^add (?P<ctx>.+?) to (?:the )?(?:shopping )?cart(?: again)?$", re.I),
        ActionType.CLICK,
    ),
    (
        re.compile(rf"^(?:click|press|hit|tap)(?: on)? {T} (?:for|of|next to) (?P<ctx>.+)$", re.I),
        ActionType.CLICK,
    ),
    (
        re.compile(rf"^(?:open|go to|navigate to|visit|proceed to|load) {T}$", re.I),
        ActionType.NAVIGATE,
    ),
    (
        re.compile(rf"^(?:click|press|hit|tap|choose|select|pick)(?: on)? {T}$", re.I),
        ActionType.CLICK,
    ),
    (
        re.compile(r"^(?P<verb>save|submit|apply|confirm|place) (?P<t>.+)$", re.I),
        ActionType.CLICK,
    ),
    (
        re.compile(r"^(?:look at|check|verify|observe|see|view|inspect|wait for)\b.*$", re.I),
        ActionType.OBSERVE,
    ),
]

_PAGE = re.compile(
    r"^(?:user is )?(?:redirected (?:back )?to )?(?:the )?(?P<p>[\w ]+?) (?:page|form|screen)"
    r"(?: is| opens| appears| loads|$)",
    re.I,
)
_REDIRECT = re.compile(
    r"redirected (?:back )?to (?:the )?(?P<p>[\w ]+?) (?:page|form|screen)", re.I
)
_ELEMENT_VALUE = re.compile(
    r"^(?P<t>[\w$ -]+?) (?:still )?(?:shows|is|equals|displays|contains|reads|=) "
    r"(?P<v>[+$]?\d[\d.,\s]*)$",
    re.I,
)
_TEXT_VERB = re.compile(
    r"^(?P<x>.+?)\s+(?:is|are)?\s*(?:still\s+)?(?:displayed|shown|visible|listed|appears?|"
    r"opens|is present)\b.*$",
    re.I,
)
_ORDERING = re.compile(r"\b(?:first|last|second|third|before|after|sorted|order of)\b", re.I)


class RuleStepParser:
    """Baseline: regex patterns over common manual-test phrasings."""

    name = "rules-v1"

    def __init__(self, pages: dict[str, str] | None = None) -> None:
        # Known page names -> URL path/hash, from the project config ("cart" -> "#/cart").
        self.pages = {k.lower(): v for k, v in (pages or {}).items()}

    # ---------------------------------------------------------------- actions
    def _clauses(self, text: str) -> list[str]:
        text = re.sub(r"\s+without\b.*$", "", text.strip().rstrip("."), flags=re.I)
        text = re.sub(r"^(?:then|now)\s+", "", text, flags=re.I)
        parts = _SPLIT_BEFORE_VERB.split(text)
        clauses: list[str] = []
        for part in parts:
            sub = _SPLIT_BEFORE_QUOTE.split(part)
            verb = sub[0].split(" ", 1)[0]
            clauses.append(sub[0])
            clauses.extend(f"{verb} {s}" for s in sub[1:])  # "Type 'a' in X and 'b' in Y"
        return [c.strip() for c in clauses if c.strip()]

    def _page_url(self, target: str) -> str:
        key = target.lower().strip()
        key = re.sub(r"\s+(?:from|with)\b.*$", "", key)
        key = re.sub(r"^(?:the|my)\s+", "", key)
        key = re.sub(r"\s+(?:page|screen|icon)$", "", key)
        for name in (key, f"my {key}"):
            if name in self.pages:
                return self.pages[name]
        return ""

    def _clause(self, clause: str, previous: Action | None) -> Action:
        url = _URL.search(clause)
        if url and re.match(r"^(?:open|go|navigate|visit|load)\b", clause, re.I):
            return Action(type=ActionType.NAVIGATE, url=url.group(0).rstrip(".,"), raw=clause)

        for pattern, kind in _ACTION_PATTERNS:
            m = pattern.match(clause)
            if not m:
                continue
            groups = m.groupdict()
            target = _clean_target(groups.get("t") or "")
            value = _unquote(groups.get("v") or "")
            context = _unquote(groups.get("ctx") or "")

            if kind is ActionType.NAVIGATE:
                page = self._page_url(groups.get("t") or "")
                if page:
                    return Action(type=kind, url=page, target=target, raw=clause)
                kind = ActionType.CLICK  # "Open My account" -> click a link/button
            if kind is ActionType.FILL:
                if clause.lower().startswith("search"):
                    target = "search"
                elif clause.lower().startswith("clear"):
                    value = ""
                if not target and previous is not None:  # "Clear X and type 'y'"
                    target = previous.target
                if _VAGUE.search(target) or _VAGUE.search(value) or not target:
                    return Action(type=ActionType.UNSUPPORTED, raw=clause)
            if kind is ActionType.CLICK and "ctx" in groups and pattern.pattern.startswith("^add"):
                target = "Add to cart"
            if kind is ActionType.CLICK and groups.get("verb"):
                target = f"{groups['verb']} {target}"
            if kind is ActionType.OBSERVE:
                return Action(type=kind, raw=clause)
            return Action(type=kind, target=target, value=value, context=context, raw=clause)

        return Action(type=ActionType.UNSUPPORTED, raw=clause)

    # ---------------------------------------------------------------- assertions
    def _assertions(self, expected: str) -> list[Assertion]:
        text = expected.strip().rstrip(".")
        if not text:
            return []
        quoted = [a or b for a, b in _QUOTED.findall(text)]
        if quoted:
            return [
                Assertion(type=AssertionType.TEXT_VISIBLE, text=q, exact=True, raw=expected)
                for q in quoted
            ]
        if _ORDERING.search(text):
            return [Assertion(type=AssertionType.UNSUPPORTED, raw=expected)]

        m = _REDIRECT.search(text) or _PAGE.match(text)
        if m:
            return [Assertion(type=AssertionType.PAGE, text=m.group("p").strip(), raw=expected)]

        m = _ELEMENT_VALUE.match(text)
        if m:
            return [
                Assertion(
                    type=AssertionType.ELEMENT_TEXT,
                    target=_clean_target(m.group("t")),
                    value=m.group("v").strip(),
                    raw=expected,
                )
            ]

        m = _TEXT_VERB.match(text)
        phrase = m.group("x") if m else text
        phrase = re.sub(r"^(?:only|an?|the)\s+", "", phrase, flags=re.I)
        phrase = re.sub(r"\s+(?:message|error|text|notification)$", "", phrase, flags=re.I)
        phrase = re.sub(r"^(?:an? )?(?:error|message)(?: saying| that)?\s+", "", phrase, flags=re.I)
        items = re.split(r"\s+and\s+", phrase) if m else [phrase]
        return [
            Assertion(type=AssertionType.TEXT_VISIBLE, text=i.strip(), raw=expected)
            for i in items
            if content_tokens(i)
        ] or [Assertion(type=AssertionType.UNSUPPORTED, raw=expected)]

    # ---------------------------------------------------------------- public
    def parse(self, action: str, expected: str = "") -> ParsedStep:
        actions: list[Action] = []
        for clause in self._clauses(action):
            actions.append(self._clause(clause, actions[-1] if actions else None))
        return ParsedStep(actions=actions, assertions=self._assertions(expected), parser=self.name)
