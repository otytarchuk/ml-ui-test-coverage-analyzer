"""Turn tagged character spans into structured actions / assertions."""

import re

from tca.executor.parsing import (
    VALID_DATA,
    Action,
    ActionType,
    Assertion,
    AssertionType,
    RuleStepParser,
)

Span = tuple[int, int, str]  # (start, end, entity) over the original text

# Verbs that only mean "activate"; any other click verb is part of the label ("Save profile").
PURE_CLICK = {"click", "press", "hit", "tap", "push", "select", "choose", "pick", "user", "the"}
CLEAR_VERBS = {"clear", "empty", "delete", "erase"}
SEARCH_VERBS = {"search", "look"}
GROUP_WORDS = {"fields", "form", "details", "section", "information"}
FILLER = {
    "please", "now", "then", "first", "next", "and", "the", "in", "on", "a", "an", "box",
    "field", "finally", "also", "after", "that", "to", "of", "with",
}  # fmt: skip

_ARTICLES = re.compile(r"\b(?:the|a|an)\s+", re.I)
_WS = re.compile(r"\s+")


def _clean(text: str) -> str:
    text = text.strip().strip("'\"").strip()
    text = _ARTICLES.sub("", text)
    return _WS.sub(" ", text).strip(" ,.")


def _quoted(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    return before in "'\"" and after in "'\"" and before != ""


_QUOTE_RE = re.compile(r"""(?<![\w'"])(['"])(.+?)\1(?![\w'"])""")
_STOP_LEFT = " \t('\""
_STOP_RIGHT = " \t,;)'\""


def tidy_spans(text: str, spans: list[Span], kind: str) -> list[Span]:
    """Snap model spans to whole words and keep quoted phrases in one piece.

    The tagger works on word pieces, so a span can stop mid-word ("wrong_" for
    "wrong_pass"); quotes are explicit boundaries written by the test author.
    """
    snapped = []
    for s, e, ent in spans:
        while s > 0 and text[s - 1] not in _STOP_LEFT:
            s -= 1
        while e < len(text) and text[e] not in _STOP_RIGHT:
            e += 1
        snapped.append((s, e, ent))
    snapped.sort()
    merged: list[list] = []
    for s, e, ent in snapped:
        if merged and merged[-1][2] == ent and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        elif merged and s < merged[-1][1]:  # overlap with another entity: keep the first
            continue
        else:
            merged.append([s, e, ent])
    out = [tuple(m) for m in merged]

    if kind == "action":
        # "Remove Coffee Mug button" tagged TARGET/CONTEXT/TARGET is one label: join a target
        # with target/context words that follow it directly.
        joined: list[list] = []
        for s_, e_, ent in out:
            prev = joined[-1] if joined else None
            if (
                prev
                and prev[2] == "TARGET"
                and ent in ("TARGET", "CONTEXT")
                and text[prev[1] : s_].strip() == ""
            ):
                prev[1] = e_
            else:
                joined.append([s_, e_, ent])
        out = [tuple(j) for j in joined]

    for m in _QUOTE_RE.finditer(text):
        qs, qe = m.start(2), m.end(2)
        inside = [sp for sp in out if sp[0] < qe and sp[1] > qs]
        if kind == "expected":
            entity = "TEXT"
        elif inside:
            entity = inside[0][2]
        else:
            continue
        if entity.startswith("ACT_"):
            entity = "VALUE"  # a quoted phrase is never the verb
        out = [sp for sp in out if sp not in inside] + [(qs, qe, entity)]
    return sorted(out)  # type: ignore[return-value]


class SpanDecoder:
    def __init__(self, pages: dict[str, str] | None = None) -> None:
        self._pages = RuleStepParser(pages)  # reuse its page-name lookup

    # ------------------------------------------------------------------ actions
    def actions(self, text: str, spans: list[Span]) -> list[Action]:
        spans = sorted(spans)
        acts = [s for s in spans if s[2].startswith("ACT_")]
        if not acts:
            return [Action(type=ActionType.UNSUPPORTED, raw=text)] if text.strip() else []

        out: list[Action] = []
        # Untagged words before the first verb ("Scroll down and click X") are an action
        # the model could not map to anything.
        lead = text[: acts[0][0]]
        for s, e, _ in spans:
            if e <= acts[0][0]:
                lead = lead[:s] + " " * (e - s) + lead[e:]
        words = [w for w in re.findall(r"[a-z]+", lead.lower()) if w not in FILLER]
        if len(words) >= 2:
            out.append(Action(type=ActionType.UNSUPPORTED, raw=lead.strip()))

        previous_targets: list[str] = []
        for i, (vs, ve, label) in enumerate(acts):
            seg_end = acts[i + 1][0] if i + 1 < len(acts) else len(text)
            seg_start = 0 if i == 0 else vs
            seg = [s for s in spans if seg_start <= s[0] < seg_end and not s[2].startswith("ACT_")]
            kind = ActionType(label.removeprefix("ACT_").lower())
            verb = text[vs:ve]
            new = self._segment(
                kind, verb, text, seg, previous_targets, raw=text[seg_start:seg_end].strip()
            )
            out.extend(new)
            previous_targets = [a.target for a in new if a.target] or previous_targets
        return out

    def _segment(
        self,
        kind: ActionType,
        verb: str,
        text: str,
        seg: list[Span],
        previous_targets: list[str],
        raw: str,
    ) -> list[Action]:
        def of(entity: str) -> list[Span]:
            return [s for s in seg if s[2] == entity]

        targets, values = of("TARGET"), of("VALUE")
        data = bool(of("DATA"))
        context = _clean(text[of("CONTEXT")[0][0] : of("CONTEXT")[0][1]]) if of("CONTEXT") else ""
        urls = of("URL")
        verb_word = verb.split()[0].lower() if verb.split() else ""

        if kind is ActionType.RELOAD:
            return [Action(type=kind, raw=raw)]
        if kind is ActionType.OBSERVE:
            return [Action(type=kind, raw=raw)]
        if kind is ActionType.NAVIGATE:
            if urls:
                return [Action(type=kind, url=text[urls[0][0] : urls[0][1]].rstrip(".,"), raw=raw)]
            if targets:
                name = _clean(text[targets[0][0] : targets[0][1]])
                url = self._pages._page_url(name)
                if url:
                    return [Action(type=kind, url=url, target=name, raw=raw)]
                return [Action(type=ActionType.CLICK, target=name, raw=raw)]
            return [Action(type=ActionType.UNSUPPORTED, raw=raw)]

        names = [_clean(text[s:e]) for s, e, _ in targets]
        if kind in (ActionType.CLICK, ActionType.CHECK, ActionType.UNCHECK):
            if not names:
                return [Action(type=ActionType.UNSUPPORTED, raw=raw)]
            if kind is ActionType.CLICK and verb_word not in PURE_CLICK:
                names = [_clean(f"{verb} {n}") for n in names]
            return [Action(type=kind, target=n, context=context, raw=raw) for n in names]

        # FILL / SELECT: pair each value with the nearest target.
        def gap(v: Span, t: Span) -> int:
            return v[0] - t[1] if v[0] >= t[1] else t[0] - v[1]

        def value_text(v: Span) -> str:
            return text[v[0] : v[1]] if _quoted(text, v[0], v[1]) else _clean(text[v[0] : v[1]])

        pairs: dict[int, str] = {}
        used: set[int] = set()
        for _, vi, ti in sorted(
            (gap(v, t), vi, ti) for vi, v in enumerate(values) for ti, t in enumerate(targets)
        ):
            if vi in used or ti in pairs:
                continue
            pairs[ti] = value_text(values[vi])
            used.add(vi)
        free_values = [v for vi, v in enumerate(values) if vi not in used]

        if not names:
            if verb_word in SEARCH_VERBS and values:
                return [
                    Action(
                        type=ActionType.FILL,
                        target="search",
                        value=value_text(values[0]).strip("'\""),
                        raw=raw,
                    )
                ]
            if previous_targets and values:  # "Clear X and type 'y'"
                return [
                    Action(
                        type=kind,
                        target=previous_targets[-1],
                        value=value_text(values[0]).strip("'\""),
                        raw=raw,
                    )
                ]
            return [Action(type=ActionType.UNSUPPORTED, raw=raw)]

        out = []
        for ti, name in enumerate(names):
            if ti in pairs:
                value = pairs[ti]
            elif data:
                value = VALID_DATA
            elif verb_word in CLEAR_VERBS:
                value = ""
            elif kind is ActionType.FILL and (
                set(name.lower().split()) & GROUP_WORDS
                or re.search(r"\b(?:all|every)\b", raw, re.I)
            ):
                value = VALID_DATA  # "Fill all address fields" - a group with no value given
            elif kind is ActionType.FILL and free_values:
                value = value_text(free_values[0])
            elif kind is ActionType.FILL:
                value = ""
            else:
                return [Action(type=ActionType.UNSUPPORTED, raw=raw)]
            out.append(Action(type=kind, target=name, value=value.strip("'\""), raw=raw))
        return out

    # ------------------------------------------------------------------ assertions
    def assertions(self, text: str, spans: list[Span]) -> list[Assertion]:
        out: list[Assertion] = []
        spans = sorted(spans)
        targets = [s for s in spans if s[2] == "ETARGET"]
        values = [s for s in spans if s[2] == "EVALUE"]
        for s, e, label in spans:
            chunk = text[s:e]
            if label == "TEXT":
                exact = _quoted(text, s, e)
                out.append(
                    Assertion(
                        type=AssertionType.TEXT_VISIBLE,
                        text=chunk.strip() if exact else _clean(chunk),
                        exact=exact,
                        raw=text,
                    )
                )
            elif label == "PAGE":
                out.append(Assertion(type=AssertionType.PAGE, text=_clean(chunk), raw=text))
            elif label == "FIRST":
                out.append(Assertion(type=AssertionType.ORDER_FIRST, text=_clean(chunk), raw=text))
        for t, v in zip(targets, values, strict=False):
            out.append(
                Assertion(
                    type=AssertionType.ELEMENT_TEXT,
                    target=_clean(text[t[0] : t[1]]),
                    value=text[v[0] : v[1]].strip(),
                    raw=text,
                )
            )
        if not out and text.strip():
            out.append(Assertion(type=AssertionType.UNSUPPORTED, raw=text))
        return out
