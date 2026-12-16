"""Selector memory: steps a reviewer has resolved run without guessing next time."""

from urllib.parse import urlsplit


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def url_key(url: str) -> str:
    """Path plus hash route, without origin or query: the same page on any environment."""
    parts = urlsplit(url)
    return parts.path + (f"#{parts.fragment}" if parts.fragment else "")


Key = tuple[str, str, str, str]


def memory_key(kind: str, target: str, context: str, url: str) -> Key:
    return (str(kind), norm(target), norm(context), url_key(url))


class SelectorMemory:
    def __init__(self, entries: dict[Key, str] | None = None) -> None:
        self.entries = dict(entries or {})

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, kind: str, target: str, context: str, url_path: str, selector: str) -> None:
        self.entries[(str(kind), norm(target), norm(context), url_path)] = selector

    def lookup(self, kind: str, target: str, context: str, url: str) -> str | None:
        return self.entries.get(memory_key(kind, target, context, url))
