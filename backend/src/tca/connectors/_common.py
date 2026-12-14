import csv
import io
import re
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path

_NUMERIC_PREFIX = re.compile(r"^\s*\d+\s*-\s*")


def read_rows(source: str | Path | bytes) -> Iterator[dict[str, str]]:
    """Yield CSV rows with stripped header names. Accepts a path, raw bytes or CSV text."""
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8-sig")
    elif isinstance(source, bytes):
        text = source.decode("utf-8-sig")
    else:
        text = source
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        yield {(k or "").strip(): (v or "").strip() for k, v in row.items()}


def first(row: dict[str, str], *names: str) -> str:
    """Return the first non-empty value among alternative column names (case-insensitive)."""
    lowered = {k.lower(): v for k, v in row.items()}
    for name in names:
        value = lowered.get(name.lower(), "")
        if value:
            return value
    return ""


def parse_enum[E: StrEnum](enum: type[E], raw: str) -> E | None:
    """Match '4 - Critical', 'critical', 'Critical' etc. to an enum member; None if unknown."""
    value = _NUMERIC_PREFIX.sub("", raw).strip().lower()
    if not value:
        return None
    for member in enum:
        if member.value.lower() == value:
            return member
    return None


def split_refs(raw: str) -> list[str]:
    return [r.strip() for r in re.split(r"[,;\s]+", raw) if r.strip()]
