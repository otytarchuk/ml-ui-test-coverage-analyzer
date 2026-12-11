"""Requirements CSV: columns Key, Title, Description, Priority, Component."""

from pathlib import Path

from tca.connectors._common import first, parse_enum, read_rows
from tca.domain import Priority, Requirement


def parse_requirements_csv(source: str | Path | bytes) -> list[Requirement]:
    requirements: list[Requirement] = []
    for row in read_rows(source):
        key = first(row, "Key", "ID", "Issue key")
        title = first(row, "Title", "Summary")
        if not key or not title:
            continue
        requirements.append(
            Requirement(
                key=key,
                title=title,
                description=first(row, "Description"),
                priority=parse_enum(Priority, first(row, "Priority")),
                component=first(row, "Component", "Components"),
            )
        )
    return requirements
