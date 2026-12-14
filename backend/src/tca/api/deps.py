from collections.abc import Iterator

from fastapi import HTTPException

from tca.db import Repository, session_scope
from tca.db.models import Project


def get_repo() -> Iterator[Repository]:
    with session_scope() as session:
        yield Repository(session)


def require_project(repo: Repository, name: str) -> Project:
    project = repo.get_project(name)
    if project is None:
        raise HTTPException(status_code=404, detail=f"project {name!r} not found")
    return project
