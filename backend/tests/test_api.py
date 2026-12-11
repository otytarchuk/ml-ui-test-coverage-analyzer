import pytest
from fastapi.testclient import TestClient

from tca.settings import settings


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from tca.db import session as db_session

    monkeypatch.setattr(settings, "database_url", f"sqlite:///{tmp_path}/test.db")
    db_session.get_engine.cache_clear()
    from tca.api.main import app

    with TestClient(app) as c:
        yield c
    db_session.get_engine.cache_clear()


def _upload(client, kind: str, path):
    with path.open("rb") as f:
        return client.post(f"/api/projects/demo/import/{kind}", files={"file": (path.name, f)})


def test_import_and_coverage_roundtrip(client):
    base = settings.demo_dir / "testcases"
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/projects/demo/coverage").status_code == 404

    r = _upload(client, "requirements", base / "requirements.csv")
    assert r.json()["imported"] == 15
    r = _upload(client, "testcases", base / "testrail_export.csv")
    assert r.json() == {"imported": 31, "warnings": []}

    # Re-import is an upsert, not a duplicate.
    _upload(client, "testcases", base / "testrail_export.csv")
    assert len(client.get("/api/projects/demo/testcases").json()) == 31

    s = client.get("/api/projects/demo/coverage").json()
    assert s["total_requirements"] == 15
    assert s["covered_requirements"] == 13
    assert s["uncovered_requirements"] == ["REQ-14", "REQ-15"]
    assert s["orphan_refs"] == ["REQ-99"]
    assert s["unlinked_test_cases"] == ["C307"]

    reqs = client.get("/api/projects/demo/requirements").json()
    assert next(r for r in reqs if r["key"] == "REQ-1")["test_ids"] == ["C101", "C107"]
    assert client.get("/api/projects").json() == ["demo"]
