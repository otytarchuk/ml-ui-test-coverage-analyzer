"""Real browser + real embedding model against the bundled demo site.

Opt-in (slow, needs Chromium and downloads the model once): `uv run pytest -m e2e`.
"""

import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tca.connectors import parse_testrail_csv
from tca.executor.config import ProjectConfig
from tca.executor.grounding import EmbeddingGrounder, FastEmbedEmbedder
from tca.executor.parsing import RuleStepParser
from tca.executor.runner import Runner, Status
from tca.settings import settings

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def demo_url():
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(settings.demo_dir / "site"))
    handler.log_message = lambda *a, **k: None  # type: ignore[method-assign]
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_demo_cases_end_to_end(demo_url, tmp_path):
    base = settings.demo_dir / "testcases"
    cfg = ProjectConfig.load(base / "project.yaml")
    wanted = {"C101": Status.PASSED, "C305": Status.FAILED, "C403": Status.NEEDS_REVIEW}
    cases = [
        c
        for c in parse_testrail_csv(base / "testrail_export.csv").test_cases
        if c.external_id in wanted
    ]
    runner = Runner(
        RuleStepParser(cfg.pages),
        EmbeddingGrounder(FastEmbedEmbedder()),
        cfg,
        tmp_path,
        base_url=demo_url,
    )
    results = {r.external_id: r for r in runner.run(cases, tmp_path / "run")}

    assert {k: r.status for k, r in results.items()} == wanted
    login = results["C101"]
    assert all(s.screenshot for s in login.steps)
    assert (tmp_path / login.trace).exists()
    # The coupon bug: total shown is $58.41 instead of $53.10.
    failed_step = next(s for s in results["C305"].steps if s.status is Status.FAILED)
    assert failed_step.assertions[0].actual == "$58.41"
