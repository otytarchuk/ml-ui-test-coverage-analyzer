"""Run orchestration: load a queued run, execute it, persist each case as it finishes."""

from functools import cache
from typing import TYPE_CHECKING

from tca.db import Repository, session_scope
from tca.db.models import CaseRunRow, Project
from tca.executor.config import ProjectConfig
from tca.executor.grounding import EmbeddingGrounder, FastEmbedEmbedder, Grounder
from tca.executor.memory import SelectorMemory
from tca.executor.parsing import RuleStepParser, StepParser
from tca.executor.runner import CaseRun, Runner
from tca.settings import settings

if TYPE_CHECKING:
    from tca.ml.trace.model import Linker


def make_parser(config: ProjectConfig) -> StepParser:
    """Trained parser when a model is installed (or forced), otherwise the rules baseline."""
    model_dir = settings.parser_model_dir
    has_model = (model_dir / "model.onnx").exists()
    if config.parser == "model" and not has_model:
        raise FileNotFoundError(f"parser model not found in {model_dir}")
    if config.parser != "rules" and has_model:
        from tca.ml.step_parser.model import ModelStepParser

        return ModelStepParser(model_dir, config.pages)
    return RuleStepParser(config.pages)


@cache
def _embedder() -> FastEmbedEmbedder:
    # One embedding model per process; loading it takes a couple of seconds.
    return FastEmbedEmbedder(settings.embedding_model)


@cache
def _grounder(kind: str = "auto") -> Grounder:
    """Trained ranker when installed (or forced), otherwise embedding similarity."""
    model_dir = settings.ranker_model_dir
    has_model = (model_dir / "ranker.txt").exists()
    if kind == "ranker" and not has_model:
        raise FileNotFoundError(f"ranker model not found in {model_dir}")
    if kind != "embedding" and has_model:
        from tca.ml.grounding.model import RankerGrounder

        return RankerGrounder(_embedder(), model_dir)
    return EmbeddingGrounder(_embedder())


@cache
def get_linker() -> "Linker":
    """Trained trace linker when installed, otherwise plain embedding similarity."""
    from tca.ml.trace.model import MODEL_FILE, CosineLinker, LogisticLinker

    if (settings.linker_model_dir / MODEL_FILE).exists():
        return LogisticLinker(_embedder(), settings.linker_model_dir)
    return CosineLinker(_embedder())


def execute_run(run_id: int, headless: bool = True) -> str:
    """Execute run `run_id` synchronously. Returns the final run status."""
    with session_scope() as s:
        repo = Repository(s)
        run = repo.get_run(run_id)
        if run is None:
            raise ValueError(f"run {run_id} not found")
        project = s.get(Project, run.project_id)
        assert project is not None
        config = ProjectConfig.model_validate(project.config or {})
        cases = repo.test_cases(project)
        if run.case_filter:
            wanted = set(run.case_filter)
            cases = [c for c in cases if c.external_id in wanted]
        parser = make_parser(config)
        grounder = _grounder(config.grounder)
        memory = SelectorMemory()
        for label in repo.labels(project):
            memory.add(label.kind, label.target, label.context, label.url_path, label.selector)
        runner = Runner(
            parser,
            grounder,
            config,
            settings.artifacts_dir,
            base_url=run.base_url or None,
            memory=memory,
        )
        run.status = "running"
        run.started_at = repo.now()
        run.parser = parser.name
        run.grounder = grounder.name
        run.threshold = runner.threshold
        run.margin = runner.margin
        run.total_cases = len(cases)
        by_id = {c.external_id: c for c in cases}

    def on_case(result: CaseRun) -> None:
        case = by_id[result.external_id]
        with session_scope() as s:
            repo = Repository(s)
            run = repo.get_run(run_id)
            assert run is not None
            repo.add_case_run(
                run,
                CaseRunRow(
                    external_id=result.external_id,
                    title=result.title,
                    priority=case.priority.value if case.priority else None,
                    severity=case.severity.value if case.severity else None,
                    status=result.status.value,
                    duration_ms=result.duration_ms,
                    trace=result.trace,
                    error=result.error,
                    steps=[st.model_dump(mode="json") for st in result.steps],
                ),
            )

    status, error = "done", ""
    try:
        runner.run(cases, settings.artifacts_dir / f"run-{run_id}", on_case, headless=headless)
    except Exception as exc:  # noqa: BLE001 - record any failure on the run itself
        status, error = "error", f"{type(exc).__name__}: {exc}"
    with session_scope() as s:
        repo = Repository(s)
        run = repo.get_run(run_id)
        assert run is not None
        run.status = status
        run.error = error
        run.finished_at = repo.now()
    return status


@cache
def get_risk_model():
    """Trained priority / severity model, or None (the heuristic is used instead)."""
    from tca.ml.risk.model import META_FILE, RiskModel

    if (settings.risk_model_dir / META_FILE).exists():
        return RiskModel(_embedder(), settings.risk_model_dir)
    return None


@cache
def get_clusterer():
    """Trained failure clusterer when installed, otherwise the error-signature baseline."""
    from tca.ml.failures.model import MODEL_FILE, PairClusterer, SignatureClusterer

    if (settings.failure_model_dir / MODEL_FILE).exists():
        return PairClusterer(_embedder(), settings.failure_model_dir)
    return SignatureClusterer()
