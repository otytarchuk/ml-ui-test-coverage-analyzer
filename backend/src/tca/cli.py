"""`tca` command line: database setup, imports, runs and evaluation."""

import argparse
from pathlib import Path

from tca.connectors import parse_requirements_csv, parse_testrail_csv
from tca.core import compute_coverage
from tca.core.run_metrics import CaseOutcome, summarize
from tca.db import Repository, init_db, session_scope
from tca.executor.config import ProjectConfig
from tca.settings import settings

DEMO_PROJECT = "demo-shop"


def _import(
    project: str,
    testcases: Path | None,
    requirements: Path | None,
    config: ProjectConfig | None = None,
) -> None:
    init_db()
    with session_scope() as session:
        repo = Repository(session)
        proj = repo.get_or_create_project(project)
        if config is not None:
            repo.set_project_config(proj, config.model_dump())
            print(f"config:       base_url={config.base_url} run_base_url={config.run_base_url}")
        if requirements:
            n = repo.upsert_requirements(proj, parse_requirements_csv(requirements))
            print(f"requirements: {n} imported")
        if testcases:
            result = parse_testrail_csv(testcases)
            n = repo.upsert_test_cases(proj, result.test_cases)
            print(f"test cases:   {n} imported")
            for w in result.warnings:
                print(f"  warning: {w}")
        summary = compute_coverage(repo.requirements(proj), repo.test_cases(proj))
        print(
            f"coverage:     {summary.covered_requirements}/{summary.total_requirements} "
            f"requirements ({summary.requirement_coverage:.0%}), "
            f"weighted {summary.weighted_requirement_coverage:.0%}"
        )


def _run(project: str, base_url: str | None, cases: list[str] | None, headed: bool) -> int:
    from tca.execution import execute_run

    init_db()
    with session_scope() as session:
        repo = Repository(session)
        proj = repo.get_project(project)
        if proj is None:
            raise SystemExit(f"project {project!r} not found")
        config = ProjectConfig.model_validate(proj.config or {})
        url = base_url or config.run_base_url or config.base_url
        run_id = repo.create_run(proj, url, cases).id
    print(f"run {run_id}: executing against {url} ...")
    status = execute_run(run_id, headless=not headed)

    with session_scope() as session:
        repo = Repository(session)
        run = repo.get_run(run_id)
        assert run is not None
        for c in run.cases:
            print(f"  {c.external_id:<8} {c.status}")
        total = len(repo.test_cases(repo.get_project(project)))  # type: ignore[arg-type]
        s = summarize(
            [
                CaseOutcome(external_id=c.external_id, status=c.status, steps=c.steps)
                for c in run.cases
            ],
            total,
        )
    print(f"run {run_id} {status}: {s.cases_by_status}")
    print(
        f"pass rate {s.pass_rate}, decided {s.decided_rate:.0%}, "
        f"automatability {s.automatability:.0%} of {s.steps_total} steps"
    )
    return run_id


def _eval(run_id: int, expected_path: Path) -> None:
    from tca.evaluation import evaluate, load_expected

    with session_scope() as session:
        run = Repository(session).get_run(run_id)
        if run is None:
            raise SystemExit(f"run {run_id} not found")
        statuses = {c.external_id: c.status for c in run.cases}
        parser, grounder = run.parser, run.grounder
    report = evaluate(statuses, load_expected(expected_path))
    print(f"run {run_id}  parser={parser}  grounder={grounder}")
    for key, value in report.model_dump(exclude={"details"}).items():
        print(f"  {key:<22} {value}")
    for case, want, got in report.details:
        print(f"  {case:<8} expected {want:<5} got {got}")


def _eval_parsers(which: str, gold: list[Path], show_errors: bool) -> None:
    from tca.execution import make_parser
    from tca.executor.parsing import RuleStepParser
    from tca.ml.step_parser.evaluate import score

    cfg = ProjectConfig.load(settings.demo_dir / "testcases" / "project.yaml")
    parsers = []
    if which in ("rules", "both"):
        parsers.append(RuleStepParser(cfg.pages))
    if which in ("model", "both"):
        parsers.append(make_parser(cfg.model_copy(update={"parser": "model"})))
    cols = ["exact_match", "action_exact", "expected_exact", "action_f1", "type_accuracy"]
    print(f"{'gold':<26} {'parser':<36} " + " ".join(f"{c:>14}" for c in cols))
    for path in gold:
        for parser in parsers:
            s = score(parser, path)
            row = " ".join(f"{getattr(s, c):>14.1%}" for c in cols)
            print(f"{path.name:<26} {s.parser:<36} {row}")
            if show_errors:
                for e in s.errors:
                    print(f"    {e['id']:<8} {e['text'][:70]}")
                    print(f"             gold {e['gold']}")
                    print(f"             pred {e['pred']}")


EVAL_DIR = settings.demo_dir.parent / "eval"
SYNTH_DATA = settings.ranker_model_dir.parent.parent / "grounding" / "synth.jsonl"


def _label_rows(project: str) -> list[dict]:
    """Reviewed answers from the review queue, as ranker training rows."""
    init_db()
    with session_scope() as session:
        repo = Repository(session)
        proj = repo.get_project(project)
        if proj is None:
            return []
        return [
            {
                "page": f"label-{lb.id}",
                "kind": lb.kind,
                "target": lb.target,
                "context": lb.context,
                "value": "",
                "gold": lb.gold_tca_id,
                "candidates": lb.candidates,
            }
            for lb in repo.labels(proj)
        ]


def _train_ranker(data: Path, pages: int, include_labels: str | None, out: Path) -> None:
    from tca.execution import _embedder
    from tca.executor.grounding import EmbeddingGrounder
    from tca.ml.grounding.synth import collect, iter_rows
    from tca.ml.grounding.train import train

    if not data.exists():
        print(f"rendering {pages} synthetic pages -> {data}")
        print(f"  {collect(pages, data, seed=7)} decisions")
    rows = list(iter_rows(data))
    extra = _label_rows(include_labels) if include_labels else []
    if include_labels:
        print(f"reviewed answers from {include_labels!r}: {len(extra)}")
    meta = train(rows, out, EmbeddingGrounder(_embedder()), extra_rows=extra)
    top = list(meta["importance_gain"].items())[:8]
    print(f"saved to {out} ({meta['train_seconds']}s, {meta['train_groups']} train groups)")
    print("top features: " + ", ".join(f"{k} {v:.0f}" for k, v in top))


def _eval_grounders(data: Path, gold: list[Path], show_errors: bool) -> None:
    from tca.execution import _embedder
    from tca.executor.grounding import EmbeddingGrounder
    from tca.ml.grounding.evaluate import score
    from tca.ml.grounding.synth import iter_rows
    from tca.ml.grounding.train import split_by_page

    grounders: list = [EmbeddingGrounder(_embedder())]
    if (settings.ranker_model_dir / "ranker.txt").exists():
        from tca.ml.grounding.model import RankerGrounder

        grounders.append(RankerGrounder(_embedder(), settings.ranker_model_dir))
    sets = [(p.name, list(iter_rows(p))) for p in gold]
    if data.exists():
        sets.insert(0, ("synthetic test pages", split_by_page(list(iter_rows(data)))[2]))
    cols = ["top1", "acted_right", "acted_wrong", "abstained"]
    print(f"{'set':<24} {'grounder':<58} {'n':>5} " + " ".join(f"{c:>12}" for c in cols))
    for name, rows in sets:
        for g in grounders:
            s = score(g, rows, g.threshold, g.margin)
            row = " ".join(f"{getattr(s, c):>12.1%}" for c in cols)
            print(f"{name:<24} {s.grounder[:58]:<58} {s.n:>5} {row}")
            if show_errors and not name.startswith("synthetic"):
                for e in s.errors:
                    print(
                        f"    {e['id']}: {e['query']} conf {e['confidence']} margin {e['margin']}"
                    )
                    print(f"        gold {e['gold']}\n        got  {e['got']}")


LINKER_DATA = settings.linker_model_dir.parent.parent / "trace" / "synth.jsonl"


def _demo_trace_project():
    from tca.ml.trace.synth import from_refs

    base = settings.demo_dir / "testcases"
    return from_refs(
        "demo refs",
        parse_requirements_csv(base / "requirements.csv"),
        parse_testrail_csv(base / "testrail_export.csv").test_cases,
    )


def _synth_trace_projects(data: Path, per_domain: int):
    from tca.ml.trace.synth import generate, load, save

    if not data.exists():
        print(f"generating {per_domain} projects per domain -> {data}")
        save(list(generate(per_domain, seed=1)), data)
    return load(data)


def _train_linker(data: Path, per_domain: int, out: Path) -> None:
    from tca.execution import _embedder
    from tca.ml.trace.train import train

    meta = train(_synth_trace_projects(data, per_domain), out, _embedder())
    weights = sorted(zip(meta["features"], meta["coef"], strict=True), key=lambda kv: -abs(kv[1]))
    print(
        f"saved to {out} ({meta['train_seconds']}s, {meta['train_projects']} projects, "
        f"{meta['train_pairs']} pairs); thresholds {meta['threshold']} / {meta['extra_threshold']}"
    )
    print("largest weights: " + ", ".join(f"{k} {v:+.2f}" for k, v in weights[:6]))


def _eval_linkers(data: Path, show_errors: bool) -> None:
    import json

    from tca.execution import _embedder
    from tca.ml.trace.evaluate import evaluate
    from tca.ml.trace.model import MODEL_FILE, CosineLinker, LogisticLinker
    from tca.ml.trace.train import split_by_domain

    model_file = settings.linker_model_dir / MODEL_FILE
    base = {}
    linkers: list = []
    if model_file.exists():
        base = json.loads(model_file.read_text())["cosine_baseline"]
        linkers.append(LogisticLinker(_embedder(), settings.linker_model_dir))
    linkers.insert(0, CosineLinker(_embedder(), **base))
    sets = [("demo refs", [_demo_trace_project()])]
    if data.exists():
        sets.insert(
            0, ("synthetic test domains", split_by_domain(_synth_trace_projects(data, 0))[2])
        )
    cols = ["precision", "recall", "f1", "r_at_1", "r_at_3"]
    print(f"{'set':<24} {'linker':<46} {'links':>6} " + " ".join(f"{c:>9}" for c in cols))
    for name, projects in sets:
        for lk in linkers:
            s = evaluate(lk, projects)
            row = " ".join(f"{getattr(s, c):>9.1%}" for c in cols)
            print(f"{name:<24} {s.linker[:46]:<46} {s.gold_links:>6} {row}")
            if show_errors and name == "demo refs":
                for e in s.errors:
                    print(
                        f"    {e['case']}: gold {e['gold']} extra {e['extra']} missed {e['missed']}"
                    )
                    print(f"        top {e['top']}")


RISK_DATA = settings.risk_model_dir.parent.parent / "risk" / "synth.jsonl"


def _demo_risk_project():
    from tca.ml.risk.synth import from_tms

    base = settings.demo_dir / "testcases"
    return from_tms(
        "demo TMS",
        parse_requirements_csv(base / "requirements.csv"),
        parse_testrail_csv(base / "testrail_export.csv").test_cases,
    )


def _synth_risk_projects(data: Path, per_domain: int):
    from tca.ml.risk.synth import generate, load, save

    if not data.exists():
        print(f"generating {per_domain} suites per domain -> {data}")
        save(list(generate(per_domain, seed=3)), data)
    return load(data)


def _train_risk(data: Path, per_domain: int, out: Path) -> None:
    from tca.execution import _embedder
    from tca.ml.risk.train import train

    meta = train(_synth_risk_projects(data, per_domain), out, _embedder())
    print(
        f"saved to {out} ({meta['train_seconds']}s, {meta['train_projects']} suites, "
        f"{meta['train_cases']} cases); trees {meta['trees']}; "
        f"suspicious below {meta['suspicious_below']} (val flag F1 {meta['val_flag_f1']:.1%})"
    )
    print("top features: " + ", ".join(meta["top_features"]))


def _eval_risk(data: Path, show_rows: bool) -> None:
    import json

    from tca.domain import Priority
    from tca.execution import _embedder
    from tca.ml.risk.evaluate import evaluate_heuristic, evaluate_majority, evaluate_model
    from tca.ml.risk.model import META_FILE, RiskModel
    from tca.ml.risk.train import split_by_domain

    meta_file = settings.risk_model_dir / META_FILE
    model = RiskModel(_embedder(), settings.risk_model_dir) if meta_file.exists() else None
    majority = (
        Priority(json.loads(meta_file.read_text())["majority_priority"])
        if model
        else (Priority.MEDIUM)
    )
    sets = [("demo TMS", [_demo_risk_project()])]
    if data.exists():
        sets.insert(
            0, ("synthetic test domains", split_by_domain(_synth_risk_projects(data, 0))[2])
        )
    print(
        f"{'set':<24} {'predictor':<44} {'cases':>6} {'acc':>7} {'macroF1':>8} {'±1':>7}"
        f" {'flags':>6} {'flagP':>7} {'flagR':>7}"
    )
    for name, projects in sets:
        scores = [evaluate_majority(projects, majority), evaluate_heuristic(projects)]
        if model:
            scores.append(evaluate_model(model, projects))
        for s in scores:
            fp = (
                f"{s.flag_precision:>7.1%} {s.flag_recall:>7.1%}"
                if s.planted
                else f"{'':>7} {'':>7}"
            )
            print(
                f"{name:<24} {s.predictor[:44]:<44} {s.cases:>6} {s.accuracy:>7.1%} "
                f"{s.macro_f1:>8.1%} {s.within:>7.1%} {s.flagged:>6} {fp}"
            )
        if show_rows and name == "demo TMS" and model:
            for r in scores[-1].rows:
                mark = "FLAG" if r["flag"] else ("ok" if r["gold"] == r["predicted"] else "--")
                print(
                    f"    {mark:<4} {r['case'][:50]:<50} tms {r['gold']:<8} model {r['predicted']:<8} {r['p']}"
                )


FAILURE_DATA = settings.failure_model_dir.parent.parent / "failures" / "synth.jsonl"


def _collect_failures(run_ids: list[int], out: Path) -> None:
    import json

    from tca.core.analytics import run_failures

    init_db()
    with session_scope() as s:
        repo = Repository(s)
        records = []
        for rid in run_ids:
            run = repo.get_run(rid)
            if run is None:
                raise SystemExit(f"run {rid} not found")
            records += run_failures(repo, run)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in records:
            f.write(json.dumps({**r.to_json(), "cause": ""}) + "\n")
    print(f"{len(records)} failures -> {out} (fill in 'cause' for every row)")


def _gold_failure_sets(paths: list[Path]):
    import json

    from tca.ml.failures.records import FailureRecord
    from tca.ml.failures.synth import FailureSet

    sets = []
    for path in paths:
        rows = [json.loads(line) for line in path.open() if line.strip()]
        causes = [r.pop("cause") for r in rows]
        sets.append(FailureSet(path.stem, [FailureRecord(**r) for r in rows], causes))
    return sets


def _synth_failures(data: Path, per_domain: int):
    from tca.ml.failures.synth import generate, load, save

    if not data.exists():
        print(f"generating {per_domain} failure sets per domain -> {data}")
        save(list(generate(per_domain, seed=5)), data)
    return load(data)


def _train_clusterer(data: Path, per_domain: int, out: Path) -> None:
    from tca.execution import _embedder
    from tca.ml.failures.train import train

    meta = train(_synth_failures(data, per_domain), out, _embedder())
    weights = sorted(zip(meta["features"], meta["coef"], strict=True), key=lambda kv: -abs(kv[1]))
    print(
        f"saved to {out} ({meta['train_seconds']}s, {meta['train_sets']} sets, "
        f"{meta['train_pairs']} pairs); cut {meta['threshold']} (val F1 {meta['val_f1']:.1%}), "
        f"embedding baseline cut {meta['embedding_baseline']['threshold']}"
    )
    print("largest weights: " + ", ".join(f"{k} {v:+.2f}" for k, v in weights[:6]))


def _eval_clusterers(data: Path, gold: list[Path], show: bool) -> None:
    import json

    from tca.execution import _embedder
    from tca.ml.failures.evaluate import evaluate
    from tca.ml.failures.model import (
        MODEL_FILE,
        EmbeddingClusterer,
        PairClusterer,
        SignatureClusterer,
    )
    from tca.ml.failures.train import split_by_domain

    model_file = settings.failure_model_dir / MODEL_FILE
    clusterers: list = [SignatureClusterer()]
    if model_file.exists():
        t = json.loads(model_file.read_text())["embedding_baseline"]["threshold"]
        clusterers += [EmbeddingClusterer(_embedder(), t)]
        clusterers.append(PairClusterer(_embedder(), settings.failure_model_dir))
    else:
        clusterers.append(EmbeddingClusterer(_embedder()))
    sets = [(p.stem, _gold_failure_sets([p])) for p in gold]
    if data.exists():
        sets.insert(0, ("synthetic test domains", split_by_domain(_synth_failures(data, 0))[2]))
    print(
        f"{'set':<24} {'clusterer':<44} {'fails':>6} {'causes':>6} {'groups':>6}"
        f" {'B3 P':>7} {'B3 R':>7} {'B3 F1':>7} {'ARI':>7}"
    )
    for name, fsets in sets:
        for c in clusterers:
            s = evaluate(c, fsets)
            print(
                f"{name:<24} {s.clusterer[:44]:<44} {s.failures:>6} {s.causes:>6} {s.groups:>6}"
                f" {s.precision:>7.1%} {s.recall:>7.1%} {s.f1:>7.1%} {s.ari:>7.2f}"
            )
            if show and name != "synthetic test domains":
                for d in s.details:
                    for g, cause, text in d["rows"]:
                        print(f"    group {g:<3} {cause:<12} {text[:90]}")


def _import_testrail(
    project: str, url: str, user: str, project_id: int, suite_id: int | None
) -> None:
    import getpass
    import os

    from tca.connectors.testrail_api import TestRailClient, fetch_cases

    key = os.environ.get("TCA_TESTRAIL_API_KEY") or getpass.getpass("TestRail API key: ")
    with TestRailClient(url, user, key) as client:
        result = fetch_cases(client, project_id, suite_id)
    init_db()
    with session_scope() as session:
        repo = Repository(session)
        n = repo.upsert_test_cases(repo.get_or_create_project(project), result.test_cases)
    print(f"imported {n} test cases into {project!r}")
    for w in result.warnings:
        print(f"  warning: {w}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tca")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="create / migrate database tables")

    imp = sub.add_parser("import", help="import TestRail CSV, requirements CSV, project config")
    imp.add_argument("--project", required=True)
    imp.add_argument("--testcases", type=Path)
    imp.add_argument("--requirements", type=Path)
    imp.add_argument("--config", type=Path, help="project.yaml with base_url, pages, fixtures")

    sub.add_parser("seed-demo", help=f"import the bundled demo-app data as {DEMO_PROJECT!r}")

    run = sub.add_parser("run", help="execute test cases with Playwright (in this process)")
    run.add_argument("--project", default=DEMO_PROJECT)
    run.add_argument("--base-url")
    run.add_argument("--cases", nargs="*", help="case IDs to run (default: all)")
    run.add_argument("--headed", action="store_true", help="show the browser")
    run.add_argument("--eval", type=Path, help="expected outcomes CSV to score the run against")

    ev = sub.add_parser("eval-run", help="score a run against expected outcomes")
    ev.add_argument("run_id", type=int)
    ev.add_argument(
        "--expected", type=Path, default=settings.demo_dir / "testcases" / "expected_outcomes.csv"
    )

    tr = sub.add_parser(
        "train-parser", help="fine-tune the step parser on synthetic data (needs --group train)"
    )
    tr.add_argument("--out", type=Path, default=settings.parser_model_dir)
    tr.add_argument("--examples", type=int, default=24000)
    tr.add_argument("--epochs", type=int, default=4)

    ep = sub.add_parser("eval-parser", help="score parsers on gold step sets")
    ep.add_argument("--parser", choices=["rules", "model", "both"], default="both")
    ep.add_argument(
        "--gold",
        type=Path,
        nargs="*",
        default=sorted((settings.demo_dir.parent / "eval").glob("parser_*.jsonl")),
    )
    ep.add_argument("--errors", action="store_true", help="list every mismatch")

    cg = sub.add_parser(
        "collect-grounding", help="run demo cases and log every grounding decision (gold set)"
    )
    cg.add_argument("--out", type=Path, default=EVAL_DIR / "grounding_demo.raw.jsonl")
    cg.add_argument("--base-url")
    cg.add_argument("--cases", nargs="*")

    trr = sub.add_parser("train-ranker", help="train the element ranker (needs --group train)")
    trr.add_argument("--data", type=Path, default=SYNTH_DATA, help="synthetic decisions JSONL")
    trr.add_argument("--pages", type=int, default=3000, help="pages to render if --data is missing")
    trr.add_argument(
        "--include-labels", metavar="PROJECT", help="also learn from this project's reviews"
    )
    trr.add_argument("--out", type=Path, default=settings.ranker_model_dir)

    eg = sub.add_parser("eval-grounder", help="embeddings vs ranker on gold grounding sets")
    eg.add_argument("--data", type=Path, default=SYNTH_DATA)
    eg.add_argument(
        "--gold", type=Path, nargs="*", default=sorted(EVAL_DIR.glob("grounding_*.jsonl"))
    )
    eg.add_argument("--errors", action="store_true", help="list misses on the gold sets")

    it = sub.add_parser(
        "import-testrail",
        help="import test cases from the TestRail API (key: TCA_TESTRAIL_API_KEY)",
    )
    it.add_argument("--project", required=True, help="project name here")
    it.add_argument("--url", required=True, help="e.g. https://example.testrail.io")
    it.add_argument("--user", required=True, help="TestRail user (email)")
    it.add_argument("--project-id", type=int, required=True)
    it.add_argument("--suite-id", type=int)

    tl = sub.add_parser("train-linker", help="train the trace linker (needs --group train)")
    tl.add_argument("--data", type=Path, default=LINKER_DATA, help="generated projects JSONL")
    tl.add_argument(
        "--per-domain", type=int, default=30, help="projects per domain if --data is missing"
    )
    tl.add_argument("--out", type=Path, default=settings.linker_model_dir)

    el = sub.add_parser("eval-linker", help="embeddings vs trace linker on held-out links")
    el.add_argument("--data", type=Path, default=LINKER_DATA)
    el.add_argument("--errors", action="store_true", help="list demo mistakes")

    trk = sub.add_parser("train-risk", help="train the priority / severity model")
    trk.add_argument("--data", type=Path, default=RISK_DATA, help="generated suites JSONL")
    trk.add_argument(
        "--per-domain", type=int, default=40, help="suites per domain if --data is missing"
    )
    trk.add_argument("--out", type=Path, default=settings.risk_model_dir)

    erk = sub.add_parser("eval-risk", help="baselines vs priority model on held-out suites + demo")
    erk.add_argument("--data", type=Path, default=RISK_DATA)
    erk.add_argument("--rows", action="store_true", help="list every demo case")

    cf = sub.add_parser("collect-failures", help="dump the failures of runs for a gold set")
    cf.add_argument("run_ids", type=int, nargs="+")
    cf.add_argument("--out", type=Path, default=EVAL_DIR / "failures_demo.raw.jsonl")

    tc = sub.add_parser("train-clusterer", help="train the failure clusterer (needs --group train)")
    tc.add_argument("--data", type=Path, default=FAILURE_DATA, help="generated failures JSONL")
    tc.add_argument(
        "--per-domain", type=int, default=40, help="sets per domain if --data is missing"
    )
    tc.add_argument("--out", type=Path, default=settings.failure_model_dir)

    ec = sub.add_parser("eval-clusterer", help="baselines vs failure clusterer")
    ec.add_argument("--data", type=Path, default=FAILURE_DATA)
    ec.add_argument(
        "--gold",
        type=Path,
        nargs="*",
        default=sorted(p for p in EVAL_DIR.glob("failures_*.jsonl") if ".raw" not in p.name),
    )
    ec.add_argument("--groups", action="store_true", help="show the groups on the gold sets")

    args = parser.parse_args(argv)
    if args.cmd == "init-db":
        init_db()
        print("database ready")
    elif args.cmd == "import":
        if not (args.testcases or args.requirements or args.config):
            parser.error("pass --testcases, --requirements and/or --config")
        cfg = ProjectConfig.load(args.config) if args.config else None
        _import(args.project, args.testcases, args.requirements, cfg)
    elif args.cmd == "seed-demo":
        base = settings.demo_dir / "testcases"
        cfg = ProjectConfig.load(base / "project.yaml")
        if settings.demo_base_url:
            cfg.run_base_url = settings.demo_base_url
        _import(DEMO_PROJECT, base / "testrail_export.csv", base / "requirements.csv", cfg)
    elif args.cmd == "run":
        run_id = _run(args.project, args.base_url, args.cases, args.headed)
        if args.eval:
            _eval(run_id, args.eval)
    elif args.cmd == "eval-run":
        _eval(args.run_id, args.expected)
    elif args.cmd == "train-parser":
        from tca.ml.step_parser.train import train

        meta = train(args.out, n_examples=args.examples, epochs=args.epochs)
        print(f"saved to {args.out} ({meta['train_seconds']}s)")
    elif args.cmd == "eval-parser":
        _eval_parsers(args.parser, args.gold, args.errors)
    elif args.cmd == "collect-grounding":
        from tca.execution import _grounder
        from tca.ml.grounding.collect import collect_decisions

        base = settings.demo_dir / "testcases"
        n = collect_decisions(
            base / "testrail_export.csv",
            ProjectConfig.load(base / "project.yaml"),
            _grounder("embedding"),
            args.out,
            settings.artifacts_dir,
            base_url=args.base_url,
            cases=args.cases,
        )
        print(f"{n} decisions -> {args.out} (check every row, fill in missing gold)")
    elif args.cmd == "train-ranker":
        _train_ranker(args.data, args.pages, args.include_labels, args.out)
    elif args.cmd == "eval-grounder":
        _eval_grounders(args.data, args.gold, args.errors)
    elif args.cmd == "import-testrail":
        _import_testrail(args.project, args.url, args.user, args.project_id, args.suite_id)
    elif args.cmd == "train-linker":
        _train_linker(args.data, args.per_domain, args.out)
    elif args.cmd == "eval-linker":
        _eval_linkers(args.data, args.errors)
    elif args.cmd == "collect-failures":
        _collect_failures(args.run_ids, args.out)
    elif args.cmd == "train-clusterer":
        _train_clusterer(args.data, args.per_domain, args.out)
    elif args.cmd == "eval-clusterer":
        _eval_clusterers(args.data, args.gold, args.groups)
    elif args.cmd == "train-risk":
        _train_risk(args.data, args.per_domain, args.out)
    elif args.cmd == "eval-risk":
        _eval_risk(args.data, args.rows)


if __name__ == "__main__":
    main()
