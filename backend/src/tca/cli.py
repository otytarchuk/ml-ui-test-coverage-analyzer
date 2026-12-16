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


if __name__ == "__main__":
    main()
