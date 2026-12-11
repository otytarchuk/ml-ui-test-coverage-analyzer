import { Fragment, useCallback, useEffect, useState } from "react";

import { artifactUrl, runsApi, type CaseRun, type RunDetail as RunDetailT, type StepRun } from "./api";
import { Chart } from "./Chart";
import { Kpi, pct, StatusBadge, statusStack } from "./ui";

const CASE_STATUSES = ["passed", "failed", "error", "needs_review", "manual_check"];

function fmtConf(c: number | null | undefined) {
  return c === null || c === undefined ? "" : c.toFixed(2);
}

function Step({ step }: { step: StepRun }) {
  return (
    <div className="step">
      <div>
        <div className="step-head">
          <span className="kind">{step.phase === "precondition" ? `pre ${step.idx}` : `step ${step.idx}`}</span>
          <span className="step-text">{step.action_text}</span>
          <StatusBadge status={step.status} />
        </div>
        {step.expected_text && <div className="expected">Expected: {step.expected_text}</div>}
        <div className="chips">
          {step.actions.map((a, i) => (
            <div className="chip" key={`a${i}`}>
              <span className="kind">{a.action.type}</span>
              {a.action.target && <span>“{a.action.target}”</span>}
              {a.action.value && <span className="mono">= {a.action.value}</span>}
              {a.action.url && <span className="mono">{a.action.url}</span>}
              {a.confidence !== null && a.action.type !== "navigate" && a.action.type !== "reload" && (
                <span className="muted small">
                  conf {fmtConf(a.confidence)}
                  {a.margin !== null && ` · margin ${fmtConf(a.margin)}`}
                </span>
              )}
              {a.selector && <span className="mono small muted">{a.selector}</span>}
              {a.error && <span className="status warning small">{a.error}</span>}
            </div>
          ))}
          {step.actions
            .filter((a) => a.status === "needs_review" && a.ranked.length > 0)
            .map((a, i) => (
              <div className="chip small muted" key={`r${i}`}>
                Top candidates:{" "}
                {a.ranked.slice(0, 3).map((r) => `${r.description} (${r.score.toFixed(2)})`).join(" · ")}
              </div>
            ))}
          {step.assertions.map((x, i) => (
            <div className="chip" key={`x${i}`}>
              <span className="kind">{x.assertion.type}</span>
              <span>
                {x.assertion.target ? `${x.assertion.target} = ${x.assertion.value}` : `“${x.assertion.text}”`}
              </span>
              <StatusBadge status={x.status} />
              {x.status === "failed" && x.actual && <span className="mono small">actual: {x.actual}</span>}
              {x.error && <span className="muted small">{x.error}</span>}
            </div>
          ))}
        </div>
      </div>
      <div className="thumb">
        {step.screenshot && (
          <a href={artifactUrl(step.screenshot)} target="_blank" rel="noreferrer">
            <img src={artifactUrl(step.screenshot)} alt={`Screenshot after ${step.phase} ${step.idx}`} loading="lazy" />
          </a>
        )}
      </div>
    </div>
  );
}

function CaseSteps({ runId, caseRun }: { runId: number; caseRun: CaseRun }) {
  const [steps, setSteps] = useState<StepRun[] | null>(null);
  useEffect(() => {
    runsApi.caseRun(runId, caseRun.external_id).then((c) => setSteps(c.steps ?? []));
  }, [runId, caseRun.external_id]);
  if (!steps) return <p className="muted">Loading steps…</p>;
  return (
    <div className="steps">
      {caseRun.error && <p className="status critical">✕ {caseRun.error}</p>}
      {steps.map((s) => (
        <Step key={`${s.phase}-${s.idx}`} step={s} />
      ))}
      {caseRun.trace && (
        <p className="small muted">
          Playwright trace: <a href={artifactUrl(caseRun.trace)}>trace.zip</a> (open with{" "}
          <span className="mono">npx playwright show-trace trace.zip</span>)
        </p>
      )}
    </div>
  );
}

export function RunDetail({ runId }: { runId: number }) {
  const [run, setRun] = useState<RunDetailT | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    runsApi
      .get(runId)
      .then(setRun)
      .catch((e) => setError((e as Error).message));
  }, [runId]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (!run || (run.status !== "queued" && run.status !== "running")) return;
    const t = setInterval(load, 2000);
    return () => clearInterval(t);
  }, [run, load]);

  const byPriority = useCallback(
    () => statusStack(run?.summary.by_priority ?? {}, CASE_STATUSES),
    [run],
  );

  if (error) return <p className="status critical">✕ {error}</p>;
  if (!run) return <p className="muted">Loading…</p>;
  const s = run.summary;

  return (
    <>
      <section className="panel">
        <div className="row-actions" style={{ justifyContent: "space-between" }}>
          <h2 style={{ margin: 0 }}>
            Run #{run.id} <StatusBadge status={run.status} />
          </h2>
          <a href="#/runs">← All runs</a>
        </div>
        <p className="muted small" style={{ margin: "8px 0 0" }}>
          {run.finished_cases}/{run.total_cases} cases · target {run.base_url} · parser{" "}
          <span className="mono">{run.parser || "—"}</span> · grounder{" "}
          <span className="mono">{run.grounder || "—"}</span>
          {run.threshold !== null && ` · τ ${run.threshold} · margin ${run.margin}`}
        </p>
        {run.error && <p className="status critical">✕ {run.error}</p>}
      </section>

      <section className="kpis">
        <Kpi label="Pass rate" value={pct(s.pass_rate)} hint="passed / (passed + failed)" />
        <Kpi
          label="Decided automatically"
          value={pct(s.decided_rate)}
          hint={`${s.cases_by_status.passed + s.cases_by_status.failed} of ${s.cases_total} cases`}
        />
        <Kpi
          label="Automated steps"
          value={pct(s.automatability)}
          hint={`of ${s.steps_total} test steps, no human needed`}
        />
        <Kpi
          label="Needs a human"
          value={String(s.cases_by_status.needs_review + s.cases_by_status.manual_check)}
          hint={`${s.cases_by_status.needs_review} review · ${s.cases_by_status.manual_check} manual check`}
        />
      </section>

      {Object.keys(s.by_priority).length > 0 && (
        <section className="panel">
          <h2>Case status by priority</h2>
          <Chart build={byPriority} height={60 + 40 * Object.keys(s.by_priority).length} label="Stacked bars of case statuses per priority" />
        </section>
      )}

      <section className="panel">
        <h2>Test cases</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Case</th>
                <th>Title</th>
                <th>Priority</th>
                <th>Severity</th>
                <th>Status</th>
                <th>Time</th>
              </tr>
            </thead>
            <tbody>
              {run.cases.map((c) => (
                <Fragment key={c.external_id}>
                  <tr
                    className="clickable"
                    aria-expanded={open === c.external_id}
                    onClick={() => setOpen(open === c.external_id ? null : c.external_id)}
                  >
                    <td className="mono">{c.external_id}</td>
                    <td>{c.title}</td>
                    <td>{c.priority ?? "—"}</td>
                    <td>{c.severity ?? "—"}</td>
                    <td>
                      <StatusBadge status={c.status} />
                    </td>
                    <td className="mono">{(c.duration_ms / 1000).toFixed(1)}s</td>
                  </tr>
                  {open === c.external_id && (
                    <tr>
                      <td colSpan={6}>
                        <CaseSteps runId={run.id} caseRun={c} />
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
