import { useCallback, useEffect, useState } from "react";

import {
  analyticsApi,
  artifactUrl,
  runsApi,
  type CaseSuggestions,
  type FailureGroups,
  type FieldSuggestion,
  type PriorityReport,
  type Run,
} from "./api";
import { Kpi, pct, StatusBadge } from "./ui";


/** SHAP contributions as signed bars: towards the suggestion (+) or against it (−). */
function Reasons({ s }: { s: FieldSuggestion }) {
  if (!s.reasons.length) return null;
  const max = Math.max(...s.reasons.map((r) => Math.abs(r.contribution)), 0.01);
  return (
    <details className="why">
      <summary>Why {s.suggested}?</summary>
      <ul className="reasons">
        {s.reasons.map((r) => {
          const w = `${Math.round((Math.abs(r.contribution) / max) * 50)}%`;
          const up = r.contribution > 0;
          return (
            <li key={r.label}>
              <span>
                {r.label}
                {r.value && <span className="muted">: {r.value}</span>}
              </span>
              <span className="bar-track" aria-label={`${up ? "for" : "against"} ${r.contribution.toFixed(2)}`}>
                <span className={`bar ${up ? "for" : "against"}`} style={up ? { left: "50%", width: w } : { right: "50%", width: w }} />
              </span>
              <span className="mono small">{up ? "+" : "−"}{Math.abs(r.contribution).toFixed(2)}</span>
            </li>
          );
        })}
      </ul>
      <p className="muted small">
        SHAP contributions in log-odds towards {s.suggested}; the model gives the TMS value{" "}
        {s.current ? `${s.current} ${pct(s.current_probability)}` : "nothing (empty)"}.
      </p>
    </details>
  );
}

function Suggestion({
  item,
  s,
  busy,
  act,
}: {
  item: CaseSuggestions;
  s: FieldSuggestion;
  busy: boolean;
  act: (item: CaseSuggestions, s: FieldSuggestion, what: "accepted" | "rejected" | "undo") => void;
}) {
  const flag =
    s.flag === "missing" ? (
      <span className="status warning">! Missing</span>
    ) : (
      <span className="status serious">⚠ Suspicious</span>
    );
  return (
    <li>
      <span className="score">{s.confidence === null ? flag : pct(s.confidence)}</span>
      <span>
        <span className="mono">{item.case}</span> {item.title}
        <br />
        <span className="muted">{s.field}: </span>
        <span className={s.current ? "strike" : "muted"}>{s.current ?? "empty"}</span> →{" "}
        <strong>{s.suggested}</strong> {s.confidence !== null && flag}
        <Reasons s={s} />
      </span>
      <span className="row-actions">
        <button onClick={() => act(item, s, "accepted")} disabled={busy}>Accept</button>
        <button className="secondary" onClick={() => act(item, s, "rejected")} disabled={busy}>
          {s.current ? `Keep ${s.current}` : "Reject"}
        </button>
      </span>
    </li>
  );
}

function Priorities({ project }: { project: string }) {
  const [r, setR] = useState<PriorityReport | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");

  const load = useCallback(async () => {
    try {
      setR(await analyticsApi.priorities(project));
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }, [project]);

  useEffect(() => {
    load();
  }, [load]);

  async function act(item: CaseSuggestions, s: FieldSuggestion, what: "accepted" | "rejected" | "undo") {
    const id = `${item.case}|${s.field}`;
    setBusy(id);
    try {
      if (what === "undo") await analyticsApi.undo(project, item.case, s.field);
      else await analyticsApi.decide(project, item.case, s.field, what, what === "accepted" ? s.suggested : (s.current ?? s.suggested));
      await load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  }

  if (error) return <p className="status critical">✕ {error}</p>;
  if (!r) return <p className="muted">Loading…</p>;

  const open = r.items.flatMap((it) => it.suggestions.filter((s) => !s.decision).map((s) => ({ it, s })));
  const rank = (s: FieldSuggestion) => (s.field === "priority" ? 0 : 1) * 10 + (s.flag === "suspicious" ? 0 : 1);
  open.sort((a, b) => rank(a.s) - rank(b.s) || (b.s.confidence ?? 0) - (a.s.confidence ?? 0));
  const decided = r.items.flatMap((it) => it.suggestions.filter((s) => s.decision).map((s) => ({ it, s })));

  return (
    <>
      <section className="kpis">
        <Kpi label="Suspicious priorities" value={String(r.open_suspicious)} hint="the TMS value looks wrong" />
        <Kpi label="Missing values" value={String(r.open_missing)} hint="priority or severity is empty" />
        <Kpi label="Reviewed" value={String(r.accepted + r.rejected)} hint={`${r.accepted} accepted, ${r.rejected} kept`} />
        <Kpi label="Test cases checked" value={String(r.cases)} />
      </section>

      <section className="panel">
        <h2>Suggested priority and severity changes</h2>
        {open.length === 0 ? (
          <p className="muted">Nothing to review: every case agrees with the model.</p>
        ) : (
          <ul className="links">
            {open.map(({ it, s }) => (
              <Suggestion key={`${it.case}|${s.field}`} item={it} s={s} busy={busy === `${it.case}|${s.field}`} act={act} />
            ))}
          </ul>
        )}
        <p className="muted small">
          Model: {r.model}. Accepted values are used for coverage weighting here; the TMS is not changed.
          {!r.explained && " No trained model: suggestions come from the requirement / section heuristic."}
        </p>
      </section>

      {decided.length > 0 && (
        <section className="panel">
          <h2>Your decisions</h2>
          <ul className="links">
            {decided.map(({ it, s }) => {
              const accepted = s.decision === "accepted";
              return (
                <li key={`${it.case}|${s.field}`}>
                  <span className={`score status ${accepted ? "good" : "muted"}`}>{accepted ? "✓ Accepted" : "✕ Kept"}</span>
                  <span>
                    <span className="mono">{it.case}</span> {it.title}
                    <span className="muted"> · {s.field} </span>
                    {accepted ? `${s.current ?? "empty"} → ${s.decided_value}` : (s.current ?? "empty")}
                  </span>
                  <button className="secondary" onClick={() => act(it, s, "undo")} disabled={busy === `${it.case}|${s.field}`}>
                    Undo
                  </button>
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </>
  );
}

function Failures({ project }: { project: string }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [runId, setRunId] = useState<number | null>(null);
  const [g, setG] = useState<FailureGroups | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    runsApi
      .list(project)
      .then((list) => {
        const done = list.filter((r) => r.status === "done");
        setRuns(done);
        setRunId(done[0]?.id ?? null);
      })
      .catch((e) => setError((e as Error).message));
  }, [project]);

  useEffect(() => {
    if (runId === null) return;
    setG(null);
    analyticsApi
      .failureGroups(runId)
      .then(setG)
      .catch((e) => setError((e as Error).message));
  }, [runId]);

  return (
    <section className="panel">
      <div className="panel-head">
        <h2>Failure groups</h2>
        {runs.length > 0 && (
          <select aria-label="Run" value={runId ?? ""} onChange={(e) => setRunId(Number(e.target.value))}>
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                Run {r.id} · {r.summary.cases_total - (r.summary.cases_by_status.passed ?? 0)} not passed
              </option>
            ))}
          </select>
        )}
      </div>
      {error && <p className="status critical">✕ {error}</p>}
      {runs.length === 0 && !error && <p className="muted">No finished runs yet.</p>}
      {runId !== null && !g && !error && <p className="muted">Grouping…</p>}
      {g && (
        <>
          <p className="muted">
            {g.failures === 0
              ? "Every case passed in this run."
              : `${g.failures} failing case${g.failures === 1 ? "" : "s"} in ${g.groups.length} group${g.groups.length === 1 ? "" : "s"}.`}
          </p>
          <div className="groups">
            {g.groups.map((gr) => (
              <article key={gr.id} className="group">
                <div className="group-head">
                  <span className="group-size">{gr.size}</span>
                  <span>
                    <strong>{gr.label}</strong>
                    <br />
                    <span className="muted small">
                      {gr.step && <>at “{gr.step}” · </>}
                      {gr.earlier_runs.length
                        ? `also failed in run ${gr.earlier_runs.slice(0, 4).join(", ")}${gr.earlier_runs.length > 4 ? "…" : ""}`
                        : "new in this run"}
                    </span>
                  </span>
                </div>
                <ul className="members">
                  {gr.members.map((m) => (
                    <li key={m.case}>
                      <StatusBadge status={m.status} />
                      <a href={`#/runs/${g.run_id}`} className="mono">{m.case}</a>
                      <span>{m.title}</span>
                      {m.screenshot && (
                        <a href={artifactUrl(m.screenshot)} target="_blank" rel="noreferrer" className="small">screenshot</a>
                      )}
                    </li>
                  ))}
                </ul>
              </article>
            ))}
          </div>
          <p className="muted small">Clusterer: {g.clusterer}. Groups also look back at the five previous runs.</p>
        </>
      )}
    </section>
  );
}

export function Analytics({ project }: { project: string }) {
  return (
    <>
      <Priorities project={project} />
      <Failures project={project} />
    </>
  );
}

