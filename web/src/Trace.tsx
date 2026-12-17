import { useCallback, useEffect, useState } from "react";

import { traceApi, type TraceLink, type TraceMatrix } from "./api";
import { Kpi, pct, StatusBadge } from "./ui";

const pctScore = (s: number | null) => (s === null ? "" : `${Math.round(s * 100)}%`);

function Cell({ link, title }: { link?: TraceLink; title: string }) {
  if (!link) return <td className="cell" />;
  const what =
    link.source === "suggested"
      ? `Suggested by the linker (${pctScore(link.score)})`
      : link.source === "accepted"
        ? "Accepted in review"
        : "TMS reference";
  const mark = link.doubtful ? "⚠" : link.source === "suggested" ? "?" : link.source === "accepted" ? "◆" : "●";
  const tip = `${title}\n${what}${link.doubtful ? ` · linker gives it only ${pctScore(link.score)}` : ""}`;
  return (
    <td className={`cell ${link.source}${link.doubtful ? " doubtful" : ""}`} title={tip}>
      <span aria-label={what}>{mark}</span>
    </td>
  );
}

function Matrix({ m }: { m: TraceMatrix }) {
  const byCell = new Map(m.links.map((l) => [`${l.requirement}|${l.case}`, l]));
  return (
    <div className="table-wrap">
      <table className="matrix">
        <thead>
          <tr>
            <th className="sticky">Requirement</th>
            <th>Last run</th>
            {m.cases.map((c) => (
              <th key={c.id} className="vcol" title={`${c.id} ${c.title}`}>
                <span>{c.id}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {m.requirements.map((r) => (
            <tr key={r.key}>
              <th className="sticky" scope="row" title={r.title}>
                <span className="mono">{r.key}</span>{" "}
                <span className={r.covered ? "" : "status critical"}>{r.title}</span>
              </th>
              <td>{r.covered ? <StatusBadge status={r.status} /> : <span className="status critical">✕ No tests</span>}</td>
              {m.cases.map((c) => (
                <Cell key={c.id} link={byCell.get(`${r.key}|${c.id}`)} title={`${r.key} ↔ ${c.id} ${c.title}`} />
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Trace({ project }: { project: string }) {
  const [m, setM] = useState<TraceMatrix | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");

  const load = useCallback(async () => {
    try {
      setM(await traceApi.matrix(project));
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }, [project]);

  useEffect(() => {
    load();
  }, [load]);

  async function act(link: TraceLink, what: "accepted" | "rejected" | "undo") {
    const id = `${link.requirement}|${link.case}`;
    setBusy(id);
    try {
      if (what === "undo") await traceApi.undo(project, link.requirement, link.case);
      else await traceApi.decide(project, link.requirement, link.case, what);
      await load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  }

  if (error) return <p className="status critical">✕ {error}</p>;
  if (!m) return <p className="muted">Loading…</p>;

  const reqTitle = Object.fromEntries(m.requirements.map((r) => [r.key, r.title]));
  const caseTitle = Object.fromEntries(m.cases.map((c) => [c.id, c.title]));
  const suggestions = m.links.filter((l) => l.source === "suggested").sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
  const doubtful = m.links.filter((l) => l.doubtful);
  const reviewed = [...m.links.filter((l) => l.source === "accepted"), ...m.rejected];
  const s = m.summary;

  return (
    <>
      <section className="kpis">
        <Kpi label="Requirements covered" value={pct(s.requirements ? s.covered / s.requirements : null)} hint={`${s.covered} of ${s.requirements} by TMS or accepted links`} />
        <Kpi label="With suggestions" value={pct(s.requirements ? s.covered_with_suggestions / s.requirements : null)} hint="if every suggestion is accepted" />
        <Kpi label="Suggested links" value={String(s.suggested_links)} hint="waiting for review" />
        <Kpi label="Test cases without a requirement" value={String(s.unlinked_cases)} hint={`${s.doubtful_links} doubtful TMS links`} />
      </section>

      <section className="panel">
        <h2>Suggested links</h2>
        {suggestions.length === 0 ? (
          <p className="muted">No open suggestions.</p>
        ) : (
          <ul className="links">
            {suggestions.map((l) => {
              const id = `${l.requirement}|${l.case}`;
              return (
                <li key={id}>
                  <span className="score">{pctScore(l.score)}</span>
                  <span>
                    <span className="mono">{l.case}</span> {caseTitle[l.case]}
                    <br />
                    <span className="muted">tests </span>
                    <span className="mono">{l.requirement}</span> {reqTitle[l.requirement]}
                  </span>
                  <span className="row-actions">
                    <button onClick={() => act(l, "accepted")} disabled={busy === id}>Accept</button>
                    <button className="secondary" onClick={() => act(l, "rejected")} disabled={busy === id}>Reject</button>
                  </span>
                </li>
              );
            })}
          </ul>
        )}
        {doubtful.length > 0 && (
          <>
            <h2 className="sub">Doubtful TMS links</h2>
            <ul className="links">
              {doubtful.map((l) => (
                <li key={`${l.requirement}|${l.case}`}>
                  <span className="score status warning">⚠ {pctScore(l.score)}</span>
                  <span>
                    <span className="mono">{l.case}</span> {caseTitle[l.case]}
                    <br />
                    <span className="muted">is linked to </span>
                    <span className="mono">{l.requirement}</span> {reqTitle[l.requirement]}
                    <span className="muted"> but reads like something else; check the reference in the TMS.</span>
                  </span>
                  <span />
                </li>
              ))}
            </ul>
          </>
        )}
      </section>

      <section className="panel">
        <div className="panel-head">
          <h2>Traceability matrix</h2>
          <span className="row-actions">
            <a className="button secondary" href={traceApi.exportUrl(project, "xlsx")} download>Excel</a>
            <a className="button secondary" href={traceApi.exportUrl(project, "html")} download>HTML</a>
          </span>
        </div>
        <p className="muted small legend">
          ● TMS reference · ◆ accepted here · ? suggested · ⚠ doubtful. Hover a cell for the test case.
        </p>
        <Matrix m={m} />
        <p className="muted small">Linker: {m.linker || "none"}</p>
      </section>

      {reviewed.length > 0 && (
        <section className="panel">
          <h2>Your decisions</h2>
          <ul className="links">
            {reviewed.map((l) => {
              const accepted = l.source === "accepted";
              return (
                <li key={`${l.requirement}|${l.case}`}>
                  <span className={`score status ${accepted ? "good" : "muted"}`}>{accepted ? "✓ Accepted" : "✕ Rejected"}</span>
                  <span>
                    <span className="mono">{l.case}</span> {caseTitle[l.case]} → <span className="mono">{l.requirement}</span>
                  </span>
                  <button className="secondary" onClick={() => act(l, "undo")} disabled={busy === `${l.requirement}|${l.case}`}>Undo</button>
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </>
  );
}
