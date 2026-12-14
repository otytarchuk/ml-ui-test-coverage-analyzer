import { useCallback, useEffect, useState } from "react";

import { runsApi, type Run } from "./api";
import { pct, StatusBadge } from "./ui";

const fmtTime = (iso: string | null) => (iso ? new Date(iso).toLocaleString() : "—");

function duration(run: Run) {
  if (!run.started_at) return "—";
  const end = run.finished_at ? new Date(run.finished_at) : new Date();
  const s = Math.round((end.getTime() - new Date(run.started_at).getTime()) / 1000);
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`;
}

export function Runs({ project }: { project: string }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);

  const load = useCallback(() => {
    runsApi
      .list(project)
      .then((r) => {
        setRuns(r);
        setError("");
      })
      .catch((e) => setError((e as Error).message));
  }, [project]);

  useEffect(() => {
    load();
  }, [load]);

  // Poll while something is queued or running.
  useEffect(() => {
    if (!runs.some((r) => r.status === "queued" || r.status === "running")) return;
    const t = setInterval(load, 2000);
    return () => clearInterval(t);
  }, [runs, load]);

  async function start() {
    setStarting(true);
    try {
      const run = await runsApi.start(project);
      location.hash = `#/runs/${run.id}`;
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setStarting(false);
    }
  }

  return (
    <section className="panel">
      <div className="row-actions" style={{ justifyContent: "space-between", marginBottom: 12 }}>
        <h2 style={{ margin: 0 }}>Runs</h2>
        <button type="button" onClick={start} disabled={starting || !project}>
          {starting ? "Starting…" : "Run all test cases"}
        </button>
      </div>
      {error && <p className="status critical">✕ {error}</p>}
      {runs.length === 0 ? (
        <p className="muted">No runs yet. Start one to execute the manual cases with Playwright.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Started</th>
                <th>Status</th>
                <th>Progress</th>
                <th>Passed</th>
                <th>Failed</th>
                <th>Needs review</th>
                <th>Manual</th>
                <th>Pass rate</th>
                <th>Automated steps</th>
                <th>Duration</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const c = r.summary.cases_by_status;
                return (
                  <tr key={r.id} className="clickable" onClick={() => (location.hash = `#/runs/${r.id}`)}>
                    <td className="mono">
                      <a href={`#/runs/${r.id}`}>{r.id}</a>
                    </td>
                    <td>{fmtTime(r.started_at ?? r.created_at)}</td>
                    <td>
                      <StatusBadge status={r.status} />
                    </td>
                    <td className="mono">
                      {r.finished_cases}/{r.total_cases || "?"}
                    </td>
                    <td>{c.passed}</td>
                    <td>{c.failed}</td>
                    <td>{c.needs_review}</td>
                    <td>{c.manual_check}</td>
                    <td>{pct(r.summary.pass_rate)}</td>
                    <td>{pct(r.summary.automatability)}</td>
                    <td>{duration(r)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
