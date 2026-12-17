import { useCallback, useEffect, useState } from "react";

import { Analytics } from "./Analytics";
import { api } from "./api";
import { Dashboard } from "./Dashboard";
import { Review } from "./Review";
import { RunDetail } from "./RunDetail";
import { Runs } from "./Runs";
import { Trace } from "./Trace";

function useHash() {
  const [hash, setHash] = useState(location.hash || "#/");
  useEffect(() => {
    const on = () => setHash(location.hash || "#/");
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return hash;
}

export default function App() {
  const hash = useHash();
  const [projects, setProjects] = useState<string[]>([]);
  const [project, setProject] = useState("");
  const [error, setError] = useState("");

  const loadProjects = useCallback(async (select?: string) => {
    try {
      const list = await api.projects();
      setProjects(list);
      setProject((cur) => select ?? (cur || list[0] || ""));
      setError("");
    } catch (e) {
      setError(`API unreachable: ${(e as Error).message}`);
    }
  }, []);

  useEffect(() => {
    loadProjects();
  }, [loadProjects]);

  const runMatch = hash.match(/^#\/runs\/(\d+)/);
  const view = runMatch
    ? "run"
    : hash.startsWith("#/runs")
      ? "runs"
      : hash.startsWith("#/review")
        ? "review"
        : hash.startsWith("#/trace")
          ? "trace"
          : hash.startsWith("#/analytics")
            ? "analytics"
            : "dashboard";

  return (
    <div className="page">
      <header className="header">
        <div className="header-left">
          <h1>Test Coverage Analyzer</h1>
          <nav className="nav" aria-label="Main">
            <a href="#/" className={view === "dashboard" ? "active" : ""}>
              Coverage
            </a>
            <a href="#/trace" className={view === "trace" ? "active" : ""}>
              Traceability
            </a>
            <a href="#/analytics" className={view === "analytics" ? "active" : ""}>
              Analytics
            </a>
            <a href="#/runs" className={view === "runs" || view === "run" ? "active" : ""}>
              Runs
            </a>
            <a href="#/review" className={view === "review" ? "active" : ""}>
              Review
            </a>
          </nav>
        </div>
        {projects.length > 0 && (
          <select aria-label="Project" value={project} onChange={(e) => setProject(e.target.value)}>
            {projects.map((p) => (
              <option key={p}>{p}</option>
            ))}
          </select>
        )}
      </header>

      {error && <p className="status critical">✕ {error}</p>}

      {view === "dashboard" && <Dashboard project={project} onImported={(p) => loadProjects(p)} />}
      {view === "runs" && project && <Runs project={project} />}
      {view === "run" && runMatch && <RunDetail runId={Number(runMatch[1])} />}
      {view === "review" && project && <Review project={project} />}
      {view === "trace" && project && <Trace project={project} />}
      {view === "analytics" && project && <Analytics project={project} />}
    </div>
  );
}
