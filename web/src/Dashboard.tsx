import type { EChartsOption } from "echarts";
import { useCallback, useEffect, useState } from "react";

import { api, importTestRail, runsApi, type CoverageSummary, type RequirementCoverage, type Run } from "./api";
import { Chart } from "./Chart";
import { chartTheme, isDark } from "./theme";
import { baseOption, Kpi, pct, StatusBadge } from "./ui";

function countBars(counts: Record<string, number>, name: string): EChartsOption {
  const t = chartTheme();
  return {
    ...baseOption(),
    tooltip: { ...baseOption().tooltip, trigger: "axis", axisPointer: { type: "shadow" } },
    xAxis: {
      type: "category",
      data: Object.keys(counts),
      axisLine: { lineStyle: { color: t.grid } },
      axisTick: { show: false },
      axisLabel: { color: t.textMuted },
    },
    yAxis: {
      type: "value",
      minInterval: 1,
      splitLine: { lineStyle: { color: t.grid } },
      axisLabel: { color: t.textMuted },
    },
    series: [
      {
        name,
        type: "bar",
        data: Object.values(counts),
        barMaxWidth: 36,
        itemStyle: { color: t.series1, borderRadius: [4, 4, 0, 0] },
        label: { show: true, position: "top", color: t.text },
      },
    ],
  };
}

function heatmap(matrix: CoverageSummary["severity_priority_matrix"]): EChartsOption {
  const t = chartTheme();
  const severities = Object.keys(matrix);
  const priorities = Object.keys(matrix[severities[0]] ?? {});
  const cells = severities.flatMap((s, y) => priorities.map((p, x) => [x, y, matrix[s][p]]));
  const max = Math.max(1, ...cells.map((d) => d[2]));
  // Cells in the darker half of the ramp get light text: high values in light mode,
  // low values in dark mode (the dark ramp runs dark -> light).
  const dark = isDark();
  const data = cells.map((value) => {
    const high = value[2] / max > 0.5;
    const onDarkCell = dark ? !high : high;
    return { value, label: { color: onDarkCell ? "#ffffff" : "#0b0b0b" } };
  });
  return {
    ...baseOption(),
    grid: { left: 8, right: 16, top: 8, bottom: 48, containLabel: true },
    tooltip: {
      ...baseOption().tooltip,
      formatter: (p: unknown) => {
        const [x, y, v] = (p as { value: number[] }).value;
        return `Severity <b>${severities[y]}</b> · Priority <b>${priorities[x]}</b><br/>${v} test case(s)`;
      },
    },
    xAxis: {
      type: "category",
      data: priorities,
      name: "Priority",
      nameLocation: "middle",
      nameGap: 28,
      axisLabel: { color: t.textMuted },
      axisTick: { show: false },
      axisLine: { show: false },
    },
    yAxis: {
      type: "category",
      data: severities,
      inverse: true,
      axisLabel: { color: t.textMuted },
      axisTick: { show: false },
      axisLine: { show: false },
    },
    visualMap: {
      show: false,
      min: 0,
      max,
      inRange: { color: t.seq },
    },
    series: [
      {
        type: "heatmap",
        data,
        itemStyle: { borderColor: t.surface, borderWidth: 2, borderRadius: 4 },
        label: {
          show: true,
          formatter: (p: unknown) => {
            const v = (p as { value: number[] }).value[2];
            return v ? String(v) : "";
          },
          fontWeight: 600,
        },
        emphasis: { itemStyle: { borderColor: t.text, borderWidth: 2 } },
      },
    ],
  };
}

function componentBars(byComponent: CoverageSummary["coverage_by_component"]): EChartsOption {
  const t = chartTheme();
  const names = Object.keys(byComponent);
  const covered = names.map((n) => byComponent[n].covered);
  const gaps = names.map((n) => byComponent[n].total - byComponent[n].covered);
  return {
    ...baseOption(),
    grid: { left: 8, right: 16, top: 36, bottom: 8, containLabel: true },
    legend: { top: 0, left: 0, textStyle: { color: t.text }, itemWidth: 12, itemHeight: 12 },
    tooltip: { ...baseOption().tooltip, trigger: "axis", axisPointer: { type: "shadow" } },
    xAxis: {
      type: "value",
      minInterval: 1,
      splitLine: { lineStyle: { color: t.grid } },
      axisLabel: { color: t.textMuted },
    },
    yAxis: {
      type: "category",
      data: names,
      inverse: true,
      axisTick: { show: false },
      axisLine: { lineStyle: { color: t.grid } },
      axisLabel: { color: t.textMuted },
    },
    series: [
      {
        name: "Covered",
        type: "bar",
        stack: "req",
        data: covered,
        barMaxWidth: 22,
        itemStyle: { color: t.series1, borderColor: t.surface, borderWidth: 1 },
      },
      {
        name: "No tests",
        type: "bar",
        stack: "req",
        data: gaps,
        barMaxWidth: 22,
        itemStyle: {
          color: t.series2,
          borderColor: t.surface,
          borderWidth: 1,
          borderRadius: [0, 4, 4, 0],
        },
      },
    ],
  };
}

function Uploader({ project, onDone }: { project: string; onDone: (p: string) => void }) {
  const [name, setName] = useState(project || "demo-shop");
  const [msg, setMsg] = useState<string>("");
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const tc = form.get("testcases") as File | null;
    const rq = form.get("requirements") as File | null;
    setBusy(true);
    try {
      const parts: string[] = [];
      if (rq && rq.size) parts.push(`${(await api.upload(name, "requirements", rq)).imported} requirements`);
      if (tc && tc.size) {
        const r = await api.upload(name, "testcases", tc);
        parts.push(`${r.imported} test cases${r.warnings.length ? ` (${r.warnings.length} warnings)` : ""}`);
      }
      setMsg(parts.length ? `Imported ${parts.join(", ")}.` : "Choose at least one file.");
      if (parts.length) onDone(name);
    } catch (err) {
      setMsg(`Import failed: ${(err as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="panel uploader" onSubmit={submit}>
      <h2>Import</h2>
      <label>
        Project
        <input value={name} onChange={(e) => setName(e.target.value)} required />
      </label>
      <label>
        Requirements CSV
        <input type="file" name="requirements" accept=".csv" />
      </label>
      <label>
        TestRail CSV export
        <input type="file" name="testcases" accept=".csv" />
      </label>
      <button type="submit" disabled={busy}>
        {busy ? "Importing…" : "Import"}
      </button>
      {msg && <p className="muted">{msg}</p>}
      <TestRailForm project={name} onDone={onDone} />
    </form>
  );
}

function TestRailForm({ project, onDone }: { project: string; onDone: (p: string) => void }) {
  const [f, setF] = useState({ url: "", user: "", api_key: "", project_id: "", suite_id: "" });
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (k: keyof typeof f) => (e: React.ChangeEvent<HTMLInputElement>) => setF({ ...f, [k]: e.target.value });

  async function go() {
    setBusy(true);
    try {
      const r = await importTestRail(project, {
        url: f.url,
        user: f.user,
        api_key: f.api_key,
        project_id: Number(f.project_id),
        suite_id: f.suite_id ? Number(f.suite_id) : null,
      });
      setMsg(`Imported ${r.imported} test cases${r.warnings.length ? ` (${r.warnings.length} warnings)` : ""}.`);
      onDone(project);
    } catch (err) {
      setMsg(`Import failed: ${(err as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <details>
      <summary>Or import test cases from the TestRail API</summary>
      <label>
        TestRail address
        <input value={f.url} onChange={set("url")} placeholder="https://example.testrail.io" />
      </label>
      <label>
        User
        <input value={f.user} onChange={set("user")} autoComplete="username" />
      </label>
      <label>
        API key (used once, not stored)
        <input type="password" value={f.api_key} onChange={set("api_key")} autoComplete="off" />
      </label>
      <label>
        Project ID
        <input value={f.project_id} onChange={set("project_id")} inputMode="numeric" />
      </label>
      <label>
        Suite ID (optional)
        <input value={f.suite_id} onChange={set("suite_id")} inputMode="numeric" />
      </label>
      <button type="button" onClick={go} disabled={busy || !f.url || !f.user || !f.api_key || !f.project_id}>
        {busy ? "Importing…" : "Import from TestRail"}
      </button>
      {msg && <p className="muted">{msg}</p>}
    </details>
  );
}

function RequirementsTable({ rows }: { rows: RequirementCoverage[] }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Requirement</th>
            <th>Title</th>
            <th>Priority</th>
            <th>Component</th>
            <th>Linked tests</th>
            <th>Coverage</th>
            <th>Last run</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key}>
              <td className="mono">{r.key}</td>
              <td>{r.title}</td>
              <td>{r.priority ?? "—"}</td>
              <td>{r.component || "—"}</td>
              <td className="mono">{r.test_ids.join(", ") || "—"}</td>
              <td>
                {r.test_ids.length ? (
                  <span className="status good">✓ Covered</span>
                ) : (
                  <span className="status critical">✕ No tests</span>
                )}
              </td>
              <td>{r.test_ids.length ? <StatusBadge status={r.last_status ?? "not_run"} /> : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Dashboard({ project, onImported }: { project: string; onImported: (p: string) => void }) {
  const [summary, setSummary] = useState<CoverageSummary | null>(null);
  const [reqs, setReqs] = useState<RequirementCoverage[]>([]);
  const [lastRun, setLastRun] = useState<Run | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!project) return;
    Promise.all([api.coverage(project), api.requirements(project), runsApi.list(project)])
      .then(([s, r, runs]) => {
        setSummary(s);
        setReqs(r);
        setLastRun(runs.find((x) => x.status === "done") ?? null);
        setError("");
      })
      .catch((e) => setError((e as Error).message));
  }, [project]);

  const byPriority = useCallback(
    () => countBars(summary!.test_cases_by_priority, "Test cases"),
    [summary],
  );
  const bySeverity = useCallback(
    () => countBars(summary!.test_cases_by_severity, "Test cases"),
    [summary],
  );
  const matrix = useCallback(() => heatmap(summary!.severity_priority_matrix), [summary]);
  const components = useCallback(
    () => componentBars(summary!.coverage_by_component),
    [summary],
  );

  return (
    <>
      {error && <p className="status critical">✕ {error}</p>}

      {summary && (
        <>
          <section className="kpis">
            <Kpi
              label="Requirement coverage"
              value={pct(summary.requirement_coverage)}
              hint={`${summary.covered_requirements} of ${summary.total_requirements} requirements`}
            />
            <Kpi
              label="Priority-weighted coverage"
              value={pct(summary.weighted_requirement_coverage)}
              hint="Critical ×4, High ×3, Medium ×2, Low ×1"
            />
            <Kpi label="Test cases" value={String(summary.total_test_cases)} hint={`${summary.total_steps} steps`} />
            <Kpi
              label="Coverage gaps"
              value={String(summary.uncovered_requirements.length)}
              hint="requirements without tests"
            />
          </section>

          {lastRun && (
            <section className="kpis">
              <Kpi
                label="Pass rate (last run)"
                value={pct(lastRun.summary.pass_rate)}
                hint={`run #${lastRun.id}: ${lastRun.summary.cases_by_status.failed} failed`}
              />
              <Kpi
                label="Execution coverage"
                value={pct(lastRun.summary.execution_coverage)}
                hint="cases executed in the last run"
              />
              <Kpi
                label="Decided automatically"
                value={pct(lastRun.summary.decided_rate)}
                hint="passed or failed without a human"
              />
              <Kpi
                label="Automated steps"
                value={pct(lastRun.summary.automatability)}
                hint={`of ${lastRun.summary.steps_total} test steps`}
              />
            </section>
          )}

          <section className="grid">
            <div className="panel">
              <h2>Test cases by priority</h2>
              <Chart build={byPriority} label="Bar chart of test cases per priority" />
            </div>
            <div className="panel">
              <h2>Test cases by severity</h2>
              <Chart build={bySeverity} label="Bar chart of test cases per severity" />
            </div>
            <div className="panel">
              <h2>Severity × priority</h2>
              <Chart build={matrix} height={300} label="Heatmap of test cases by severity and priority" />
            </div>
            <div className="panel">
              <h2>Requirement coverage by component</h2>
              <Chart build={components} height={300} label="Stacked bars of covered and uncovered requirements per component" />
            </div>
          </section>

          <section className="panel">
            <h2>Gaps</h2>
            <ul className="gaps">
              <li>
                <span className="status critical">✕ Requirements without tests</span>{" "}
                <span className="mono">{summary.uncovered_requirements.join(", ") || "none"}</span>
              </li>
              <li>
                <span className="status serious">! References to unknown requirements</span>{" "}
                <span className="mono">{summary.orphan_refs.join(", ") || "none"}</span>
              </li>
              <li>
                <span className="status warning">! Test cases without requirement links</span>{" "}
                <span className="mono">{summary.unlinked_test_cases.join(", ") || "none"}</span>
              </li>
            </ul>
          </section>

          <section className="panel">
            <h2>Requirements → tests (from TMS references, status from the last run)</h2>
            <RequirementsTable rows={reqs} />
          </section>
        </>
      )}

      <Uploader project={project} onDone={onImported} />
    </>
  );
}
