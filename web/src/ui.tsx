import type { EChartsOption } from "echarts";

import { chartTheme, cssVar } from "./theme";

export const pct = (v: number | null | undefined) =>
  v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`;

export function Kpi({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {hint && <div className="kpi-hint">{hint}</div>}
    </div>
  );
}

// Status is never colour-only: every badge carries an icon and a label.
export const STATUS_META: Record<string, { icon: string; label: string; cls: string; color: string }> =
  {
    passed: { icon: "✓", label: "Passed", cls: "good", color: "--good" },
    failed: { icon: "✕", label: "Failed", cls: "critical", color: "--critical" },
    error: { icon: "⚠", label: "Error", cls: "serious", color: "--serious" },
    needs_review: { icon: "!", label: "Needs review", cls: "warning", color: "--warning" },
    manual_check: { icon: "◔", label: "Manual check", cls: "muted", color: "--neutral" },
    skipped: { icon: "–", label: "Skipped", cls: "muted", color: "--grid" },
    not_run: { icon: "○", label: "Not run", cls: "muted", color: "--grid" },
    queued: { icon: "…", label: "Queued", cls: "muted", color: "--grid" },
    running: { icon: "▶", label: "Running", cls: "muted", color: "--grid" },
    done: { icon: "✓", label: "Done", cls: "good", color: "--good" },
  };

export function StatusBadge({ status }: { status: string | null | undefined }) {
  if (!status) return <span className="muted">—</span>;
  const m = STATUS_META[status] ?? { icon: "?", label: status, cls: "muted" };
  return (
    <span className={`status ${m.cls}`}>
      {m.icon} {m.label}
    </span>
  );
}

export function baseOption(): EChartsOption {
  const t = chartTheme();
  return {
    backgroundColor: "transparent",
    textStyle: { color: t.textMuted, fontFamily: "inherit" },
    grid: { left: 8, right: 16, top: 16, bottom: 8, containLabel: true },
    tooltip: {
      backgroundColor: t.surface,
      borderColor: t.grid,
      textStyle: { color: t.text },
    },
  };
}

/** Horizontal stacked bars: one bar per category, one segment per status. */
export function statusStack(
  rows: Record<string, Record<string, number>>,
  statuses: string[],
): EChartsOption {
  const t = chartTheme();
  const cats = Object.keys(rows);
  const used = statuses.filter((s) => cats.some((c) => rows[c][s]));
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
      data: cats,
      inverse: true,
      axisTick: { show: false },
      axisLine: { lineStyle: { color: t.grid } },
      axisLabel: { color: t.textMuted },
    },
    series: used.map((s) => ({
      name: STATUS_META[s]?.label ?? s,
      type: "bar",
      stack: "status",
      barMaxWidth: 22,
      data: cats.map((c) => rows[c][s] || null),
      itemStyle: { color: cssVar(STATUS_META[s]?.color ?? "--grid"), borderColor: t.surface, borderWidth: 1 },
    })),
  };
}
