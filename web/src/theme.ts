// Chart colours are read from CSS custom properties so light/dark switch in one place.
export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function chartTheme() {
  return {
    surface: cssVar("--surface-1"),
    text: cssVar("--text-primary"),
    textMuted: cssVar("--text-secondary"),
    grid: cssVar("--grid"),
    series1: cssVar("--series-1"),
    series2: cssVar("--series-2"),
    seq: [cssVar("--seq-100"), cssVar("--seq-300"), cssVar("--seq-450"), cssVar("--seq-600")],
  };
}

export function isDark(): boolean {
  const forced = document.documentElement.dataset.theme;
  if (forced) return forced === "dark";
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}
