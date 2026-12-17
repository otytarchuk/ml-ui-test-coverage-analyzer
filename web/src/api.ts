export type Priority = "Critical" | "High" | "Medium" | "Low";

export interface CoverageSummary {
  total_requirements: number;
  covered_requirements: number;
  requirement_coverage: number;
  weighted_requirement_coverage: number;
  total_test_cases: number;
  total_steps: number;
  test_cases_by_priority: Record<string, number>;
  test_cases_by_severity: Record<string, number>;
  severity_priority_matrix: Record<string, Record<string, number>>;
  coverage_by_component: Record<string, { covered: number; total: number }>;
  uncovered_requirements: string[];
  orphan_refs: string[];
  unlinked_test_cases: string[];
}

export interface RequirementCoverage {
  key: string;
  title: string;
  priority: Priority | null;
  component: string;
  test_ids: string[];
  last_status: string | null;
}

export interface ImportResponse {
  imported: number;
  warnings: string[];
}

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

const enc = encodeURIComponent;

export const api = {
  projects: () => getJson<string[]>("/api/projects"),
  coverage: (p: string) => getJson<CoverageSummary>(`/api/projects/${enc(p)}/coverage`),
  requirements: (p: string) =>
    getJson<RequirementCoverage[]>(`/api/projects/${enc(p)}/requirements`),
  async upload(p: string, kind: "testcases" | "requirements", file: File) {
    const body = new FormData();
    body.append("file", file);
    const res = await fetch(`/api/projects/${enc(p)}/import/${kind}`, { method: "POST", body });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return (await res.json()) as ImportResponse;
  },
};

export type RunStatus = "queued" | "running" | "done" | "error";
export type CaseStatus =
  | "passed"
  | "failed"
  | "needs_review"
  | "manual_check"
  | "error"
  | "skipped";

export interface RunSummary {
  cases_total: number;
  cases_by_status: Record<CaseStatus, number>;
  pass_rate: number | null;
  decided_rate: number;
  automatability: number;
  steps_total: number;
  steps_by_status: Record<CaseStatus, number>;
  by_priority: Record<string, Record<CaseStatus, number>>;
  execution_coverage: number;
}

export interface Run {
  id: number;
  status: RunStatus;
  base_url: string;
  parser: string;
  grounder: string;
  threshold: number | null;
  margin: number | null;
  total_cases: number;
  finished_cases: number;
  error: string;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  summary: RunSummary;
}

export interface Scored {
  tca_id: string;
  description: string;
  score: number;
  selector: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ActionResult {
  action: { type: string; target: string; value: string; context: string; url: string; raw: string };
  status: CaseStatus;
  confidence: number | null;
  margin: number | null;
  selector: string;
  element: string;
  ranked: Scored[];
  source: string;
  error: string;
}

export interface AssertionResult {
  assertion: { type: string; text: string; target: string; value: string; raw: string };
  status: CaseStatus;
  actual: string;
  confidence: number | null;
  error: string;
}

export interface StepRun {
  phase: "precondition" | "step";
  idx: number;
  action_text: string;
  expected_text: string;
  status: CaseStatus;
  actions: ActionResult[];
  assertions: AssertionResult[];
  screenshot: string;
  duration_ms: number;
}

export interface CaseRun {
  external_id: string;
  title: string;
  priority: string | null;
  severity: string | null;
  status: CaseStatus;
  duration_ms: number;
  error: string;
  trace: string;
  steps: StepRun[] | null;
}

export interface RunDetail extends Run {
  cases: CaseRun[];
}

export const runsApi = {
  list: (p: string) => getJson<Run[]>(`/api/projects/${enc(p)}/runs`),
  get: (id: number) => getJson<RunDetail>(`/api/runs/${id}`),
  caseRun: (id: number, caseId: string) =>
    getJson<CaseRun>(`/api/runs/${id}/cases/${enc(caseId)}`),
  async start(p: string, cases?: string[]) {
    const res = await fetch(`/api/projects/${enc(p)}/runs`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(cases?.length ? { cases } : {}),
    });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return (await res.json()) as Run;
  },
};

export const artifactUrl = (path: string) => `/api/artifacts/${path}`;

export interface ReviewItem {
  run_id: number;
  case: string;
  title: string;
  phase: string;
  step: number;
  action: number;
  step_text: string;
  kind: string;
  target: string;
  context: string;
  error: string;
  screenshot: string;
  url_path: string;
  candidates: Scored[];
  answer: string | null;
}

export interface Label {
  id: number;
  case: string;
  step_text: string;
  target: string;
  selector: string;
  description: string;
}

export const reviewApi = {
  queue: (p: string) => getJson<ReviewItem[]>(`/api/projects/${enc(p)}/review`),
  labels: (p: string) => getJson<Label[]>(`/api/projects/${enc(p)}/labels`),
  async answer(p: string, item: ReviewItem, tcaId: string) {
    const res = await fetch(`/api/projects/${enc(p)}/review`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        run_id: item.run_id,
        case: item.case,
        phase: item.phase,
        step: item.step,
        action: item.action,
        tca_id: tcaId,
      }),
    });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return (await res.json()) as Label;
  },
  async forget(p: string, id: number) {
    const res = await fetch(`/api/projects/${enc(p)}/labels/${id}`, { method: "DELETE" });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  },
};

export type LinkSource = "tms" | "accepted" | "suggested";

export interface TraceLink {
  requirement: string;
  case: string;
  source: LinkSource;
  score: number | null;
  doubtful: boolean;
}

export interface TraceMatrix {
  linker: string;
  threshold: number;
  requirements: {
    key: string;
    title: string;
    priority: Priority | null;
    component: string;
    covered: boolean;
    status: string | null;
  }[];
  cases: { id: string; title: string; section: string; status: string | null }[];
  links: TraceLink[];
  rejected: TraceLink[];
  summary: {
    requirements: number;
    covered: number;
    covered_with_suggestions: number;
    suggested_links: number;
    doubtful_links: number;
    unlinked_cases: number;
  };
}

async function send(url: string, method: string, body?: unknown) {
  const res = await fetch(url, {
    method,
    headers: body ? { "content-type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  return res.status === 204 ? null : res.json();
}

export const traceApi = {
  matrix: (p: string) => getJson<TraceMatrix>(`/api/projects/${enc(p)}/trace`),
  decide: (p: string, requirement: string, caseId: string, status: "accepted" | "rejected") =>
    send(`/api/projects/${enc(p)}/trace/links`, "PUT", { requirement, case: caseId, status }),
  undo: (p: string, requirement: string, caseId: string) =>
    send(
      `/api/projects/${enc(p)}/trace/links?requirement=${enc(requirement)}&case=${enc(caseId)}`,
      "DELETE",
    ),
  exportUrl: (p: string, kind: "xlsx" | "html") => `/api/projects/${enc(p)}/trace/export.${kind}`,
};

export interface TestRailImport {
  url: string;
  user: string;
  api_key: string;
  project_id: number;
  suite_id?: number | null;
}

export const importTestRail = (p: string, body: TestRailImport) =>
  send(`/api/projects/${enc(p)}/import/testrail`, "POST", body) as Promise<ImportResponse>;

export interface PriorityReason {
  label: string;
  value: string;
  contribution: number;
}

export interface FieldSuggestion {
  field: "priority" | "severity";
  current: string | null;
  suggested: string;
  confidence: number | null;
  current_probability: number | null;
  probabilities: Record<string, number>;
  flag: "missing" | "suspicious";
  reasons: PriorityReason[];
  decision: "accepted" | "rejected" | null;
  decided_value: string | null;
}

export interface CaseSuggestions {
  case: string;
  title: string;
  section: string;
  priority: string | null;
  severity: string | null;
  suggestions: FieldSuggestion[];
}

export interface PriorityReport {
  model: string;
  explained: boolean;
  cases: number;
  open_missing: number;
  open_suspicious: number;
  accepted: number;
  rejected: number;
  items: CaseSuggestions[];
}

export interface FailureGroup {
  id: number;
  label: string;
  kind: string;
  step: string;
  size: number;
  members: { case: string; title: string; status: string; step: string; summary: string; screenshot: string }[];
  earlier_runs: number[];
}

export interface FailureGroups {
  run_id: number;
  clusterer: string;
  failures: number;
  groups: FailureGroup[];
}

export const analyticsApi = {
  priorities: (p: string) => getJson<PriorityReport>(`/api/projects/${enc(p)}/priorities`),
  decide: (p: string, caseId: string, field: string, status: "accepted" | "rejected", value: string) =>
    send(`/api/projects/${enc(p)}/priorities/decisions`, "PUT", { case: caseId, field, status, value }),
  undo: (p: string, caseId: string, field: string) =>
    send(`/api/projects/${enc(p)}/priorities/decisions?case=${enc(caseId)}&field=${enc(field)}`, "DELETE"),
  failureGroups: (runId: number) => getJson<FailureGroups>(`/api/runs/${runId}/failure-groups`),
};
