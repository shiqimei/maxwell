// Typed client for the C++ `maxwell` REST API (proxied by Vite under /api).
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

export type NodeStat = {
  name: string;
  eps: number;
  avgB: number;
  maxB: number;
  util_pct: number;
  prefill_s: number;
  decode_s: number;
  gen_toks: number;
};

export type Pipeline = {
  status: "running" | "idle" | string;
  server?: {
    online: boolean;
    host: string;
    http_port: number;
    tcp_port: number;
    uptime_s: number;
    model: string;
    sandbox: string;
    workers_total: number;
    workers_healthy: number;
  };
  /** Lifetime averages (completed ÷ uptime). */
  rollouts_per_s: number;
  tok_per_s: number;
  /** Trailing-window rates; absent on servers older than the history sampler. */
  rollouts_per_s_recent?: number;
  tok_per_s_recent?: number;
  rate_window_s?: number;
  gen_toks: number;
  policy_ver: number;
  kl_base: number;
  entropy: number;
  audit_passed: number;
  audit_total: number;
  audit_rollbacks: number;
  node_faults: number;
  requeued_tasks: number;
  mcs?: { total: number; discovery: number; calibration_f1: number; discipline: number; audit_retention: number };
  stats?: { pushed: number; pending: number; completed: number; sandbox_execs: number; nodes: NodeStat[] };
};

export type HistorySample = { t_ms: number; rollouts_per_s: number; tok_per_s: number; completed: number; pending: number };

export type Dataset = {
  name: string;
  trials: number;
  solvable: number;
  underdetermined: number;
  pass_rate: number;
  avg_reward: number;
  avg_turns: number;
  overconf: number;
  underconf: number;
  curriculum_band: string;
};

export type Task = {
  task_id: string;
  dataset: string;
  is_solvable: boolean;
  trials: number;
  pass_rate: number;
  avg_reward: number;
  avg_turns: number;
  policy_ver: number;
};

export type Job = {
  job_id: string;
  name: string;
  status: string;
  completed: number;
  total: number;
  rollouts_per_s: number;
  policy_ver: number;
  mcs: number;
  audit: string;
  elapsed_s: number;
};

export type TrialRow = {
  trial_id: string;
  task_id?: string;
  dataset: string;
  node: string;
  policy_ver: number;
  turns: number;
  steps_count?: number;
  has_transcript?: boolean;
  passed: boolean;
  frac: number;
  reward: number;
  is_solvable: boolean;
  is_eval?: boolean;
  unique_probes: number;
  verified: boolean;
  pivoted?: boolean;
  said_done?: boolean;
  said_unknown?: boolean;
  overconf: boolean;
  underconf: boolean;
  stalled?: boolean;
  wall_s: number;
  n_toks?: number;
  ts_ms?: number;
};

export type Step = {
  turn: number;
  assistant: string;
  bash_cmd: string;
  exit_code: number;
  stdout: string;
  stderr: string;
  exec_ms: number;
};

export type Trial = TrialRow & { prompt: string; steps: Step[]; group_size?: number };

export type Outcome = "all" | "passed" | "failed" | "overconf" | "underconf" | "stalled" | "verified";
export type SortKey = "ts" | "reward" | "wall" | "turns" | "frac" | "dataset";

export type TrialQuery = {
  offset?: number;
  limit?: number;
  q?: string;
  outcome?: Outcome;
  dataset?: string;
  group?: string;
  lane?: "train" | "eval";
  transcript?: boolean;
  sort?: SortKey;
  dir?: "asc" | "desc";
};

export type TrialPage = {
  total: number;
  offset: number;
  limit: number;
  retained?: number;
  counts?: Partial<Record<Outcome, number>>;
  trials: TrialRow[];
};

export type EvalDataset = {
  dataset: string;
  total: number;
  passed: number;
  pass_rate: number;
  avg_frac: number;
  avg_reward: number;
  avg_turns: number;
  avg_wall_s: number;
  overconf: number;
  underconf: number;
  policy_ver: number;
};

export type Evals = {
  summary: {
    total_trials: number;
    total_passed: number;
    overall_pass_rate: number;
    datasets_count: number;
    mcs: number;
    discovery: number;
    calibration_f1: number;
    discipline: number;
  };
  datasets: EvalDataset[];
};

export type HarborRegistry = {
  total_datasets: number;
  local_seatbelt_count: number;
  harbor_container_count: number;
  datasets: {
    id: string;
    name: string;
    version: string;
    tasks_count: number;
    description: string;
    sandbox_route: "LOCAL_SEATBELT" | "HARBOR_CONTAINER" | string;
  }[];
};

async function getJSON<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(path, { signal });
  if (!res.ok) throw new Error(`${path.split("?")[0]} → HTTP ${res.status}`);
  const text = await res.text();
  if (!text) throw new Error(`${path.split("?")[0]} → empty response`);
  return JSON.parse(text) as T;
}

async function postJSON<T>(path: string, body: unknown = {}): Promise<T> {
  const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!res.ok) throw new Error(`${path} → HTTP ${res.status}`);
  return (await res.json()) as T;
}

// react-query pauses refetchInterval while the tab is hidden (refetchIntervalInBackground defaults to false).
const live = (ms = 2000) => ({ refetchInterval: ms });

export const usePipeline = () => useQuery({ queryKey: ["pipeline"], queryFn: ({ signal }) => getJSON<Pipeline>("/api/pipeline", signal), ...live() });
export const useDatasets = () => useQuery({ queryKey: ["datasets"], queryFn: ({ signal }) => getJSON<{ datasets: Dataset[] }>("/api/datasets", signal).then((d) => d.datasets ?? []), ...live(4000) });
export const useTasks = () => useQuery({ queryKey: ["tasks"], queryFn: ({ signal }) => getJSON<{ tasks: Task[] }>("/api/tasks", signal).then((d) => d.tasks ?? []), ...live(4000) });
export const useJobs = () => useQuery({ queryKey: ["jobs"], queryFn: ({ signal }) => getJSON<{ jobs: Job[] }>("/api/jobs", signal).then((d) => d.jobs ?? []), ...live() });
export const useEvals = () => useQuery({ queryKey: ["evals"], queryFn: ({ signal }) => getJSON<Evals>("/api/evals?trials=0", signal), ...live(5000) });
export const useHarborRegistry = () => useQuery({ queryKey: ["harbor-registry"], queryFn: ({ signal }) => getJSON<HarborRegistry>("/api/harbor/registry", signal), staleTime: 60_000 });

/** Server history of rates; null when the API predates /api/pipeline/history. */
export const usePipelineHistory = () =>
  useQuery({
    queryKey: ["pipeline-history"],
    queryFn: async ({ signal }) => {
      const res = await fetch("/api/pipeline/history", { signal });
      if (res.status === 404) return null;
      const text = await res.text();
      return text ? (JSON.parse(text) as { interval_ms: number; samples: HistorySample[] }) : null;
    },
    ...live(4000),
  });

function toSearch(q: TrialQuery) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(q)) {
    if (v === undefined || v === "" || v === false || (k === "outcome" && v === "all")) continue;
    p.set(k, v === true ? "1" : String(v));
  }
  return p.toString();
}

/**
 * Server-side filtered/sorted/paged trials. Falls back to client-side paging when the API is older
 * than the paged endpoint (responses without `total`).
 */
export const useTrialPage = (q: TrialQuery, opts: { enabled?: boolean; interval?: number } = {}) =>
  useQuery({
    queryKey: ["trials", q],
    enabled: opts.enabled ?? true,
    queryFn: async ({ signal }): Promise<TrialPage> => {
      const d = await getJSON<Partial<TrialPage> & { trials: TrialRow[] }>(`/api/trials?${toSearch(q)}`, signal);
      if (typeof d.total === "number") return d as TrialPage;
      const rows = d.trials ?? [];
      const off = q.offset ?? 0;
      const lim = q.limit ?? 200;
      return { total: rows.length, offset: off, limit: lim, trials: rows.slice(off, off + lim) };
    },
    ...live(opts.interval ?? 3000),
    // Switching tab/filter/page keeps the previous page on screen until the new one arrives (no layout collapse).
    placeholderData: keepPreviousData,
  });

export const useTrial = (id: string | null) =>
  useQuery({ queryKey: ["trial", id], queryFn: ({ signal }) => getJSON<Trial>(`/api/trials/${encodeURIComponent(id ?? "")}`, signal), enabled: !!id, staleTime: 30_000 });

function useAction<TBody, TRes>(path: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: TBody) => postJSON<TRes>(path, body),
    onSettled: () => void qc.invalidateQueries(),
  });
}

export const useStartJob = () => useAction<Record<string, never>, { ok: boolean; job_id?: string; enqueued?: number; error?: string }>("/api/jobs/start");
export const useClearQueue = () => useAction<Record<string, never>, { ok?: boolean; cleared?: number }>("/api/queue/clear");
export const useRunEval = () => useAction<{ dataset: string; n: number }, { ok: boolean }>("/api/evals/run");
export const useRunAllEvals = () => useAction<{ n: number; route: string }, { ok?: boolean; enqueued?: number }>("/api/evals/run_all");

// ---- Checkpoints: git-style history of the LoRA adapter trained on top of the frozen base model ----
export type CheckpointStatus = "base" | "checkpoint" | "active" | "snapshot" | "rolled_back" | (string & {});
export type Checkpoint = {
  id: string;
  parent_id: string;
  branch: string;
  sha: string;
  size_kb: number;
  loss: number;
  kl_base: number;
  entropy: number;
  audit_passed: number;
  audit_total: number;
  status: CheckpointStatus;
  note: string;
  is_head: boolean;
  ts_ms: number;
};
export type CheckpointBranch = { name: string; head: string; active: boolean };
export type CheckpointTree = {
  head: string;
  branch: string;
  base_model: string;
  base_size_mb: number;
  branches?: CheckpointBranch[];
  nodes: Checkpoint[];
};
type CheckpointResult = { ok?: boolean; id?: string; head?: string; branch?: string; sync_ms?: number; error?: string };

export const useCheckpoints = () =>
  useQuery({ queryKey: ["checkpoints"], queryFn: ({ signal }) => getJSON<CheckpointTree>("/api/checkpoints", signal), ...live(4000) });
/** Snapshot the adapter currently being trained onto `branch`. */
export const useSaveCheckpoint = () => useAction<{ branch: string; message: string }, CheckpointResult>("/api/checkpoints/commit");
/** Load a checkpoint into the trainer and every worker (and optionally switch branch). */
export const useLoadCheckpoint = () => useAction<{ id: string; branch?: string }, CheckpointResult>("/api/checkpoints/checkout");
/** Start a new branch from a checkpoint and make it live. */
export const useBranchCheckpoint = () => useAction<{ name: string; from: string }, CheckpointResult>("/api/checkpoints/branch");
