// Typed client for the C++ `maxwell` REST API (proxied by Vite under /api).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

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
    checkpoint_dir?: string;
  };
  rollouts_per_s: number;
  tok_per_s: number;
  gen_toks: number;
  policy_ver: number;
  kl_base: number;
  entropy: number;
  clip_frac: number;
  audit_passed: number;
  audit_total: number;
  audit_rollbacks: number;
  checkpoints_saved: number;
  node_faults: number;
  requeued_tasks: number;
  mcs?: { total: number; discovery: number; calibration_f1: number; discipline: number; audit_retention: number };
  stats?: { pushed: number; pending: number; completed: number; sandbox_execs: number; nodes: NodeStat[] };
};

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
  pending: number;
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

export type Trial = TrialRow & { prompt: string; steps: Step[] };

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
  datasets: {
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
  }[];
  trials: TrialRow[];
};

export type HarborRegistry = {
  total_datasets: number;
  local_seatbelt_count: number;
  harbor_container_count: number;
  harbor_cli_installed: boolean;
  datasets: {
    id: string;
    name: string;
    version: string;
    tasks_count: number;
    description: string;
    sandbox_route: "LOCAL_SEATBELT" | "HARBOR_CONTAINER" | string;
  }[];
};

async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} → HTTP ${res.status}`);
  const text = await res.text();
  if (!text) throw new Error(`${path} → empty response`);
  return JSON.parse(text) as T;
}

async function postJSON<T>(path: string, body: unknown = {}): Promise<T> {
  const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!res.ok) throw new Error(`${path} → HTTP ${res.status}`);
  return (await res.json()) as T;
}

const POLL_MS = 2000;
const live = { refetchInterval: POLL_MS, placeholderData: <T,>(prev: T | undefined) => prev };

export const usePipeline = () => useQuery({ queryKey: ["pipeline"], queryFn: () => getJSON<Pipeline>("/api/pipeline"), ...live });
export const useDatasets = () => useQuery({ queryKey: ["datasets"], queryFn: () => getJSON<{ datasets: Dataset[] }>("/api/datasets").then((d) => d.datasets ?? []), ...live });
export const useTasks = () => useQuery({ queryKey: ["tasks"], queryFn: () => getJSON<{ tasks: Task[] }>("/api/tasks").then((d) => d.tasks ?? []), ...live });
export const useJobs = () => useQuery({ queryKey: ["jobs"], queryFn: () => getJSON<{ jobs: Job[] }>("/api/jobs").then((d) => d.jobs ?? []), ...live });
export const useTrials = () => useQuery({ queryKey: ["trials"], queryFn: () => getJSON<{ trials: TrialRow[] }>("/api/trials").then((d) => d.trials ?? []), ...live });
export const useEvals = () => useQuery({ queryKey: ["evals"], queryFn: () => getJSON<Evals>("/api/evals"), ...live });
export const useHarborRegistry = () => useQuery({ queryKey: ["harbor-registry"], queryFn: () => getJSON<HarborRegistry>("/api/harbor/registry"), staleTime: 60_000 });
export const useTrial = (id: string | null) =>
  useQuery({ queryKey: ["trial", id], queryFn: () => getJSON<Trial>(`/api/trials/${encodeURIComponent(id ?? "")}`), enabled: !!id });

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
export const useRunAllEvals = () => useAction<{ n: number; route: string }, { ok?: boolean }>("/api/evals/run_all");
