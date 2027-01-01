import { Brain, Database, Target } from "lucide-react";
import { useMemo, useState } from "react";

import { ConfirmAction } from "@/components/app/confirm-action";
import { EmptyState, ErrorState, HintHead, LoadingState, Meter, Metric, PageHeader, SearchInput, tone } from "@/components/app/common";
import { HINTS, Reward, TrialsTable } from "@/components/app/trials-table";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useEvals, useHarborRegistry, useRunAllEvals, useRunEval, type Evals, type HarborRegistry } from "@/lib/api";
import { duration, num, pct } from "@/lib/format";

export function EvalsPage() {
  const evals = useEvals();
  const [tab, setTab] = useState("results");
  const e = evals.data;

  return (
    <div className="space-y-5">
      <PageHeader title="Evals" />
      {evals.isError && !e ? (
        <ErrorState message={evals.error.message} onRetry={() => void evals.refetch()} />
      ) : (
        <>
          <div className="grid gap-2 sm:grid-cols-3">
            <Metric
              icon={Target}
              label="Pass rate"
              hint="Held-out agentic benchmarks run at temperature 0 on the EVAL lane — results never feed back into training."
              value={pct(e?.summary.overall_pass_rate, 1)}
              detail={`${num(e?.summary.total_passed)} of ${num(e?.summary.total_trials)} trials passed`}
              loading={!e}
            />
            <Metric icon={Database} label="Benchmarks evaluated" value={num(e?.summary.datasets_count)} detail="Datasets with at least one eval trial" loading={!e} />
            <Metric
              icon={Brain}
              label="Eval meta-cognition score"
              value={num(e?.summary.mcs, 1)}
              unit="/ 100"
              detail={`Discovery ${num(e?.summary.discovery)} · Calibration ${num(e?.summary.calibration_f1)} · Discipline ${num(e?.summary.discipline)}`}
              loading={!e}
            />
          </div>

          <Tabs value={tab} onValueChange={setTab} className="gap-4">
            <TabsList>
              <TabsTrigger value="results">Results</TabsTrigger>
              <TabsTrigger value="run">Run benchmarks</TabsTrigger>
              <TabsTrigger value="trials">Trials</TabsTrigger>
            </TabsList>
            <TabsContent value="results">{e ? <Results evals={e} onRun={() => setTab("run")} /> : <LoadingState />}</TabsContent>
            <TabsContent value="run"><Registry /></TabsContent>
            <TabsContent value="trials">{e ? <EvalTrials evals={e} /> : <LoadingState />}</TabsContent>
          </Tabs>
        </>
      )}
    </div>
  );
}

function Results({ evals, onRun }: { evals: Evals; onRun: () => void }) {
  if (!evals.datasets.length)
    return <EmptyState message="No benchmark results yet." action={<Button size="sm" variant="secondary" onClick={onRun}>Run a benchmark</Button>} />;
  const rows = [...evals.datasets].sort((a, b) => b.pass_rate - a.pass_rate || a.dataset.localeCompare(b.dataset));
  return (
    <Table>
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead>Benchmark</TableHead>
          <TableHead className="w-[240px]">Pass rate</TableHead>
          <HintHead hint={HINTS.holdout} className="text-right">Holdout</HintHead>
          <HintHead hint={HINTS.reward} className="text-right">Reward</HintHead>
          <TableHead className="text-right">Turns</TableHead>
          <TableHead className="text-right">Duration</TableHead>
          <HintHead hint="Overconfident (claimed success but failed) / gave up (answered UNKNOWN on a solvable task)." className="text-right">Miscalibrated</HintHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r) => (
          <TableRow key={r.dataset}>
            <TableCell className="font-medium">{r.dataset}</TableCell>
            <TableCell>
              <div className="flex items-center gap-3">
                <Meter value={r.pass_rate * 100} tone="success" />
                <span className="w-24 shrink-0 text-right text-xs tabular-nums">
                  {pct(r.pass_rate)} <span className="text-muted-foreground">· {r.passed}/{r.total}</span>
                </span>
              </div>
            </TableCell>
            <TableCell className="text-right tabular-nums">{pct(r.avg_frac)}</TableCell>
            <TableCell className="text-right"><Reward value={r.avg_reward} /></TableCell>
            <TableCell className="text-right tabular-nums">{num(r.avg_turns, 1)}</TableCell>
            <TableCell className="text-right tabular-nums text-muted-foreground">{duration(r.avg_wall_s)}</TableCell>
            <TableCell className="text-right tabular-nums text-muted-foreground">{r.overconf + r.underconf ? `${r.overconf} / ${r.underconf}` : "—"}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

const ROUTES: Record<string, { label: string; hint: string; className?: string }> = {
  LOCAL_SEATBELT: { label: "Local sandbox", hint: "Runs directly on the cluster in a macOS sandbox-exec jail — fastest path.", className: tone.success },
  HARBOR_CONTAINER: { label: "Container", hint: "Needs a container runtime; dispatched through the Harbor CLI." },
};

function Registry() {
  const reg = useHarborRegistry();
  const run = useRunEval();
  const runAll = useRunAllEvals();
  const [q, setQ] = useState("");
  const [route, setRoute] = useState("all");
  const [n, setN] = useState("10");
  const [queued, setQueued] = useState<Set<string>>(new Set());

  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (reg.data?.datasets ?? []).filter(
      (d) => (route === "all" || d.sandbox_route === route) && (!needle || `${d.name} ${d.description}`.toLowerCase().includes(needle)),
    );
  }, [reg.data, q, route]);

  if (reg.isError && !reg.data) return <ErrorState message={reg.error.message} onRetry={() => void reg.refetch()} />;
  if (!reg.data) return <LoadingState />;
  const r: HarborRegistry = reg.data;

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-wrap items-center gap-2">
          <SearchInput value={q} onChange={setQ} placeholder={`Search ${r.total_datasets} benchmarks`} />
          <Select value={route} onValueChange={setRoute}>
            <SelectTrigger className="h-8 w-[160px] text-xs"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All sandboxes</SelectItem>
              <SelectItem value="LOCAL_SEATBELT">Local sandbox ({r.local_seatbelt_count})</SelectItem>
              <SelectItem value="HARBOR_CONTAINER">Container ({r.harbor_container_count})</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="flex items-center gap-2">
          <Select value={n} onValueChange={setN}>
            <SelectTrigger className="h-8 w-[150px] text-xs"><SelectValue /></SelectTrigger>
            <SelectContent>
              {["5", "10", "25"].map((v) => (
                <SelectItem key={v} value={v}>{v} tasks per benchmark</SelectItem>
              ))}
            </SelectContent>
          </Select>
          <ConfirmAction
            trigger={<Button size="sm" disabled={runAll.isPending}>{runAll.isPending ? "Queuing…" : "Run all local"}</Button>}
            title={`Run all ${r.local_seatbelt_count} local benchmarks?`}
            description={<p>Samples {n} random tasks from every benchmark that runs in the local sandbox and queues them on the EVAL lane (≈{num(r.local_seatbelt_count * Number(n))} rollouts).</p>}
            confirmLabel="Run all"
            onConfirm={() => runAll.mutate({ n: Number(n), route: "LOCAL_SEATBELT" })}
          />
        </div>
      </div>

      {!rows.length ? (
        <EmptyState message="No benchmarks match." />
      ) : (
        <Table viewportRows={12} rowHeight={49}>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>Benchmark</TableHead>
              <TableHead className="text-right">Tasks</TableHead>
              <HintHead hint="Where the benchmark's tasks execute.">Sandbox</HintHead>
              <TableHead>Description</TableHead>
              <TableHead className="w-20" />
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((d) => {
              const rt = ROUTES[d.sandbox_route] ?? { label: d.sandbox_route, hint: "" };
              const id = d.id || `${d.name}@${d.version}`;
              const isQueued = queued.has(id);
              return (
                <TableRow key={id}>
                  <TableCell className="whitespace-nowrap font-medium">
                    {d.name}
                    <span className="ml-1.5 font-normal text-muted-foreground">{d.version}</span>
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{num(d.tasks_count)}</TableCell>
                  <TableCell>
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <Badge variant="secondary" className={`cursor-default whitespace-nowrap ${rt.className ?? ""}`}>{rt.label}</Badge>
                      </TooltipTrigger>
                      <TooltipContent className="max-w-64">{rt.hint}</TooltipContent>
                    </Tooltip>
                  </TableCell>
                  <TableCell className="max-w-[420px] truncate text-muted-foreground" title={d.description}>{d.description}</TableCell>
                  <TableCell className="text-right">
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={isQueued}
                      onClick={() => {
                        run.mutate({ dataset: id, n: Number(n) });
                        setQueued((s) => new Set(s).add(id));
                      }}
                    >
                      {isQueued ? "Queued" : `Run ${n}`}
                    </Button>
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}
    </div>
  );
}

function EvalTrials({ evals }: { evals: Evals }) {
  const [ds, setDs] = useState("all");
  const rows = ds === "all" ? evals.trials : evals.trials.filter((t) => t.dataset === ds);
  return (
    <div className="space-y-4">
      <Select value={ds} onValueChange={setDs}>
        <SelectTrigger className="h-8 w-[260px] text-xs"><SelectValue /></SelectTrigger>
        <SelectContent>
          <SelectItem value="all">All benchmarks ({evals.trials.length})</SelectItem>
          {evals.datasets.map((d) => (
            <SelectItem key={d.dataset} value={d.dataset}>{d.dataset} · {d.passed}/{d.total} passed</SelectItem>
          ))}
        </SelectContent>
      </Select>
      <TrialsTable trials={rows} empty="No eval trials yet." />
    </div>
  );
}
