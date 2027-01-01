import { Brain, ChevronRight, Database, Target } from "lucide-react";
import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";

import { ConfirmAction } from "@/components/app/confirm-action";
import { EmptyState, ErrorState, HintHead, LoadingState, Meter, Metric, PageHeader, Pagination, SearchInput, tone } from "@/components/app/common";
import { Reward, TrialsTable } from "@/components/app/trials-table";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useEvals, useHarborRegistry, useRunAllEvals, useRunEval, useTrialPage, type Evals, type HarborRegistry, type SortKey } from "@/lib/api";
import { duration, num, pct } from "@/lib/format";
import { useI18n, type Key } from "@/lib/i18n";

export function EvalsPage() {
  const { t } = useI18n();
  const evals = useEvals();
  const [tab, setTab] = useState("results");
  const e = evals.data;

  return (
    <div className="space-y-5">
      <PageHeader title={t("nav.evals")} />
      {evals.isError && !e ? (
        <ErrorState message={evals.error.message} onRetry={() => void evals.refetch()} />
      ) : (
        <>
          <div className="grid gap-2 sm:grid-cols-3">
            <Metric
              icon={Target}
              label={t("ev.passRate")}
              hint={t("ev.passRateHint")}
              value={pct(e?.summary.overall_pass_rate, 1)}
              detail={t("ev.passDetail", { p: num(e?.summary.total_passed), t: num(e?.summary.total_trials) })}
              loading={!e}
            />
            <Metric icon={Database} label={t("ev.benchmarks")} value={num(e?.summary.datasets_count)} detail={t("ev.benchmarksDetail")} loading={!e} />
            <Metric
              icon={Brain}
              label={t("ev.mcs")}
              hint={t("ov.mcsHint")}
              value={num(e?.summary.mcs, 1)}
              unit="/ 100"
              detail={t("ov.mcsDetail", { d: num(e?.summary.discovery), c: num(e?.summary.calibration_f1), x: num(e?.summary.discipline) })}
              loading={!e}
            />
          </div>

          <Tabs value={tab} onValueChange={setTab} className="gap-4">
            <TabsList>
              <TabsTrigger value="results">{t("ev.results")}</TabsTrigger>
              <TabsTrigger value="run">{t("ev.run")}</TabsTrigger>
              <TabsTrigger value="trials">{t("ev.trials")}</TabsTrigger>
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
  const { t } = useI18n();
  const navigate = useNavigate();
  if (!evals.datasets.length) return <EmptyState message={t("ev.noResults")} action={<Button size="sm" variant="secondary" onClick={onRun}>{t("ev.runOne")}</Button>} />;
  const rows = [...evals.datasets].sort((a, b) => b.pass_rate - a.pass_rate || a.dataset.localeCompare(b.dataset));
  return (
    <Table>
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead>{t("col.benchmark")}</TableHead>
          <TableHead className="w-[240px]">{t("col.passRate")}</TableHead>
          <HintHead hint={t("hint.holdout")} className="text-right">{t("col.holdout")}</HintHead>
          <HintHead hint={t("hint.reward")} className="text-right">{t("col.reward")}</HintHead>
          <TableHead className="text-right">{t("col.turns")}</TableHead>
          <TableHead className="text-right">{t("col.duration")}</TableHead>
          <HintHead hint={t("hint.miscal")} className="text-right">{t("col.miscalibrated")}</HintHead>
          <TableHead className="w-6" />
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r) => (
          <TableRow key={r.dataset} className="group cursor-pointer" onClick={() => navigate(`/trials?dataset=${encodeURIComponent(r.dataset)}&lane=eval`)}>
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
            <TableCell className="w-6 pr-0 text-muted-foreground/0 transition-colors group-hover:text-muted-foreground"><ChevronRight className="size-4" /></TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

const ROUTES: Record<string, { label: Key; hint: Key; className?: string }> = {
  LOCAL_SEATBELT: { label: "ev.local", hint: "ev.localHint", className: tone.success },
  HARBOR_CONTAINER: { label: "ev.container", hint: "ev.containerHint" },
};

function Registry() {
  const { t } = useI18n();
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
          <SearchInput value={q} onChange={setQ} placeholder={t("ev.searchN", { n: r.total_datasets })} delay={0} />
          <Select value={route} onValueChange={setRoute}>
            <SelectTrigger className="h-8 w-[170px] text-xs"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{t("ev.allSandboxes")}</SelectItem>
              <SelectItem value="LOCAL_SEATBELT">{t("ev.local")} ({r.local_seatbelt_count})</SelectItem>
              <SelectItem value="HARBOR_CONTAINER">{t("ev.container")} ({r.harbor_container_count})</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="flex items-center gap-2">
          <Select value={n} onValueChange={setN}>
            <SelectTrigger className="h-8 w-[160px] text-xs"><SelectValue /></SelectTrigger>
            <SelectContent>
              {["5", "10", "25"].map((v) => (
                <SelectItem key={v} value={v}>{t("ev.perBenchmark", { n: v })}</SelectItem>
              ))}
            </SelectContent>
          </Select>
          <ConfirmAction
            trigger={<Button size="sm" disabled={runAll.isPending}>{runAll.isPending ? t("ev.queuing") : t("ev.runAll")}</Button>}
            title={t("ev.runAllTitle", { n: r.local_seatbelt_count })}
            description={<p>{t("ev.runAllBody", { k: n, total: num(r.local_seatbelt_count * Number(n)) })}</p>}
            confirmLabel={t("ev.runAllConfirm")}
            onConfirm={() => runAll.mutate({ n: Number(n), route: "LOCAL_SEATBELT" }, { onSuccess: () => toast.success(t("ev.runAllQueued")), onError: (e) => toast.error(e.message) })}
          />
        </div>
      </div>

      {!rows.length ? (
        <EmptyState message={t("ev.noBenchmarks")} />
      ) : (
        <Table viewportRows={12} rowHeight={49}>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>{t("col.benchmark")}</TableHead>
              <TableHead className="text-right">{t("col.tasks")}</TableHead>
              <HintHead hint={t("hint.sandbox")}>{t("col.sandbox")}</HintHead>
              <TableHead>{t("col.description")}</TableHead>
              <TableHead className="w-24" />
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((d) => {
              const rt = ROUTES[d.sandbox_route];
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
                        <Badge variant="secondary" className={`cursor-default whitespace-nowrap ${rt?.className ?? ""}`}>{rt ? t(rt.label) : d.sandbox_route}</Badge>
                      </TooltipTrigger>
                      {rt ? <TooltipContent className="max-w-64">{t(rt.hint)}</TooltipContent> : null}
                    </Tooltip>
                  </TableCell>
                  <TableCell className="max-w-[420px] truncate text-muted-foreground" title={d.description}>{d.description}</TableCell>
                  <TableCell className="text-right">
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={isQueued}
                      onClick={() => {
                        run.mutate({ dataset: id, n: Number(n) }, { onSuccess: () => toast.success(t("ev.queuedToast", { n, ds: id })), onError: (e) => toast.error(e.message) });
                        setQueued((s) => new Set(s).add(id));
                      }}
                    >
                      {isQueued ? t("ev.queued") : t("ev.runN", { n })}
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

const PAGE_SIZE = 50;

function EvalTrials({ evals }: { evals: Evals }) {
  const { t } = useI18n();
  const [ds, setDs] = useState("all");
  const [page, setPage] = useState(1);
  const [sort, setSort] = useState<{ sort: SortKey; dir: "asc" | "desc" }>({ sort: "ts", dir: "desc" });
  const q = useTrialPage({ lane: "eval", dataset: ds === "all" ? undefined : ds, offset: (page - 1) * PAGE_SIZE, limit: PAGE_SIZE, ...sort }, { interval: 5000 });
  return (
    <div className="space-y-4">
      <Select value={ds} onValueChange={(v) => { setDs(v); setPage(1); }}>
        <SelectTrigger className="h-8 w-[280px] text-xs"><SelectValue /></SelectTrigger>
        <SelectContent>
          <SelectItem value="all">{t("ev.allBenchmarks")} ({num(evals.summary.total_trials)})</SelectItem>
          {evals.datasets.map((d) => (
            <SelectItem key={d.dataset} value={d.dataset}>{t("ev.dsPassed", { ds: d.dataset, p: d.passed, t: d.total })}</SelectItem>
          ))}
        </SelectContent>
      </Select>
      {!q.data ? (
        <LoadingState />
      ) : (
        <>
          <TrialsTable trials={q.data.trials} empty={t("ev.noEvalTrials")} sorting={{ ...sort, onSort: (k, d) => { setSort({ sort: k, dir: d }); setPage(1); } }} />
          <Pagination page={page} pageSize={PAGE_SIZE} total={q.data.total} onPageChange={setPage} />
        </>
      )}
    </div>
  );
}
