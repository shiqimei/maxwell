import { Activity, Brain, GitBranch, Layers, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Area, AreaChart, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from "recharts";

import { EmptyState, ErrorState, Meter, Metric, PageHeader, Panel, tone } from "@/components/app/common";
import { TrialsTable } from "@/components/app/trials-table";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { usePipeline, usePipelineHistory, useTrialPage, type HistorySample, type NodeStat, type Pipeline } from "@/lib/api";
import { duration, num } from "@/lib/format";
import { useI18n } from "@/lib/i18n";

export function OverviewPage() {
  const { t } = useI18n();
  const pipeline = usePipeline();
  const recent = useTrialPage({ limit: 8 });
  const p = pipeline.data;
  const loading = pipeline.isPending;

  if (pipeline.isError && !p) return <ErrorState message={t("common.apiDown", { msg: pipeline.error.message })} onRetry={() => void pipeline.refetch()} />;

  const running = p?.status === "running";
  const st = p?.stats;
  const mcs = p?.mcs;
  const rps = p?.rollouts_per_s_recent ?? p?.rollouts_per_s;
  const tps = p?.tok_per_s_recent ?? p?.tok_per_s;

  return (
    <div className="space-y-5">
      <PageHeader
        title={t("nav.overview")}
        meta={p ? <Badge variant="secondary" className={running ? tone.success : undefined}>{running ? t("status.running") : t("status.idle")}</Badge> : null}
      />

      <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-5">
        <Metric
          icon={Activity}
          label={t("ov.throughput")}
          hint={t("ov.throughputHint", { w: p?.rate_window_s ?? 30 })}
          value={num(rps, 2)}
          unit="rollouts/s"
          detail={t("ov.throughputDetail", { tok: num(tps), avg: num(p?.rollouts_per_s, 2) })}
          loading={loading}
        />
        <Metric
          icon={Brain}
          label={t("ov.mcs")}
          hint={t("ov.mcsHint")}
          value={num(mcs?.total, 1)}
          unit="/ 100"
          detail={t("ov.mcsDetail", { d: num(mcs?.discovery), c: num(mcs?.calibration_f1), x: num(mcs?.discipline) })}
          loading={loading}
        />
        <Metric
          icon={GitBranch}
          label={t("ov.policy")}
          hint={t("ov.policyHint")}
          value={`v${p?.policy_ver ?? 0}`}
          detail={t("ov.policyDetail", { kl: num(p?.kl_base, 4), h: num(p?.entropy, 2) })}
          loading={loading}
        />
        <Metric
          icon={ShieldCheck}
          label={t("ov.audit")}
          hint={t("ov.auditHint")}
          value={`${p?.audit_passed ?? 0}/${p?.audit_total ?? 0}`}
          unit={t("ov.auditUnit")}
          detail={p?.audit_rollbacks ? t("ov.rollbacks", { n: p.audit_rollbacks }) : t("ov.noRollbacks")}
          loading={loading}
        />
        <Metric
          icon={Layers}
          label={t("ov.rollouts")}
          value={num(st?.completed)}
          unit={t("ov.rolloutsUnit", { n: num(st?.pushed) })}
          detail={t("ov.rolloutsDetail", { p: num(st?.pending), s: num(st?.sandbox_execs) })}
          loading={loading}
        />
      </div>

      <div className="grid items-stretch gap-2 xl:grid-cols-[minmax(0,3fr)_minmax(340px,2fr)]">
        <ThroughputPanel pipeline={p} />
        <WorkersPanel nodes={st?.nodes ?? []} faults={p?.node_faults ?? 0} requeued={p?.requeued_tasks ?? 0} />
      </div>

      <TrainingCurvesPanel />

      <Panel
        title={t("ov.recent")}
        actions={
          <Button variant="ghost" size="sm" asChild>
            <Link to="/trials">{t("common.viewAll")}</Link>
          </Button>
        }
        contentClassName="mt-2"
      >
        {recent.data ? <TrialsTable trials={recent.data.trials} compact empty={t("ov.noTrials")} /> : <EmptyState message={t("common.loading")} />}
      </Panel>
    </div>
  );
}

type Series = "rollouts_per_s" | "tok_per_s";
type TrainMetric = "loss" | "kl_base" | "entropy" | "clip_frac";

interface TrainStepRow {
  ts_ms: number;
  event: string;
  policy_ver?: number;
  loss?: number;
  kl_base?: number;
  entropy?: number;
  clip_frac?: number;
  zero_var_skip?: number;
}

function TrainingCurvesPanel() {
  const [metric, setMetric] = useState<TrainMetric>("loss");
  const [rows, setRows] = useState<TrainStepRow[]>([]);

  useEffect(() => {
    let alive = true;
    const load = () => {
      fetch("/api/train/history")
        .then((r) => (r.ok ? r.json() : null))
        .then((d: { steps?: TrainStepRow[] } | null) => {
          if (!alive || !d?.steps) return;
          setRows(d.steps.filter((s) => s.event === "train"));
        })
        .catch(() => {});
    };
    load();
    const id = setInterval(load, 5000);
    return () => { alive = false; clearInterval(id); };
  }, []);

  if (rows.length === 0) return null;

  return (
    <Panel
      title="RL Training Curves"
      actions={
        <Tabs value={metric} onValueChange={(v) => setMetric(v as TrainMetric)}>
          <TabsList className="h-7">
            <TabsTrigger value="loss" className="h-6 px-2 text-[11px]">Loss</TabsTrigger>
            <TabsTrigger value="kl_base" className="h-6 px-2 text-[11px]">KL</TabsTrigger>
            <TabsTrigger value="entropy" className="h-6 px-2 text-[11px]">Entropy</TabsTrigger>
            <TabsTrigger value="clip_frac" className="h-6 px-2 text-[11px]">Clip</TabsTrigger>
          </TabsList>
        </Tabs>
      }
    >
      <div className="h-[180px]">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={rows} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
            <defs>
              <linearGradient id="trFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--foreground)" stopOpacity={0.14} />
                <stop offset="100%" stopColor="var(--foreground)" stopOpacity={0} />
              </linearGradient>
            </defs>
            <XAxis dataKey="policy_ver" tickFormatter={(v) => `v${v}`} tick={{ fontSize: 10 }} />
            <YAxis width={46} tick={{ fontSize: 10 }} />
            <ChartTooltip />
            <Area type="monotone" dataKey={metric} stroke="var(--foreground)" fill="url(#trFill)" strokeWidth={1.5} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
}

/** Server-side history when available (/api/pipeline/history); otherwise sample locally while the page is open. */
function ThroughputPanel({ pipeline }: { pipeline?: Pipeline }) {
  const { t } = useI18n();
  const history = usePipelineHistory();
  const [series, setSeries] = useState<Series>("rollouts_per_s");
  const [local, setLocal] = useState<HistorySample[]>([]);
  const server = history.data?.samples;

  useEffect(() => {
    if (!pipeline || server) return;
    setLocal((s) =>
      [
        ...s,
        {
          t_ms: Date.now(),
          rollouts_per_s: pipeline.rollouts_per_s_recent ?? pipeline.rollouts_per_s ?? 0,
          tok_per_s: pipeline.tok_per_s_recent ?? pipeline.tok_per_s ?? 0,
          completed: pipeline.stats?.completed ?? 0,
          pending: pipeline.stats?.pending ?? 0,
        },
      ].slice(-180),
    );
  }, [pipeline, server]);

  const data = server ?? local;
  const minutes = data.length > 1 ? Math.max(1, Math.round((data[data.length - 1].t_ms - data[0].t_ms) / 60000)) : 0;
  const unit = series === "rollouts_per_s" ? "rollouts/s" : "tokens/s";

  return (
    <Panel
      title={t("ov.chart")}
      actions={
        <div className="flex items-center gap-3">
          <span className="hidden text-[11px] text-muted-foreground sm:inline">{server ? t("ov.chartRange", { m: minutes }) : t("ov.chartLocal")}</span>
          <Tabs value={series} onValueChange={(v) => setSeries(v as Series)}>
            <TabsList className="h-7">
              <TabsTrigger value="rollouts_per_s" className="h-6 px-2.5 text-[11px]">{t("ov.rolloutsPerS")}</TabsTrigger>
              <TabsTrigger value="tok_per_s" className="h-6 px-2.5 text-[11px]">{t("ov.tokensPerS")}</TabsTrigger>
            </TabsList>
          </Tabs>
        </div>
      }
    >
      {data.length < 2 ? (
        <div className="flex h-[220px] items-center justify-center text-xs text-muted-foreground">{t("ov.chartCollecting")}</div>
      ) : (
        <div className="h-[220px]">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data} margin={{ top: 4, right: 0, bottom: 0, left: 0 }}>
              <defs>
                <linearGradient id="tpFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="var(--foreground)" stopOpacity={0.12} />
                  <stop offset="100%" stopColor="var(--foreground)" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis
                dataKey="t_ms"
                type="number"
                domain={["dataMin", "dataMax"]}
                tickLine={false}
                axisLine={false}
                minTickGap={48}
                tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                tickFormatter={(v: number) => new Date(v).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
              />
              <YAxis width={40} tickLine={false} axisLine={false} allowDecimals={series === "rollouts_per_s"} tick={{ fontSize: 10, fill: "var(--muted-foreground)" }} tickFormatter={(v: number) => num(v, series === "rollouts_per_s" && v < 10 ? 1 : 0)} />
              <ChartTooltip
                cursor={{ stroke: "var(--border)" }}
                contentStyle={{ background: "var(--popover)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 11, color: "var(--foreground)" }}
                labelFormatter={(v: number) => new Date(v).toLocaleTimeString()}
                formatter={(v: number) => [`${num(v, series === "rollouts_per_s" ? 2 : 0)} ${unit}`, t("ov.chart")]}
              />
              <Area type="monotone" dataKey={series} stroke="var(--foreground)" strokeWidth={1.5} fill="url(#tpFill)" isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}
    </Panel>
  );
}

function WorkersPanel({ nodes, faults, requeued }: { nodes: NodeStat[]; faults: number; requeued: number }) {
  const { t } = useI18n();
  return (
    <Panel title={t("ov.workers")} actions={faults || requeued ? <span className="text-[11px] text-destructive">{t("ov.faults", { f: faults, r: requeued })}</span> : null}>
      {!nodes.length ? (
        <div className="flex h-[220px] items-center justify-center text-xs text-muted-foreground">{t("ov.workersNone")}</div>
      ) : (
        <div className="divide-y">
          {nodes.map((n) => (
            <div key={n.name} className="space-y-2 py-3 first:pt-0 last:pb-0">
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-xs font-medium">
                  {n.name}
                  <span className="ml-1.5 font-normal text-muted-foreground">{t("ov.slots", { n: n.maxB })}</span>
                </span>
                <span className="text-sm font-medium tabular-nums">{num(n.util_pct)}%</span>
              </div>
              <Meter value={n.util_pct} />
              <p className="text-[11px] text-muted-foreground">
                {t("ov.nodeDetail", { b: num(n.avgB, 1), e: num(n.eps), t: num(n.gen_toks), p: duration(n.prefill_s), d: duration(n.decode_s) })}
              </p>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}
