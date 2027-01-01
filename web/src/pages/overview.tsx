import { Activity, Brain, GitBranch, Layers, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Area, AreaChart, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from "recharts";

import { EmptyState, ErrorState, Meter, Metric, PageHeader, Panel } from "@/components/app/common";
import { TrialsTable } from "@/components/app/trials-table";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { tone } from "@/components/app/common";
import { usePipeline, useTrials, type NodeStat, type Pipeline } from "@/lib/api";
import { duration, num } from "@/lib/format";

export function OverviewPage() {
  const pipeline = usePipeline();
  const trials = useTrials();
  const p = pipeline.data;
  const loading = pipeline.isPending;

  if (pipeline.isError && !p) return <ErrorState message={`Can't reach the Maxwell API (${pipeline.error.message}).`} onRetry={() => void pipeline.refetch()} />;

  const running = p?.status === "running";
  const st = p?.stats;
  const mcs = p?.mcs;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Overview"
        meta={p ? <Badge variant="secondary" className={running ? tone.success : undefined}>{running ? "Running" : "Idle"}</Badge> : null}
      />

      <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-5">
        <Metric
          icon={Activity}
          label="Throughput"
          value={num(p?.rollouts_per_s, 2)}
          unit="rollouts/s"
          detail={`${num(p?.tok_per_s, 0)} tokens/s generated`}
          loading={loading}
        />
        <Metric
          icon={Brain}
          label="Meta-cognition score"
          hint="MCS (0–100) = 40% OOD discovery + 25% calibration F1 + 20% experimental discipline + 15% audit retention. See docs/MCS.md."
          value={num(mcs?.total, 1)}
          unit="/ 100"
          detail={`Discovery ${num(mcs?.discovery)} · Calibration ${num(mcs?.calibration_f1)} · Discipline ${num(mcs?.discipline)}`}
          loading={loading}
        />
        <Metric
          icon={GitBranch}
          label="Policy"
          hint="Current LoRA policy version produced by KL-regularised RLOO updates. KL is measured against the base model."
          value={`v${p?.policy_ver ?? 0}`}
          detail={`KL ${num(p?.kl_base, 4)} · entropy ${num(p?.entropy, 2)}`}
          loading={loading}
        />
        <Metric
          icon={ShieldCheck}
          label="Audit gate"
          hint="Regression probes every policy update must pass. A drop triggers an automatic rollback."
          value={`${p?.audit_passed ?? 0}/${p?.audit_total ?? 0}`}
          unit="probes passed"
          detail={p?.audit_rollbacks ? `${p.audit_rollbacks} rollbacks` : "No rollbacks"}
          loading={loading}
        />
        <Metric
          icon={Layers}
          label="Rollouts"
          value={num(st?.completed)}
          unit={`of ${num(st?.pushed)}`}
          detail={`${num(st?.pending)} queued · ${num(st?.sandbox_execs)} sandbox runs`}
          loading={loading}
        />
      </div>

      <div className="grid items-stretch gap-2 xl:grid-cols-[minmax(0,3fr)_minmax(360px,2fr)]">
        <ThroughputPanel pipeline={p} />
        <WorkersPanel nodes={st?.nodes ?? []} faults={p?.node_faults ?? 0} requeued={p?.requeued_tasks ?? 0} />
      </div>

      <Panel
        title="Recent trials"
        actions={
          <Button variant="ghost" size="sm" asChild>
            <Link to="/trials">View all</Link>
          </Button>
        }
        contentClassName="mt-2"
      >
        {trials.data ? (
          <TrialsTable trials={trials.data.slice(0, 8)} compact empty="No rollouts yet. Start a job to generate trials." />
        ) : (
          <EmptyState message="Loading trials…" />
        )}
      </Panel>
    </div>
  );
}

type Sample = { t: number; tok: number; rps: number };

/** The API exposes instantaneous rates only, so history is sampled client-side while the page is open. */
function ThroughputPanel({ pipeline }: { pipeline?: Pipeline }) {
  const [samples, setSamples] = useState<Sample[]>([]);
  useEffect(() => {
    if (!pipeline) return;
    setSamples((s) => [...s, { t: Date.now(), tok: pipeline.tok_per_s ?? 0, rps: pipeline.rollouts_per_s ?? 0 }].slice(-90));
  }, [pipeline]);

  return (
    <Panel title="Tokens per second" actions={<span className="text-[11px] text-muted-foreground">Since this page opened</span>}>
      {samples.length < 2 ? (
        <div className="flex h-[220px] items-center justify-center text-xs text-muted-foreground">Collecting samples…</div>
      ) : (
        <div className="h-[220px]">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={samples} margin={{ top: 4, right: 0, bottom: 0, left: 0 }}>
              <defs>
                <linearGradient id="tokFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="var(--foreground)" stopOpacity={0.12} />
                  <stop offset="100%" stopColor="var(--foreground)" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="t" hide />
              <YAxis width={36} tickLine={false} axisLine={false} tick={{ fontSize: 10, fill: "var(--muted-foreground)" }} tickFormatter={(v: number) => num(v)} />
              <ChartTooltip
                cursor={{ stroke: "var(--border)" }}
                contentStyle={{ background: "var(--popover)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 11 }}
                labelFormatter={(v: number) => new Date(v).toLocaleTimeString()}
                formatter={(v: number) => [`${num(v)} tok/s`, "Throughput"]}
              />
              <Area type="monotone" dataKey="tok" stroke="var(--foreground)" strokeWidth={1.5} fill="url(#tokFill)" isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}
    </Panel>
  );
}

function WorkersPanel({ nodes, faults, requeued }: { nodes: NodeStat[]; faults: number; requeued: number }) {
  return (
    <Panel
      title="Workers"
      actions={faults || requeued ? <span className="text-[11px] text-destructive">{faults} faults · {requeued} requeued</span> : null}
    >
      {!nodes.length ? (
        <div className="flex h-[220px] items-center justify-center text-xs text-muted-foreground">No GPU workers connected</div>
      ) : (
        <div className="divide-y">
          {nodes.map((n) => (
            <div key={n.name} className="space-y-2 py-3 first:pt-0 last:pb-0">
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-xs font-medium">
                  {n.name}
                  <span className="ml-1.5 font-normal text-muted-foreground">{n.maxB} slots</span>
                </span>
                <span className="text-sm font-medium tabular-nums">{num(n.util_pct)}%</span>
              </div>
              <Meter value={n.util_pct} />
              <p className="text-[11px] text-muted-foreground">
                {num(n.avgB, 1)} slots busy on average · {num(n.eps)} episodes · {num(n.gen_toks)} tokens · prefill {duration(n.prefill_s)} / decode {duration(n.decode_s)}
              </p>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}
