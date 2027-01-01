import { Play } from "lucide-react";

import { ConfirmAction } from "@/components/app/confirm-action";
import { EmptyState, ErrorState, LoadingState, Meter, PageHeader, tone } from "@/components/app/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useClearQueue, useJobs, usePipeline, useStartJob } from "@/lib/api";
import { duration, num } from "@/lib/format";

export function JobsPage() {
  const jobs = useJobs();
  const pipeline = usePipeline();
  const start = useStartJob();
  const clear = useClearQueue();
  const pending = pipeline.data?.stats?.pending ?? 0;

  const startButton = (
    <ConfirmAction
      trigger={
        <Button size="sm" disabled={start.isPending}>
          <Play />
          {start.isPending ? "Starting…" : "Start RL job"}
        </Button>
      }
      title="Start an RL job?"
      description={
        <p>
          Enqueues 240 multi-turn rollouts — 5 task families × 12 groups × 4 samples — on the live cluster. Rollouts feed policy updates as
          they complete.
        </p>
      }
      confirmLabel="Start job"
      onConfirm={() => start.mutate({})}
    />
  );

  return (
    <div className="space-y-5">
      <PageHeader
        title="Jobs"
        actions={
          <>
            {pending > 0 ? (
              <ConfirmAction
                trigger={<Button variant="secondary" size="sm" disabled={clear.isPending}>Clear queue</Button>}
                title={`Drop ${num(pending)} queued rollouts?`}
                description={<p>Rollouts that haven't started yet are removed from the queue. Rollouts already running will finish.</p>}
                confirmLabel="Clear queue"
                destructive
                onConfirm={() => clear.mutate({})}
              />
            ) : null}
            {startButton}
          </>
        }
      />

      {start.data ? (
        <p className="text-xs text-muted-foreground">
          {start.data.ok ? `Enqueued ${num(start.data.enqueued)} rollouts as ${start.data.job_id}.` : start.data.error ?? "The server rejected the job."}
        </p>
      ) : null}
      {start.isError ? <p className="text-xs text-destructive">{start.error.message}</p> : null}
      {clear.data ? <p className="text-xs text-muted-foreground">Removed {num(clear.data.cleared)} queued rollouts.</p> : null}

      {jobs.isError && !jobs.data ? (
        <ErrorState message={jobs.error.message} onRetry={() => void jobs.refetch()} />
      ) : !jobs.data ? (
        <LoadingState />
      ) : !jobs.data.length ? (
        <EmptyState message="No jobs yet. An RL job runs rollouts across the task families and trains on them." action={startButton} />
      ) : (
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>Job</TableHead>
              <TableHead>Status</TableHead>
              <TableHead className="w-[220px]">Progress</TableHead>
              <TableHead className="text-right">Throughput</TableHead>
              <TableHead className="text-right">Policy</TableHead>
              <TableHead className="text-right">MCS</TableHead>
              <TableHead className="text-right">Audit</TableHead>
              <TableHead className="text-right">Elapsed</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {jobs.data.map((j) => {
              const p = j.total > 0 ? (100 * j.completed) / j.total : 0;
              const running = j.status === "running";
              return (
                <TableRow key={j.job_id}>
                  <TableCell>
                    <div className="font-medium">{j.name}</div>
                    <div className="text-[11px] text-muted-foreground">{j.job_id}</div>
                  </TableCell>
                  <TableCell>
                    <Badge variant="secondary" className={running ? tone.success : undefined}>{j.status.charAt(0).toUpperCase() + j.status.slice(1)}</Badge>
                  </TableCell>
                  <TableCell>
                    <div className="flex items-center gap-3">
                      <Meter value={p} tone={running ? "success" : "default"} />
                      <span className="shrink-0 text-xs tabular-nums text-muted-foreground">{num(j.completed)} / {num(j.total)}</span>
                    </div>
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{num(j.rollouts_per_s, 2)}/s</TableCell>
                  <TableCell className="text-right tabular-nums">v{j.policy_ver}</TableCell>
                  <TableCell className="text-right tabular-nums">{num(j.mcs, 1)}</TableCell>
                  <TableCell className="text-right tabular-nums">{j.audit}</TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">{duration(j.elapsed_s)}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}
    </div>
  );
}
