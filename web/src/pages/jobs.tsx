import { Play } from "lucide-react";
import { toast } from "sonner";

import { ConfirmAction } from "@/components/app/confirm-action";
import { EmptyState, ErrorState, LoadingState, Meter, PageHeader, tone } from "@/components/app/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useClearQueue, useJobs, usePipeline, useStartJob } from "@/lib/api";
import { duration, num } from "@/lib/format";
import { useI18n } from "@/lib/i18n";

export function JobsPage() {
  const { t } = useI18n();
  const jobs = useJobs();
  const pipeline = usePipeline();
  const start = useStartJob();
  const clear = useClearQueue();
  const pending = pipeline.data?.stats?.pending ?? 0;

  const startJob = () =>
    start.mutate({}, {
      onSuccess: (r) => (r.ok ? toast.success(t("jobs.started", { n: num(r.enqueued), id: r.job_id ?? "" })) : toast.error(r.error ?? t("jobs.rejected"))),
      onError: (e) => toast.error(e.message),
    });

  const startButton = (
    <ConfirmAction
      trigger={
        <Button size="sm" disabled={start.isPending}>
          <Play />
          {start.isPending ? t("jobs.starting") : t("jobs.start")}
        </Button>
      }
      title={t("jobs.startTitle")}
      description={<p>{t("jobs.startBody")}</p>}
      confirmLabel={t("jobs.startConfirm")}
      onConfirm={startJob}
    />
  );

  return (
    <div className="space-y-5">
      <PageHeader
        title={t("nav.jobs")}
        actions={
          <>
            {pending > 0 ? (
              <ConfirmAction
                trigger={<Button variant="secondary" size="sm" disabled={clear.isPending}>{t("jobs.clear")}</Button>}
                title={t("jobs.clearTitle", { n: num(pending) })}
                description={<p>{t("jobs.clearBody")}</p>}
                confirmLabel={t("jobs.clear")}
                destructive
                onConfirm={() =>
                  clear.mutate({}, { onSuccess: (r) => toast.success(t("jobs.cleared", { n: num(r.cleared) })), onError: (e) => toast.error(e.message) })
                }
              />
            ) : null}
            {startButton}
          </>
        }
      />

      {jobs.isError && !jobs.data ? (
        <ErrorState message={jobs.error.message} onRetry={() => void jobs.refetch()} />
      ) : !jobs.data ? (
        <LoadingState />
      ) : !jobs.data.length ? (
        <EmptyState message={t("jobs.empty")} action={startButton} />
      ) : (
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>{t("col.job")}</TableHead>
              <TableHead>{t("col.status")}</TableHead>
              <TableHead className="w-[220px]">{t("col.progress")}</TableHead>
              <TableHead className="text-right">{t("ov.throughput")}</TableHead>
              <TableHead className="text-right">{t("col.policy")}</TableHead>
              <TableHead className="text-right">{t("col.mcs")}</TableHead>
              <TableHead className="text-right">{t("col.audit")}</TableHead>
              <TableHead className="text-right">{t("col.elapsed")}</TableHead>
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
                    <Badge variant="secondary" className={running ? tone.success : undefined}>{running ? t("status.running") : j.status}</Badge>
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
