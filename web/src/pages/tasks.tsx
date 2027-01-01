import { ChevronRight } from "lucide-react";
import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import { EmptyState, ErrorState, HintHead, LoadingState, PageHeader, Pagination, SearchInput, tone } from "@/components/app/common";
import { Reward } from "@/components/app/trials-table";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useTasks } from "@/lib/api";
import { num, pct } from "@/lib/format";
import { useI18n } from "@/lib/i18n";

const PAGE_SIZE = 100;

export function TasksPage() {
  const { t } = useI18n();
  const navigate = useNavigate();
  const tasks = useTasks();
  const [q, setQ] = useState("");
  const [page, setPage] = useState(1);
  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (tasks.data ?? []).filter((x) => !needle || `${x.task_id} ${x.dataset}`.toLowerCase().includes(needle));
  }, [tasks.data, q]);
  const pageRows = rows.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);

  return (
    <div className="space-y-5">
      <PageHeader title={t("nav.tasks")} actions={<SearchInput value={q} onChange={(v) => { setQ(v); setPage(1); }} placeholder={t("tk.search")} delay={0} />} />
      {tasks.isError && !tasks.data ? (
        <ErrorState message={tasks.error.message} onRetry={() => void tasks.refetch()} />
      ) : !tasks.data ? (
        <LoadingState />
      ) : !rows.length ? (
        <EmptyState message={tasks.data.length ? t("common.noMatch") : t("tk.empty")} />
      ) : (
        <>
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>{t("col.task")}</TableHead>
                <TableHead>{t("col.dataset")}</TableHead>
                <HintHead hint={t("hint.solvable")}>{t("col.type")}</HintHead>
                <TableHead className="text-right">{t("col.trials")}</TableHead>
                <TableHead className="text-right">{t("col.passRate")}</TableHead>
                <HintHead hint={t("hint.reward")} className="text-right">{t("col.avgReward")}</HintHead>
                <TableHead className="text-right">{t("col.avgTurns")}</TableHead>
                <TableHead className="text-right">{t("col.policy")}</TableHead>
                <TableHead className="w-6" />
              </TableRow>
            </TableHeader>
            <TableBody>
              {pageRows.map((x) => (
                <TableRow key={x.task_id} className="group cursor-pointer" onClick={() => navigate(`/trials?group=${encodeURIComponent(x.task_id)}&transcript=0`)}>
                  <TableCell className="max-w-[320px] truncate font-medium" title={x.task_id}>{x.task_id}</TableCell>
                  <TableCell className="text-muted-foreground">{x.dataset}</TableCell>
                  <TableCell>
                    {x.is_solvable ? <span className="text-muted-foreground">{t("tk.solvable")}</span> : <Badge variant="secondary" className={tone.warning}>{t("tk.underdetermined")}</Badge>}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{num(x.trials)}</TableCell>
                  <TableCell className="text-right tabular-nums">{pct(x.pass_rate)}</TableCell>
                  <TableCell className="text-right"><Reward value={x.avg_reward} /></TableCell>
                  <TableCell className="text-right tabular-nums">{num(x.avg_turns, 1)}</TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">v{x.policy_ver}</TableCell>
                  <TableCell className="w-6 pr-0 text-muted-foreground/0 transition-colors group-hover:text-muted-foreground"><ChevronRight className="size-4" /></TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <Pagination page={page} pageSize={PAGE_SIZE} total={rows.length} onPageChange={setPage} />
          <p className="text-[11px] text-muted-foreground">{t("tk.openHint")}</p>
        </>
      )}
    </div>
  );
}
