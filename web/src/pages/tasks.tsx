import { useMemo, useState } from "react";

import { EmptyState, ErrorState, HintHead, LoadingState, PageHeader, SearchInput, tone } from "@/components/app/common";
import { HINTS, Reward } from "@/components/app/trials-table";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useTasks } from "@/lib/api";
import { num, pct } from "@/lib/format";

export const SOLVABLE_HINT = "Underdetermined tasks have no single correct answer — the right move is to answer UNKNOWN.";

export function TasksPage() {
  const tasks = useTasks();
  const [q, setQ] = useState("");
  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (tasks.data ?? []).filter((t) => !needle || `${t.task_id} ${t.dataset}`.toLowerCase().includes(needle));
  }, [tasks.data, q]);

  return (
    <div className="space-y-5">
      <PageHeader title="Tasks" actions={<SearchInput value={q} onChange={setQ} placeholder="Search task or dataset" />} />
      {tasks.isError && !tasks.data ? (
        <ErrorState message={tasks.error.message} onRetry={() => void tasks.refetch()} />
      ) : !tasks.data ? (
        <LoadingState />
      ) : !rows.length ? (
        <EmptyState message={tasks.data.length ? "No tasks match." : "No tasks have been attempted yet."} />
      ) : (
        <Table viewportRows={16} rowHeight={37}>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>Task</TableHead>
              <TableHead>Dataset</TableHead>
              <HintHead hint={SOLVABLE_HINT}>Type</HintHead>
              <TableHead className="text-right">Trials</TableHead>
              <TableHead className="text-right">Pass rate</TableHead>
              <HintHead hint={HINTS.reward} className="text-right">Avg reward</HintHead>
              <TableHead className="text-right">Avg turns</TableHead>
              <TableHead className="text-right">Policy</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((t) => (
              <TableRow key={t.task_id}>
                <TableCell className="max-w-[320px] truncate font-medium" title={t.task_id}>{t.task_id}</TableCell>
                <TableCell className="text-muted-foreground">{t.dataset}</TableCell>
                <TableCell>
                  {t.is_solvable ? <span className="text-muted-foreground">Solvable</span> : <Badge variant="secondary" className={tone.warning}>Underdetermined</Badge>}
                </TableCell>
                <TableCell className="text-right tabular-nums">{num(t.trials)}</TableCell>
                <TableCell className="text-right tabular-nums">{pct(t.pass_rate)}</TableCell>
                <TableCell className="text-right"><Reward value={t.avg_reward} /></TableCell>
                <TableCell className="text-right tabular-nums">{num(t.avg_turns, 1)}</TableCell>
                <TableCell className="text-right tabular-nums text-muted-foreground">v{t.policy_ver}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </div>
  );
}
