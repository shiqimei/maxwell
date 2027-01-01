import { EmptyState, ErrorState, HintHead, LoadingState, Meter, PageHeader, tone } from "@/components/app/common";
import { HINTS, Reward } from "@/components/app/trials-table";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useDatasets } from "@/lib/api";
import { SOLVABLE_HINT } from "@/pages/tasks";
import { num, pct } from "@/lib/format";

const BANDS: Record<string, { label: string; hint: string; className?: string }> = {
  WARMUP: { label: "Warming up", hint: "Fewer than 8 trials so far — not enough data to place it yet." },
  FRONTIER: { label: "Frontier", hint: "Pass rate between 15% and 80% — the most useful training signal right now.", className: tone.success },
  MASTERED: { label: "Mastered", hint: "Pass rate above 80%; reliably solved.", className: tone.info },
  HARD: { label: "Too hard", hint: "Pass rate below 15%; rarely solved yet.", className: tone.warning },
};

export function DatasetsPage() {
  const ds = useDatasets();
  return (
    <div className="space-y-5">
      <PageHeader title="Datasets" />
      {ds.isError && !ds.data ? (
        <ErrorState message={ds.error.message} onRetry={() => void ds.refetch()} />
      ) : !ds.data ? (
        <LoadingState />
      ) : !ds.data.length ? (
        <EmptyState message="No datasets have produced trials yet." />
      ) : (
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>Dataset</TableHead>
              <HintHead hint="Curriculum band decides how often the scheduler samples this dataset.">Curriculum</HintHead>
              <TableHead className="text-right">Trials</TableHead>
              <HintHead hint={SOLVABLE_HINT} className="text-right">Underdetermined</HintHead>
              <TableHead className="w-[200px]">Pass rate</TableHead>
              <HintHead hint={HINTS.reward} className="text-right">Avg reward</HintHead>
              <TableHead className="text-right">Avg turns</TableHead>
              <HintHead hint="Overconfident (claimed success but failed) / gave up (answered UNKNOWN on a solvable task)." className="text-right">Miscalibrated</HintHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {ds.data.map((d) => {
              const band = BANDS[d.curriculum_band] ?? { label: d.curriculum_band, hint: "" };
              return (
                <TableRow key={d.name}>
                  <TableCell className="font-medium">{d.name}</TableCell>
                  <TableCell>
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <Badge variant="secondary" className={`cursor-default ${band.className ?? ""}`}>{band.label}</Badge>
                      </TooltipTrigger>
                      <TooltipContent className="max-w-64">{band.hint}</TooltipContent>
                    </Tooltip>
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{num(d.trials)}</TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">{d.underdetermined || "—"}</TableCell>
                  <TableCell>
                    <div className="flex items-center gap-3">
                      <Meter value={d.pass_rate * 100} tone="success" />
                      <span className="w-10 shrink-0 text-right text-xs tabular-nums">{pct(d.pass_rate)}</span>
                    </div>
                  </TableCell>
                  <TableCell className="text-right"><Reward value={d.avg_reward} /></TableCell>
                  <TableCell className="text-right tabular-nums">{num(d.avg_turns, 1)}</TableCell>
                  <TableCell className="text-right tabular-nums text-muted-foreground">{d.overconf + d.underconf ? `${d.overconf} / ${d.underconf}` : "—"}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}
    </div>
  );
}
