import { ChevronRight } from "lucide-react";
import { useNavigate } from "react-router-dom";

import { EmptyState, ErrorState, HintHead, LoadingState, Meter, PageHeader, tone } from "@/components/app/common";
import { Reward } from "@/components/app/trials-table";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useDatasets } from "@/lib/api";
import { num, pct } from "@/lib/format";
import { useI18n, type Key } from "@/lib/i18n";

const BANDS: Record<string, { label: Key; hint: Key; className?: string }> = {
  WARMUP: { label: "band.WARMUP", hint: "band.WARMUPHint" },
  FRONTIER: { label: "band.FRONTIER", hint: "band.FRONTIERHint", className: tone.success },
  MASTERED: { label: "band.MASTERED", hint: "band.MASTEREDHint", className: tone.info },
  HARD: { label: "band.HARD", hint: "band.HARDHint", className: tone.warning },
};

export function DatasetsPage() {
  const { t } = useI18n();
  const navigate = useNavigate();
  const ds = useDatasets();
  return (
    <div className="space-y-5">
      <PageHeader title={t("nav.datasets")} />
      {ds.isError && !ds.data ? (
        <ErrorState message={ds.error.message} onRetry={() => void ds.refetch()} />
      ) : !ds.data ? (
        <LoadingState />
      ) : !ds.data.length ? (
        <EmptyState message={t("ds.empty")} />
      ) : (
        <>
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>{t("col.dataset")}</TableHead>
                <HintHead hint={t("hint.curriculum")}>{t("col.curriculum")}</HintHead>
                <TableHead className="text-right">{t("col.trials")}</TableHead>
                <HintHead hint={t("hint.solvable")} className="text-right">{t("col.underdetermined")}</HintHead>
                <TableHead className="w-[200px]">{t("col.passRate")}</TableHead>
                <HintHead hint={t("hint.reward")} className="text-right">{t("col.avgReward")}</HintHead>
                <TableHead className="text-right">{t("col.avgTurns")}</TableHead>
                <HintHead hint={t("hint.miscal")} className="text-right">{t("col.miscalibrated")}</HintHead>
                <TableHead className="w-6" />
              </TableRow>
            </TableHeader>
            <TableBody>
              {ds.data.map((d) => {
                const band = BANDS[d.curriculum_band];
                return (
                  <TableRow key={d.name} className="group cursor-pointer" onClick={() => navigate(`/trials?dataset=${encodeURIComponent(d.name)}`)}>
                    <TableCell className="font-medium">{d.name}</TableCell>
                    <TableCell>
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <Badge variant="secondary" className={`cursor-default ${band?.className ?? ""}`}>{band ? t(band.label) : d.curriculum_band}</Badge>
                        </TooltipTrigger>
                        {band ? <TooltipContent className="max-w-64">{t(band.hint)}</TooltipContent> : null}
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
                    <TableCell className="w-6 pr-0 text-muted-foreground/0 transition-colors group-hover:text-muted-foreground"><ChevronRight className="size-4" /></TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
          <p className="text-[11px] text-muted-foreground">{t("ds.openHint")}</p>
        </>
      )}
    </div>
  );
}
