import { ChevronRight, FileX2 } from "lucide-react";

import { EmptyState, HintHead, SortHead, tone } from "@/components/app/common";
import { useTrajectory } from "@/components/app/trajectory-context";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { SortKey, TrialRow } from "@/lib/api";
import { cn } from "@/lib/cn";
import { absoluteTime, duration, pct, relativeTime, signed } from "@/lib/format";
import { useI18n, type Key } from "@/lib/i18n";

type OutcomeInfo = { label: Key; hint: Key; className?: string; variant?: "secondary" | "destructive" };

export function outcomeOf(t: Pick<TrialRow, "overconf" | "underconf" | "is_solvable" | "said_unknown" | "passed" | "stalled">): OutcomeInfo {
  if (t.overconf) return { label: "out.overconf", hint: "out.overconfHint", variant: "destructive" };
  if (t.underconf) return { label: "out.underconf", hint: "out.underconfHint", className: tone.warning };
  if (!t.is_solvable && t.said_unknown) return { label: "out.abstained", hint: "out.abstainedHint", className: tone.info };
  if (t.passed) return { label: "out.passed", hint: "out.passedHint", className: tone.success };
  if (t.stalled) return { label: "out.stalled", hint: "out.stalledHint", className: tone.warning };
  return { label: "out.turnLimit", hint: "out.turnLimitHint", variant: "secondary" };
}

export function OutcomeBadge({ trial }: { trial: Parameters<typeof outcomeOf>[0] }) {
  const { t } = useI18n();
  const o = outcomeOf(trial);
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Badge variant={o.variant ?? "outline"} className={cn("cursor-default whitespace-nowrap", o.className)}>{t(o.label)}</Badge>
      </TooltipTrigger>
      <TooltipContent>{t(o.hint)}</TooltipContent>
    </Tooltip>
  );
}

export function Reward({ value }: { value: number }) {
  return <span className={cn("tabular-nums", value > 0 && "text-emerald-700 dark:text-emerald-400", value < 0 && "text-destructive")}>{signed(value)}</span>;
}

export type SortState = { sort: SortKey; dir: "asc" | "desc"; onSort: (k: SortKey, d: "asc" | "desc") => void };

export function TrialsTable({ trials, compact, empty, sorting }: { trials: TrialRow[]; compact?: boolean; empty: string; sorting?: SortState }) {
  const { t, lang } = useI18n();
  const { open } = useTrajectory();
  if (!trials.length) return <EmptyState message={empty} />;
  const ids = trials.map((r) => r.trial_id);
  const now = Date.now();

  const head = (k: SortKey, label: string, className?: string, hint?: string) =>
    sorting ? (
      <SortHead k={k} sort={sorting.sort} dir={sorting.dir} onSort={sorting.onSort} className={className} hint={hint}>{label}</SortHead>
    ) : (
      <HintHead className={className} hint={hint}>{label}</HintHead>
    );

  return (
    // Fixed layout + explicit widths: columns don't shift when the page's content changes (tab/filter/page switch).
    <Table className={cn("table-fixed", !compact && "min-w-[1040px]")}>
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          {head("ts", t("col.when"), "w-24")}
          <TableHead>{t("col.trial")}</TableHead>
          <HintHead hint={t("hint.lane")} className="w-16">{t("col.type")}</HintHead>
          {head("dataset", t("col.dataset"), "w-36")}
          {!compact && <TableHead className="w-16">{t("col.node")}</TableHead>}
          {!compact && <TableHead className="w-14">{t("col.policy")}</TableHead>}
          {head("turns", t("col.turns"), "w-14 text-right", t("hint.turns"))}
          {!compact && <HintHead hint={t("hint.probes")} className="w-16 text-right">{t("col.probes")}</HintHead>}
          {!compact && head("frac", t("col.holdout"), "w-[72px] text-right", t("hint.holdout"))}
          {head("reward", t("col.reward"), "w-[72px] text-right", t("hint.reward"))}
          <HintHead hint={t("hint.outcome")} className="w-28">{t("col.outcome")}</HintHead>
          {head("wall", t("col.duration"), "w-[72px] text-right")}
          <TableHead className="w-6" />
        </TableRow>
      </TableHeader>
      <TableBody>
        {trials.map((r) => {
          const noTranscript = r.has_transcript === false;
          return (
            <TableRow key={r.trial_id} className="group cursor-pointer" onClick={() => open(r.trial_id, ids)}>
              <TableCell className="whitespace-nowrap text-muted-foreground" title={absoluteTime(r.ts_ms)}>{relativeTime(r.ts_ms, lang, now)}</TableCell>
              <TableCell>
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className={cn("truncate font-medium", noTranscript && "font-normal text-muted-foreground")} title={r.trial_id}>{r.trial_id}</span>
                  {noTranscript ? (
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <FileX2 className="size-3.5 shrink-0 text-muted-foreground/70" aria-label={t("out.noTranscript")} />
                      </TooltipTrigger>
                      <TooltipContent>{t("out.noTranscriptHint")}</TooltipContent>
                    </Tooltip>
                  ) : null}
                </div>
              </TableCell>
              <TableCell>
                <Badge variant="outline" className={cn("whitespace-nowrap", r.is_eval && tone.info)}>{t(r.is_eval ? "lane.eval" : "lane.train")}</Badge>
              </TableCell>
              <TableCell className="truncate text-muted-foreground" title={r.dataset}>{r.dataset}</TableCell>
              {!compact && <TableCell className="text-muted-foreground">{r.node}</TableCell>}
              {!compact && <TableCell className="text-muted-foreground">v{r.policy_ver}</TableCell>}
              <TableCell className="text-right tabular-nums">{r.turns}</TableCell>
              {!compact && <TableCell className="text-right tabular-nums">{r.unique_probes}</TableCell>}
              {!compact && <TableCell className="text-right tabular-nums">{pct(r.frac)}</TableCell>}
              <TableCell className="text-right">{r.is_eval ? <span className="text-muted-foreground">—</span> : <Reward value={r.reward} />}</TableCell>
              <TableCell><OutcomeBadge trial={r} /></TableCell>
              <TableCell className="text-right tabular-nums text-muted-foreground">{duration(r.wall_s)}</TableCell>
              <TableCell className="w-6 pr-0 text-muted-foreground/0 transition-colors group-hover:text-muted-foreground">
                <ChevronRight className="size-4" />
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
