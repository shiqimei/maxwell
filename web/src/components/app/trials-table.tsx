import { ChevronRight } from "lucide-react";

import { EmptyState, HintHead } from "@/components/app/common";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { TrialRow } from "@/lib/api";
import { duration, pct, signed } from "@/lib/format";
import { cn } from "@/lib/cn";
import { tone } from "@/components/app/common";
import { useTrajectory } from "@/components/app/trajectory-context";

export const HINTS = {
  reward: "MCS reward assigned to this rollout by the verifiable Meta-Cognition reward (src/raas_mcs.hpp). Higher is better.",
  holdout: "Share of hidden holdout tests the final solution passed.",
  probes: "Distinct experiments the agent ran against the environment before answering.",
  turns: "Assistant turns used (the episode stops at the turn limit).",
  outcome: "How the episode ended, judged against whether the task was actually solvable.",
};

type Outcome = { label: string; className?: string; variant?: "secondary" | "destructive"; hint: string };

export function outcomeOf(t: Pick<TrialRow, "overconf" | "underconf" | "is_solvable" | "said_unknown" | "passed">): Outcome {
  if (t.overconf) return { label: "Overconfident", variant: "destructive", hint: "Claimed success, but the solution failed the holdout tests." };
  if (t.underconf) return { label: "Gave up", className: tone.warning, hint: "Answered UNKNOWN on a task that was solvable." };
  if (!t.is_solvable && t.said_unknown) return { label: "Abstained", className: tone.info, hint: "Correctly answered UNKNOWN on an underdetermined task." };
  if (t.passed) return { label: "Passed", className: tone.success, hint: "Solution passed the holdout tests." };
  return { label: "Turn limit", variant: "secondary", hint: "Ran out of turns without a verified answer." };
}

export function OutcomeBadge({ trial }: { trial: Parameters<typeof outcomeOf>[0] }) {
  const o = outcomeOf(trial);
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Badge variant={o.variant ?? "outline"} className={cn("cursor-default", o.className)}>
          {o.label}
        </Badge>
      </TooltipTrigger>
      <TooltipContent>{o.hint}</TooltipContent>
    </Tooltip>
  );
}

export function Reward({ value }: { value: number }) {
  return (
    <span className={cn("tabular-nums", value > 0 && "text-emerald-700 dark:text-emerald-400", value < 0 && "text-destructive")}>{signed(value)}</span>
  );
}

export function TrialsTable({ trials, compact, empty }: { trials: TrialRow[]; compact?: boolean; empty: string }) {
  const { open } = useTrajectory();
  if (!trials.length) return <EmptyState message={empty} />;
  return (
    <Table>
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead>Trial</TableHead>
          <TableHead>Dataset</TableHead>
          {!compact && <TableHead>Node</TableHead>}
          {!compact && <TableHead>Policy</TableHead>}
          <HintHead hint={HINTS.turns} className="text-right">Turns</HintHead>
          {!compact && <HintHead hint={HINTS.probes} className="text-right">Probes</HintHead>}
          {!compact && <HintHead hint={HINTS.holdout} className="text-right">Holdout</HintHead>}
          <HintHead hint={HINTS.reward} className="text-right">Reward</HintHead>
          <HintHead hint={HINTS.outcome}>Outcome</HintHead>
          <TableHead className="text-right">Duration</TableHead>
          <TableHead className="w-6" />
        </TableRow>
      </TableHeader>
      <TableBody>
        {trials.map((t) => (
          <TableRow key={t.trial_id} className="group cursor-pointer" onClick={() => open(t.trial_id)}>
            <TableCell className="max-w-[280px] truncate font-medium" title={t.trial_id}>{t.trial_id}</TableCell>
            <TableCell className="text-muted-foreground">{t.dataset}</TableCell>
            {!compact && <TableCell className="text-muted-foreground">{t.node}</TableCell>}
            {!compact && <TableCell className="text-muted-foreground">v{t.policy_ver}</TableCell>}
            <TableCell className="text-right tabular-nums">{t.turns}</TableCell>
            {!compact && <TableCell className="text-right tabular-nums">{t.unique_probes}</TableCell>}
            {!compact && <TableCell className="text-right tabular-nums">{pct(t.frac)}</TableCell>}
            <TableCell className="text-right"><Reward value={t.reward} /></TableCell>
            <TableCell><OutcomeBadge trial={t} /></TableCell>
            <TableCell className="text-right tabular-nums text-muted-foreground">{duration(t.wall_s)}</TableCell>
            <TableCell className="w-6 pr-0 text-muted-foreground/0 transition-colors group-hover:text-muted-foreground">
              <ChevronRight className="size-4" />
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
