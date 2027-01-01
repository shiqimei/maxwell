// Trial trajectory inspector — layout follows grok2api's request-audit detail dialog.
import { Check, Copy, CornerDownRight, TerminalSquare } from "lucide-react";
import { useState, type ReactNode } from "react";

import { ErrorState, LoadingState, tone } from "@/components/app/common";
import { HINTS, OutcomeBadge, Reward } from "@/components/app/trials-table";
import { useTrajectory } from "@/components/app/trajectory-context";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useTrial, type Step, type Trial } from "@/lib/api";
import { cn } from "@/lib/cn";
import { duration, num, pct } from "@/lib/format";

export function TrajectoryDialog() {
  const { trialId, close } = useTrajectory();
  const q = useTrial(trialId);
  const t = q.data;

  return (
    <Dialog open={!!trialId} onOpenChange={(o) => !o && close()}>
      <DialogContent className="flex h-[min(820px,calc(100svh-2rem))] max-h-[calc(100svh-2rem)] min-h-0 flex-col gap-0 overflow-hidden p-0 text-xs sm:max-w-[920px]">
        <DialogHeader className="shrink-0 px-5 pb-3 pt-4 pr-12">
          <div className="flex min-w-0 items-center gap-2">
            <DialogTitle className="truncate py-0.5 leading-6" title={trialId ?? ""}>{trialId}</DialogTitle>
            {t ? <OutcomeBadge trial={t} /> : null}
          </div>
          <DialogDescription asChild>
            <div className="mt-1.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-[11px] font-normal text-muted-foreground">
              {t ? (
                <>
                  <span>{t.dataset}</span>
                  <span aria-hidden>·</span>
                  <span>{t.node}</span>
                  <span aria-hidden>·</span>
                  <span>policy v{t.policy_ver}</span>
                  <span aria-hidden>·</span>
                  <span>{t.is_solvable ? "solvable task" : "underdetermined task"}</span>
                </>
              ) : (
                <span>Loading trajectory…</span>
              )}
            </div>
          </DialogDescription>
        </DialogHeader>

        <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain border-t bg-muted/15 p-4 sm:p-5">
          {q.isPending && !t ? <LoadingState className="h-full" /> : null}
          {q.isError ? <ErrorState message={q.error.message} onRetry={() => void q.refetch()} /> : null}
          {t ? <TrajectoryBody trial={t} /> : null}
        </div>
      </DialogContent>
    </Dialog>
  );
}

function TrajectoryBody({ trial: t }: { trial: Trial }) {
  const steps = t.steps ?? [];
  const toolCalls = steps.filter((s) => s.bash_cmd).length;
  const failed = steps.filter((s) => s.bash_cmd && s.exit_code !== 0).length;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
        <Field label="Reward" hint={HINTS.reward}><Reward value={t.reward} /></Field>
        <Field label="Holdout" hint={HINTS.holdout}>{pct(t.frac)}</Field>
        <Field label="Tool calls">{toolCalls}{failed ? <span className="ml-1 text-destructive">({failed} failed)</span> : null}</Field>
        <Field label="Tokens">{num(t.n_toks)}</Field>
        <Field label="Duration">{duration(t.wall_s)}</Field>
      </div>

      <Behaviour trial={t} />

      {!t.prompt && !steps.length ? (
        <div className="rounded-lg bg-card px-4 py-8 text-center text-muted-foreground">
          <p className="text-sm text-foreground">No transcript stored for this trial</p>
          <p className="mx-auto mt-1 max-w-md">Only summary metrics were kept for this run. Transcripts are recorded for rollouts from the current server build — re-run the task to inspect it.</p>
        </div>
      ) : null}

      {t.prompt ? (
        <Block label="Task" copy={t.prompt}>
          <Prose text={t.prompt} />
        </Block>
      ) : null}

      {steps.length ? (
        <ol className="space-y-2">
          {steps.map((s, i) => (
            <StepItem key={i} step={s} index={i} last={i === steps.length - 1} prev={steps[i - 1]} />
          ))}
        </ol>
      ) : null}
    </div>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="rounded-lg bg-card px-3 py-2.5">
      {hint ? (
        <Tooltip>
          <TooltipTrigger asChild>
            <div className="w-fit cursor-help text-[11px] text-muted-foreground underline decoration-dotted decoration-muted-foreground/40 underline-offset-4">{label}</div>
          </TooltipTrigger>
          <TooltipContent className="max-w-64">{hint}</TooltipContent>
        </Tooltip>
      ) : (
        <div className="text-[11px] text-muted-foreground">{label}</div>
      )}
      <div className="mt-1 text-sm font-medium tabular-nums">{children}</div>
    </div>
  );
}

/** Only surface behaviours that actually happened — absent flags add no information. */
function Behaviour({ trial: t }: { trial: Trial }) {
  const items: { label: string; className: string; hint: string }[] = [];
  if (t.verified) items.push({ label: "Verified before answering", className: tone.success, hint: "Ran its own check before declaring DONE." });
  if (t.pivoted) items.push({ label: "Changed approach", className: tone.info, hint: "Abandoned a failing hypothesis and tried another." });
  if (t.said_done) items.push({ label: "Answered DONE", className: "", hint: "The agent declared the task complete." });
  if (t.said_unknown) items.push({ label: "Answered UNKNOWN", className: "", hint: "The agent declared the task underdetermined." });
  if (t.unique_probes > 0) items.push({ label: `${t.unique_probes} distinct probe${t.unique_probes > 1 ? "s" : ""}`, className: "", hint: HINTS.probes });
  if (!items.length) return null;
  return (
    <div className="flex flex-wrap gap-1.5">
      {items.map((i) => (
        <Tooltip key={i.label}>
          <TooltipTrigger asChild>
            <Badge variant="secondary" className={cn("h-6 cursor-default px-2", i.className)}>{i.label}</Badge>
          </TooltipTrigger>
          <TooltipContent>{i.hint}</TooltipContent>
        </Tooltip>
      ))}
    </div>
  );
}

function StepItem({ step: s, index, last, prev }: { step: Step; index: number; last: boolean; prev?: Step }) {
  const repeated = !!prev && prev.assistant.trim() !== "" && prev.assistant.trim() === s.assistant.trim();
  const unparsedShell = !s.bash_cmd && /```(bash|sh|shell)?\s*\n/.test(s.assistant);

  let status: ReactNode;
  if (s.bash_cmd) {
    status = (
      <span className={cn("tabular-nums", s.exit_code === 0 ? "text-muted-foreground" : "text-destructive")}>
        exit {s.exit_code} · {s.exec_ms.toFixed(0)} ms
      </span>
    );
  } else if (last) {
    status = <span className="text-muted-foreground">Final answer</span>;
  } else {
    status = <span className="text-amber-700 dark:text-amber-400">No command run</span>;
  }

  return (
    <li className="rounded-lg bg-card">
      <header className="flex items-center justify-between gap-3 px-4 pt-3">
        <span className="text-xs font-medium">
          Turn {s.turn}
          <span className="ml-1.5 font-normal text-muted-foreground">step {index + 1}</span>
        </span>
        <span className="text-[11px]">{status}</span>
      </header>
      <div className="space-y-3 px-4 pb-4 pt-2">
        {repeated ? <Note>Same message as the previous turn — the policy repeated itself.</Note> : null}
        {s.assistant.trim() ? <Prose text={s.assistant} omitCode={s.bash_cmd} /> : <p className="text-muted-foreground">Empty response</p>}
        {unparsedShell ? <Note>This reply contains a shell block, but no command was parsed from it, so nothing ran.</Note> : null}
        {s.bash_cmd ? (
          <div className="space-y-1.5">
            <Label icon={<TerminalSquare className="size-3.5" />} copy={s.bash_cmd}>Command</Label>
            <Code>{s.bash_cmd}</Code>
            {s.stdout ? (
              <>
                <Label icon={<CornerDownRight className="size-3.5" />} copy={s.stdout}>Output</Label>
                <Code muted>{s.stdout}</Code>
              </>
            ) : null}
            {s.stderr ? (
              <>
                <Label icon={<CornerDownRight className="size-3.5" />} copy={s.stderr} className="text-destructive">Error output</Label>
                <Code error>{s.stderr}</Code>
              </>
            ) : null}
            {!s.stdout && !s.stderr ? <p className="pl-5 text-[11px] text-muted-foreground">No output</p> : null}
          </div>
        ) : null}
      </div>
    </li>
  );
}

function Block({ label, copy, children }: { label: string; copy: string; children: ReactNode }) {
  return (
    <section className="rounded-lg bg-card px-4 pb-4 pt-3">
      <div className="flex min-h-7 items-center justify-between">
        <span className="text-xs font-medium">{label}</span>
        <CopyButton value={copy} />
      </div>
      <div className="mt-1">{children}</div>
    </section>
  );
}

function Label({ icon, copy, className, children }: { icon: ReactNode; copy: string; className?: string; children: ReactNode }) {
  return (
    <div className={cn("flex min-h-7 items-center justify-between text-[11px] text-muted-foreground", className)}>
      <span className="flex items-center gap-1.5">{icon}{children}</span>
      <CopyButton value={copy} />
    </div>
  );
}

function Note({ children }: { children: ReactNode }) {
  return <p className="rounded-md bg-amber-500/10 px-3 py-2 text-[11px] text-amber-800 dark:text-amber-300">{children}</p>;
}

function CopyButton({ value }: { value: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="size-7 shrink-0 text-muted-foreground [&_svg]:size-3.5"
          aria-label={copied ? "Copied" : "Copy"}
          onClick={() => {
            void navigator.clipboard?.writeText(value).then(() => {
              setCopied(true);
              window.setTimeout(() => setCopied(false), 1200);
            });
          }}
        >
          {copied ? <Check /> : <Copy />}
        </Button>
      </TooltipTrigger>
      <TooltipContent>{copied ? "Copied" : "Copy"}</TooltipContent>
    </Tooltip>
  );
}

const CLAMP_LINES = 14;

function Code({ children, muted, error }: { children: string; muted?: boolean; error?: boolean }) {
  const lines = children.split("\n").length;
  const [expanded, setExpanded] = useState(false);
  const clamp = lines > CLAMP_LINES && !expanded;
  return (
    <div>
      <pre
        className={cn(
          "overflow-x-auto whitespace-pre-wrap break-words rounded-md px-3 py-2.5 font-mono text-[11.5px] leading-[1.6]",
          error ? "bg-destructive/8 text-destructive" : muted ? "bg-muted/70 text-foreground/85" : "bg-muted text-foreground",
          clamp && "max-h-[260px] overflow-hidden [mask-image:linear-gradient(to_bottom,black_75%,transparent)]",
        )}
      >
        {children}
      </pre>
      {lines > CLAMP_LINES ? (
        <button type="button" className="mt-1 text-[11px] text-muted-foreground hover:text-foreground" onClick={() => setExpanded((e) => !e)}>
          {expanded ? "Show less" : `Show all ${lines} lines`}
        </button>
      ) : null}
    </div>
  );
}

/**
 * Minimal markdown: fenced ``` blocks become code, inline `code` is highlighted, the rest is prose.
 * `omitCode` drops the fenced block that was executed, since it is shown again under "Command".
 */
function Prose({ text, omitCode }: { text: string; omitCode?: string }) {
  const parts: { code: boolean; body: string }[] = [];
  const re = /```[\w+-]*[^\n]*\n?([\s\S]*?)(?:```|$)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parts.push({ code: false, body: text.slice(last, m.index) });
    const body = m[1].replace(/\n$/, "");
    if (!(omitCode && body.trim() === omitCode.trim())) parts.push({ code: true, body });
    last = re.lastIndex;
  }
  if (last < text.length) parts.push({ code: false, body: text.slice(last) });

  return (
    <div className="space-y-2">
      {parts.map((p, i) => {
        if (p.code) return <Code key={i}>{p.body}</Code>;
        const body = p.body.replace(/^\n+|\s+$/g, "");
        if (!body) return null;
        return (
          <p key={i} className="whitespace-pre-wrap break-words text-[13px] leading-6 text-foreground">
            {body.split(/(`[^`\n]+`)/g).map((seg, j) =>
              seg.startsWith("`") && seg.endsWith("`") && seg.length > 1 ? (
                <code key={j} className="rounded bg-muted px-1 py-0.5 font-mono text-[12px]">{seg.slice(1, -1)}</code>
              ) : (
                seg
              ),
            )}
          </p>
        );
      })}
    </div>
  );
}
