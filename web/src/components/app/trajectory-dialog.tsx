// Trial trajectory inspector — layout follows grok2api's request-audit detail dialog.
// Long trajectories (up to 200 turns) are virtualised so only visible steps are rendered.
import { useVirtualizer } from "@tanstack/react-virtual";
import { Check, ChevronDown, ChevronLeft, ChevronRight, Compass, Copy, CornerDownRight, ExternalLink, Globe, TerminalSquare } from "lucide-react";
import { lazy, memo, Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";

import { ErrorState, Hint, LoadingState, tone } from "@/components/app/common";
import { OutcomeBadge, outcomeOf, Reward } from "@/components/app/trials-table";
import { useTrajectory } from "@/components/app/trajectory-context";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useTrial, useTrialPage, type Step, type Trial } from "@/lib/api";
import { cn } from "@/lib/cn";
import { absoluteTime, duration, num, pct } from "@/lib/format";
import { useI18n } from "@/lib/i18n";

const VIRTUALIZE_OVER = 30;

const Markdown = lazy(() => import("@/components/app/markdown"));

/** Markdown with fenced blocks in the collapsible code style; plain text until the renderer chunk loads. */
function MD({ text, className }: { text: string; className?: string }) {
  return (
    <Suspense fallback={<p className={cn("whitespace-pre-wrap break-words", className)}>{text}</p>}>
      <Markdown text={text} className={className} block={(code, lang) => <Code lang={lang}>{code}</Code>} />
    </Suspense>
  );
}

/** Folds long content behind "Show more" (height cap + fade), keyed off the text size. */
function Fold({ long, children, maxH = "max-h-[144px]" }: { long: boolean; children: ReactNode; maxH?: string }) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useState(false);
  return (
    <div>
      <div className={cn(long && !expanded && cn(maxH, "overflow-hidden [mask-image:linear-gradient(to_bottom,black_70%,transparent)]"))}>{children}</div>
      {long ? (
        <button type="button" className="mt-1 text-[11px] text-muted-foreground hover:text-foreground" onClick={() => setExpanded((e) => !e)}>
          {expanded ? t("traj.showLess") : t("traj.showMore")}
        </button>
      ) : null}
    </div>
  );
}

export function TrajectoryDialog() {
  const { t } = useI18n();
  const { trialId, close, open, neighbours } = useTrajectory();
  const q = useTrial(trialId);
  const trial = q.data?.trial_id === trialId ? q.data : undefined;
  const { prev, next } = neighbours();
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: 0 });
  }, [trialId]);

  useEffect(() => {
    if (!trialId) return;
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.closest("input, textarea, [contenteditable=true]") || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "j" && next) open(next);
      if (e.key === "k" && prev) open(prev);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [trialId, prev, next, open]);

  return (
    <Dialog open={!!trialId} onOpenChange={(o) => !o && close()}>
      <DialogContent className="flex h-[min(860px,calc(100svh-2rem))] max-h-[calc(100svh-2rem)] min-h-0 flex-col gap-0 overflow-hidden p-0 text-xs sm:max-w-[960px]">
        <DialogHeader className="shrink-0 px-5 pb-3 pt-4 pr-24">
          <div className="flex min-w-0 items-center gap-2">
            <DialogTitle className="truncate py-0.5 leading-6" title={trialId ?? ""}>{trialId}</DialogTitle>
            {trial ? <OutcomeBadge trial={trial} /> : null}
          </div>
          <DialogDescription asChild>
            <div className="mt-1.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-[11px] font-normal text-muted-foreground">
              {trial ? (
                <>
                  <span>{trial.dataset}</span>
                  <span aria-hidden>·</span>
                  <span>{trial.node}</span>
                  <span aria-hidden>·</span>
                  <span>policy v{trial.policy_ver}</span>
                  <span aria-hidden>·</span>
                  <span>{trial.is_solvable ? t("traj.solvable") : t("traj.underdetermined")}</span>
                  {trial.ts_ms ? (
                    <>
                      <span aria-hidden>·</span>
                      <span>{absoluteTime(trial.ts_ms)}</span>
                    </>
                  ) : null}
                </>
              ) : (
                <span>{t("traj.loading")}</span>
              )}
            </div>
          </DialogDescription>
        </DialogHeader>
        {prev || next ? (
          <div className="absolute right-12 top-3 flex items-center">
            <NavButton label={t("traj.prevTrial")} disabled={!prev} onClick={() => prev && open(prev)}><ChevronLeft /></NavButton>
            <NavButton label={t("traj.nextTrial")} disabled={!next} onClick={() => next && open(next)}><ChevronRight /></NavButton>
          </div>
        ) : null}

        <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto overscroll-contain border-t bg-muted/15 p-4 sm:p-5">
          {q.isPending || (!trial && !q.isError) ? <LoadingState className="h-full" /> : null}
          {q.isError ? <ErrorState message={q.error.message} onRetry={() => void q.refetch()} /> : null}
          {trial ? <TrajectoryBody key={trial.trial_id} trial={trial} scrollRef={scrollRef} /> : null}
        </div>
      </DialogContent>
    </Dialog>
  );
}

function NavButton({ label, disabled, onClick, children }: { label: string; disabled: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="ghost" size="icon" className="size-7 rounded-md text-muted-foreground" disabled={disabled} onClick={onClick} aria-label={label}>{children}</Button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

type StepFilter = "all" | "errors" | "nocmd" | "web";

function TrajectoryBody({ trial: tr, scrollRef }: { trial: Trial; scrollRef: React.RefObject<HTMLDivElement | null> }) {
  const { t } = useI18n();
  const steps = useMemo(() => tr.steps ?? [], [tr.steps]);
  const toolCalls = steps.filter((s) => s.bash_cmd).length;
  const failed = steps.filter((s) => s.bash_cmd && s.exit_code !== 0).length;
  let repeated = 0;
  let prevCmd = "";
  for (const s of steps) {
    if (!s.bash_cmd) continue;
    if (prevCmd && s.bash_cmd === prevCmd) repeated++;
    prevCmd = s.bash_cmd;
  }
  const noCmd = steps.filter((s, i) => !s.bash_cmd && i !== steps.length - 1).length;
  const searches = steps.filter((s) => toolOf(s.bash_cmd).kind === "web_search").length;
  const fetches = steps.filter((s) => toolOf(s.bash_cmd).kind === "web_fetch").length;
  const [filter, setFilter] = useState<StepFilter>("all");

  const visible = useMemo(
    () =>
      steps
        .map((s, i) => ({ s, i }))
        .filter(({ s, i }) => {
          if (filter === "errors") return !!s.bash_cmd && s.exit_code !== 0;
          if (filter === "nocmd") return !s.bash_cmd && i !== steps.length - 1;
          if (filter === "web") return toolOf(s.bash_cmd).kind !== "bash";
          return true;
        }),
    [steps, filter],
  );

  return (
    <div className="space-y-4">
      <div className={cn("grid grid-cols-2 gap-2", tr.is_eval ? "sm:grid-cols-4" : "sm:grid-cols-5")}>
        {!tr.is_eval ? <Field label={t("col.reward")} hint={t("hint.reward")}><Reward value={tr.reward} /></Field> : null}
        <Field label={t("col.holdout")} hint={t("hint.holdout")}>{pct(tr.frac)}</Field>
        <Field label={t("traj.toolCalls")} hint={t("traj.toolCallsHint")}>
          {toolCalls}
          {repeated > 0 || failed > 0 || searches + fetches > 0 ? (
            <div className="mt-0.5 flex flex-wrap gap-x-2 text-[11px] font-normal">
              {searches + fetches > 0 ? (
                <span className="text-muted-foreground">
                  {[
                    toolCalls - searches - fetches ? t("traj.nShell", { n: toolCalls - searches - fetches }) : "",
                    searches ? t("traj.nSearch", { n: searches }) : "",
                    fetches ? t("traj.nFetch", { n: fetches }) : "",
                  ].filter(Boolean).join(" · ")}
                </span>
              ) : null}
              {repeated > 0 ? <span className="text-amber-700 dark:text-amber-400">{t("traj.repeated", { n: repeated })}</span> : null}
              {failed > 0 ? <span className="text-destructive">{t("traj.failed", { n: failed })}</span> : null}
            </div>
          ) : null}
        </Field>
        <Field label={t("traj.tokens")}>{num(tr.n_toks)}</Field>
        <Field label={t("col.duration")}>{duration(tr.wall_s)}</Field>
      </div>

      <Behaviour trial={tr} />

      {(tr.group_size ?? 0) > 1 && tr.task_id ? <Siblings group={tr.task_id} current={tr.trial_id} /> : null}

      {!tr.prompt && !steps.length ? (
        <div className="rounded-lg bg-card px-4 py-8 text-center text-muted-foreground">
          <p className="text-sm text-foreground">{t("traj.noTranscript")}</p>
          <p className="mx-auto mt-1 max-w-md">{t("traj.noTranscriptBody")}</p>
        </div>
      ) : null}

      {tr.prompt ? (
        <Block label={t("traj.task")} copy={tr.prompt}>
          <Prose text={tr.prompt} />
        </Block>
      ) : null}

      {steps.length > 3 && (failed > 0 || noCmd > 0 || searches + fetches > 0) ? (
        <Tabs value={filter} onValueChange={(v) => setFilter(v as StepFilter)}>
          <TabsList>
            <TabsTrigger value="all">{t("traj.stepsAll")} · {steps.length}</TabsTrigger>
            {failed ? <TabsTrigger value="errors">{t("traj.stepsErrors")} · {failed}</TabsTrigger> : null}
            {searches + fetches ? <TabsTrigger value="web">{t("traj.stepsWeb")} · {searches + fetches}</TabsTrigger> : null}
            {noCmd ? <TabsTrigger value="nocmd">{t("traj.stepsNoCmd")} · {noCmd}</TabsTrigger> : null}
          </TabsList>
        </Tabs>
      ) : null}

      {!visible.length && steps.length ? <p className="py-6 text-center text-muted-foreground">{t("traj.stepsNone")}</p> : null}
      {visible.length > VIRTUALIZE_OVER ? (
        <VirtualSteps items={visible} steps={steps} scrollRef={scrollRef} />
      ) : (
        <ol className="space-y-2">
          {visible.map(({ s, i }) => (
            <StepItem key={i} step={s} index={i} last={i === steps.length - 1} prev={steps[i - 1]} />
          ))}
        </ol>
      )}
    </div>
  );
}

function VirtualSteps({ items, steps, scrollRef }: { items: { s: Step; i: number }[]; steps: Step[]; scrollRef: React.RefObject<HTMLDivElement | null> }) {
  const listRef = useRef<HTMLOListElement>(null);
  const [margin, setMargin] = useState(0);
  useLayoutEffect(() => {
    if (listRef.current) setMargin(listRef.current.offsetTop);
  }, [items]);
  const v = useVirtualizer({
    count: items.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 260,
    overscan: 4,
    scrollMargin: margin,
    gap: 8,
  });
  return (
    <ol ref={listRef} className="relative" style={{ height: v.getTotalSize() }}>
      {v.getVirtualItems().map((vi) => {
        const { s, i } = items[vi.index];
        return (
          <div
            key={vi.key}
            data-index={vi.index}
            ref={v.measureElement}
            className="absolute left-0 top-0 w-full"
            style={{ transform: `translateY(${vi.start - margin}px)` }}
          >
            <StepItem step={s} index={i} last={i === steps.length - 1} prev={steps[i - 1]} />
          </div>
        );
      })}
    </ol>
  );
}

/** Other RLOO samples of the same task — jump between them to compare. */
function Siblings({ group, current }: { group: string; current: string }) {
  const { t } = useI18n();
  const { open } = useTrajectory();
  const q = useTrialPage({ group, limit: 50, sort: "reward" }, { interval: 10_000 });
  const rows = q.data?.trials ?? [];
  if (rows.length < 2) return null;
  return (
    <section className="rounded-lg bg-card px-4 pb-3 pt-3">
      <Hint hint={t("traj.siblingsHint")} className="text-xs font-medium">{t("traj.siblings")}</Hint>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {rows.map((r) => {
          const o = outcomeOf(r);
          const isCurrent = r.trial_id === current;
          return (
            <button
              key={r.trial_id}
              type="button"
              disabled={isCurrent}
              onClick={() => open(r.trial_id)}
              title={r.trial_id}
              className={cn(
                "flex items-center gap-2 rounded-md border px-2.5 py-1.5 text-left transition-colors",
                isCurrent ? "border-foreground/30 bg-background" : "border-transparent bg-foreground/[0.05] hover:bg-foreground/[0.09]",
              )}
            >
              <span className={cn("size-1.5 rounded-full", o.label === "out.passed" ? "bg-emerald-500" : o.variant === "destructive" ? "bg-destructive" : "bg-muted-foreground/50")} />
              <span className="max-w-40 truncate">{isCurrent ? t("traj.current") : r.trial_id.replace(group, "").replace(/^[_-]/, "") || r.trial_id}</span>
              <Reward value={r.reward} />
              <span className="text-muted-foreground">{t("traj.steps", { n: r.turns })}</span>
            </button>
          );
        })}
      </div>
    </section>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="rounded-lg bg-card px-3 py-2.5">
      <Hint hint={hint} className="text-[11px] text-muted-foreground">{label}</Hint>
      <div className="mt-1 text-sm font-medium tabular-nums">{children}</div>
    </div>
  );
}

/** Only surface behaviours that actually happened — absent flags add no information. */
function Behaviour({ trial: tr }: { trial: Trial }) {
  const { t } = useI18n();
  const items: { label: string; className: string; hint: string }[] = [];
  if (tr.verified) items.push({ label: t("traj.verified"), className: tone.success, hint: t("traj.verifiedHint") });
  if (tr.pivoted) items.push({ label: t("traj.pivoted"), className: tone.info, hint: t("traj.pivotedHint") });
  if (tr.said_done) items.push({ label: t("traj.saidDone"), className: "", hint: t("traj.saidDoneHint") });
  if (tr.said_unknown) items.push({ label: t("traj.saidUnknown"), className: "", hint: t("traj.saidUnknownHint") });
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

const StepItem = memo(function StepItem({ step: s, index, last, prev }: { step: Step; index: number; last: boolean; prev?: Step }) {
  const { t } = useI18n();
  const repeated = !!prev && prev.assistant.trim() !== "" && prev.assistant.trim() === s.assistant.trim();
  const unparsedShell = !s.bash_cmd && /```(bash|sh|shell)?\s*\n/.test(s.assistant);
  const tool = useMemo(() => toolOf(s.bash_cmd), [s.bash_cmd]);
  const { reasoning, reply } = useMemo(() => splitAssistant(s.assistant, tool.arg), [s.assistant, tool.arg]);

  let status: ReactNode;
  if (s.bash_cmd && tool.kind !== "bash") {
    const ms = duration(s.exec_ms / 1000);
    status = (
      <span className={cn("tabular-nums", s.exit_code === 0 ? "text-muted-foreground" : "text-destructive")}>
        {s.exit_code === 0 ? t("traj.webStatus", { ms }) : t("traj.webFailed", { ms })}
      </span>
    );
  } else if (s.bash_cmd) {
    status = (
      <span className={cn("tabular-nums", s.exit_code === 0 ? "text-muted-foreground" : "text-destructive")}>
        {t("traj.exit", { code: s.exit_code, ms: s.exec_ms.toFixed(0) })}
      </span>
    );
  } else if (last) {
    status = <span className="text-muted-foreground">{t("traj.final")}</span>;
  } else {
    status = <span className="text-amber-700 dark:text-amber-400">{t("traj.noCommand")}</span>;
  }

  return (
    <li className="list-none rounded-lg bg-card">
      <header className="flex items-center justify-between gap-3 px-4 pt-3">
        <span className="text-xs font-medium">
          {t("traj.turn", { n: s.turn })}
          {/* Only mention the step index when it diverges from the turn number. */}
          {s.turn !== index + 1 ? <span className="ml-1.5 font-normal text-muted-foreground">{t("traj.step", { n: index + 1 })}</span> : null}
        </span>
        <span className="text-[11px]">{status}</span>
      </header>
      <div className="space-y-3 px-4 pb-4 pt-2">
        {repeated ? <Note>{t("traj.repeat")}</Note> : null}
        {reasoning ? <Reasoning text={reasoning} /> : null}
        {reply ? <Prose text={reply} omitCode={tool.arg} /> : !reasoning ? <p className="text-muted-foreground">{t("traj.empty")}</p> : null}
        {unparsedShell ? <Note>{t("traj.unparsed")}</Note> : null}
        {tool.kind === "web_search" ? <WebSearchCall query={tool.arg} step={s} /> : null}
        {tool.kind === "web_fetch" ? <WebFetchCall url={tool.arg} step={s} /> : null}
        {s.bash_cmd && tool.kind === "bash" ? (
          <div className="space-y-1.5">
            <Label icon={<TerminalSquare className="size-3.5" />} copy={s.bash_cmd}>{t("traj.command")}</Label>
            <Code lang="bash">{s.bash_cmd}</Code>
            {s.stdout ? (
              <>
                <Label icon={<CornerDownRight className="size-3.5" />} copy={s.stdout}>{t("traj.output")}</Label>
                <Code muted>{s.stdout}</Code>
              </>
            ) : null}
            {s.stderr ? (
              <>
                <Label icon={<CornerDownRight className="size-3.5" />} copy={s.stderr} className="text-destructive">{t("traj.errorOutput")}</Label>
                <Code error>{s.stderr}</Code>
              </>
            ) : null}
            {!s.stdout && !s.stderr ? <p className="pl-5 text-[11px] text-muted-foreground">{t("traj.noOutput")}</p> : null}
          </div>
        ) : null}
      </div>
    </li>
  );
});

type ToolKind = "bash" | "web_search" | "web_fetch";

/** The engine records web tools in `bash_cmd` as "[web_search] <query>" / "[web_fetch] <url>". */
function toolOf(cmd: string): { kind: ToolKind; arg: string } {
  const m = /^\[(web_search|web_fetch)\] ([\s\S]*)$/.exec(cmd ?? "");
  return m ? { kind: m[1] as ToolKind, arg: m[2].trim() } : { kind: "bash", arg: cmd ?? "" };
}

type SearchHit = { title: string; url: string; snippet: string };

/** Parses the engine's search formatting: "[n] title\nURL: …\nSnippet: …" blocks. */
function parseSearch(out: string): SearchHit[] {
  const hits: SearchHit[] = [];
  for (const block of out.split(/^\[\d+\] /m).slice(1)) {
    const lines = block.split("\n");
    const url = lines.find((l) => l.startsWith("URL: "))?.slice(5).trim() ?? "";
    const si = lines.findIndex((l) => l.startsWith("Snippet: "));
    const snippet = si >= 0 ? [lines[si].slice(9), ...lines.slice(si + 1)].join(" ") : "";
    if (url) hits.push({ title: lines[0].trim() || url, url, snippet: snippet.replace(/#+\s*/g, "").replace(/\s+/g, " ").trim() });
  }
  return hits;
}

function splitUrl(url: string): { host: string; path: string } {
  try {
    const u = new URL(url);
    const path = decodeURIComponent(u.pathname + u.search).replace(/\/$/, "");
    return { host: u.hostname.replace(/^www\./, ""), path };
  } catch {
    return { host: url, path: "" };
  }
}

function safeHref(url: string) {
  return /^https?:\/\//i.test(url) ? url : undefined;
}

function WebSearchCall({ query, step: s }: { query: string; step: Step }) {
  const { t } = useI18n();
  const hits = useMemo(() => parseSearch(s.stdout), [s.stdout]);
  return (
    <div className="space-y-1.5">
      <Label icon={<Compass className="size-3.5" />} copy={query}>{t("traj.webSearch")}</Label>
      <div className="flex items-center gap-2 rounded-md bg-muted px-3 py-2 text-[13px]">
        <span className="break-words">{query}</span>
      </div>
      {s.stderr ? (
        <Code error>{s.stderr}</Code>
      ) : hits.length ? (
        <>
          <Label icon={<CornerDownRight className="size-3.5" />} copy={s.stdout}>{t("traj.results", { n: hits.length })}</Label>
          <ul className="divide-y divide-border/60 rounded-md bg-muted/70">
            {hits.map((h, i) => {
              const { host, path } = splitUrl(h.url);
              return (
                <li key={i}>
                  <a href={safeHref(h.url)} target="_blank" rel="noopener noreferrer" className="group/hit block px-3 py-2.5 transition-colors hover:bg-foreground/[0.05]">
                    <div className="flex min-w-0 items-baseline gap-1.5 text-[11px] text-muted-foreground">
                      <span className="shrink-0 text-foreground/80">{host}</span>
                      <span className="truncate">{path}</span>
                    </div>
                    <div className="mt-0.5 text-[13px] font-medium leading-5 group-hover/hit:underline">{h.title}</div>
                    {h.snippet ? <p className="mt-0.5 line-clamp-2 text-[12px] leading-5 text-muted-foreground">{h.snippet}</p> : null}
                  </a>
                </li>
              );
            })}
          </ul>
        </>
      ) : s.stdout ? (
        <>
          <Label icon={<CornerDownRight className="size-3.5" />} copy={s.stdout}>{t("traj.output")}</Label>
          <Code muted>{s.stdout}</Code>
        </>
      ) : (
        <p className="pl-5 text-[11px] text-muted-foreground">{t("traj.noResults")}</p>
      )}
    </div>
  );
}

function WebFetchCall({ url, step: s }: { url: string; step: Step }) {
  const { t } = useI18n();
  const { host, path } = splitUrl(url);
  const m = /^# (.*)\n+/.exec(s.stdout);
  const title = m?.[1].trim() ?? "";
  // Extracted page text separates every line with blank lines; keep one line per paragraph.
  const body = (m ? s.stdout.slice(m[0].length) : s.stdout).replace(/\n[ \t]*(\n[ \t]*)+/g, "\n\n").trim();
  return (
    <div className="space-y-1.5">
      <Label icon={<Globe className="size-3.5" />} copy={url}>{t("traj.webFetch")}</Label>
      <a
        href={safeHref(url)}
        target="_blank"
        rel="noopener noreferrer"
        className="flex min-w-0 items-center gap-2 rounded-md bg-muted px-3 py-2 text-[13px] transition-colors hover:bg-foreground/[0.08]"
        title={url}
      >
        <span className="shrink-0">{host}</span>
        <span className="truncate text-muted-foreground">{path}</span>
        <ExternalLink className="ml-auto size-3.5 shrink-0 text-muted-foreground" />
      </a>
      {s.stderr ? (
        <Code error>{s.stderr}</Code>
      ) : body || title ? (
        <>
          <Label icon={<CornerDownRight className="size-3.5" />} copy={s.stdout}>{t("traj.page")}</Label>
          <div className="rounded-md bg-muted/70 px-3 py-2.5">
            {title ? <div className="mb-1 text-[13px] font-medium">{title}</div> : null}
            <Fold long={body.length > 1200} maxH="max-h-[180px]">
              <MD text={body} className="text-[12.5px] leading-6 text-foreground/85 [&_p]:my-1" />
            </Fold>
          </div>
        </>
      ) : (
        <p className="pl-5 text-[11px] text-muted-foreground">{t("traj.noOutput")}</p>
      )}
    </div>
  );
}

/**
 * Separate the model's reasoning from its reply. Chat templates usually open `<think>` in the prompt, so the
 * completion carries only the closing tag; a truncated completion may carry only the opening one.
 * Tool-call markup (`<function …>`, `<tool_call>`) is rendered as code, or dropped when it is the executed command.
 */
function splitAssistant(text: string, cmd?: string): { reasoning: string; reply: string } {
  let reasoning = "";
  let reply = text;
  const open = text.indexOf("<think>");
  const close = text.indexOf("</think>");
  if (close >= 0) {
    reasoning = text.slice(open >= 0 && open < close ? open + 7 : 0, close);
    reply = (open > 0 && open < close ? text.slice(0, open) : "") + text.slice(close + 8);
  } else if (open >= 0) {
    reasoning = text.slice(open + 7);
    reply = text.slice(0, open);
  }
  reply = reply.replace(/<(function|tool_call)\b[^>]*>([\s\S]*?)(?:<\/\1>|$)/g, (_, tag: string, inner: string) => {
    const body = tag === "function" ? inner.replace(/<param\b[^>]*>([\s\S]*?)<\/param>/g, "$1").trim() : inner.trim();
    if (cmd && (body === cmd.trim() || body.includes(cmd.trim()))) return "";
    return `\n\`\`\`\n${body}\n\`\`\`\n`;
  });
  return { reasoning: reasoning.trim(), reply: reply.trim() };
}

/** The model's thinking: plain grey text, so it reads apart from replies, commands and output. */
function Reasoning({ text }: { text: string }) {
  return (
    <Fold long={text.length > 600 || text.split("\n").length > 8}>
      <MD text={text} className="text-[13px] leading-6 text-muted-foreground" />
    </Fold>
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
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  const label = copied ? t("common.copied") : t("common.copy");
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="size-7 shrink-0 rounded-md text-muted-foreground [&_svg]:size-3.5"
          aria-label={label}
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
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

const CLAMP_LINES = 14;

const MAX_HIGHLIGHT = 20_000;

/** Highlighted HTML for `code` once the highlighter chunk has loaded; null for plain text. */
function useHighlight(code: string, lang?: string) {
  const [html, setHtml] = useState<string | null>(null);
  useEffect(() => {
    setHtml(null);
    if (!lang || code.length > MAX_HIGHLIGHT) return;
    let alive = true;
    void import("@/lib/highlight").then(({ highlight }) => {
      if (alive) setHtml(highlight(code, lang.toLowerCase()));
    });
    return () => {
      alive = false;
    };
  }, [code, lang]);
  return html;
}

function Code({ children, muted, error, plain, lang }: { children: string; muted?: boolean; error?: boolean; plain?: boolean; lang?: string }) {
  const { t } = useI18n();
  const html = useHighlight(children, error || plain ? undefined : lang);
  const lines = children.split("\n").length;
  const [expanded, setExpanded] = useState(false);
  // Prose (fetched pages) is few lines of long paragraphs, so it also folds by length.
  const long = lines > CLAMP_LINES || (!!plain && children.length > 1200);
  const clamp = long && !expanded;
  return (
    <div>
      <pre
        className={cn(
          "overflow-x-auto whitespace-pre-wrap break-words",
          plain
            ? "font-[inherit] text-[12.5px] leading-6 text-foreground/85"
            : cn(
                "rounded-md px-3 py-2.5 font-mono text-[11.5px] leading-[1.6]",
                error ? "bg-destructive/8 text-destructive" : muted ? "bg-muted/70 text-foreground/85" : "bg-muted text-foreground",
              ),
          clamp && (plain ? "max-h-[144px]" : "max-h-[260px]"),
          clamp && "overflow-hidden [mask-image:linear-gradient(to_bottom,black_75%,transparent)]",
          html && "hljs",
        )}
        {...(html ? { dangerouslySetInnerHTML: { __html: html } } : { children })}
      />
      {long ? (
        <button type="button" className="mt-1 text-[11px] text-muted-foreground hover:text-foreground" onClick={() => setExpanded((e) => !e)}>
          {expanded ? t("traj.showLess") : plain ? t("traj.showMore") : t("traj.showAll", { n: lines })}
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
  const body = useMemo(() => {
    let out = text;
    if (omitCode?.trim()) {
      out = out.replace(/```[\w+-]*[^\n]*\n?([\s\S]*?)(?:```|$)/g, (block, inner: string) => (inner.trim() === omitCode.trim() ? "" : block));
    }
    return out.replace(/\n{3,}/g, "\n\n").trim();
  }, [text, omitCode]);
  if (!body) return null;
  return <MD text={body} className="text-[13px] leading-6 text-foreground" />;
}

/** Reusable collapsible tool card sharing the exact TrajectoryDialog renderers (Web search / Web fetch / Bash). */
/** One tool call in a chat: a quiet one-line summary that expands to the same renderers as trajectories. */
export function CollapsibleToolTrace({ name, arg, exitCode, output, wallMs }: { name: string; arg: string; exitCode: number; output: string; wallMs: number }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const ok = exitCode === 0;
  const Icon = name === "web_search" ? Compass : name === "web_fetch" ? Globe : TerminalSquare;
  const verb = name === "web_search" ? t("ss.searched") : name === "web_fetch" ? t("ss.read") : t("ss.ranShell");
  const shown = name === "web_fetch" ? (() => { try { const u = new URL(arg); return u.hostname.replace(/^www\./, "") + decodeURIComponent(u.pathname).replace(/\/$/, ""); } catch { return arg; } })() : arg.split("\n")[0];
  const step: Step = { turn: 1, assistant: "", bash_cmd: name === "bash" ? arg : `[${name}] ${arg}`, exit_code: exitCode, stdout: ok ? output : "", stderr: ok ? "" : output, exec_ms: wallMs };
  return (
    <div>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="group/tool flex w-full items-center gap-2 py-1.5 text-left text-[12.5px]"
      >
        <Icon className="size-3.5 shrink-0 text-muted-foreground transition-colors group-hover/tool:text-foreground" />
        <span className="shrink-0 text-muted-foreground transition-colors group-hover/tool:text-foreground">{verb}</span>
        <span className={cn("min-w-0 flex-1 truncate", name === "bash" && "font-mono text-[11.5px]")}>{shown}</span>
        {!ok ? <span className="shrink-0 text-[11px] text-destructive">{t("ss.failedCall")}</span> : null}
        <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground">{duration(wallMs / 1000)}</span>
        <ChevronDown className={cn("size-3.5 shrink-0 text-muted-foreground transition-[transform,color] group-hover/tool:text-foreground", !open && "-rotate-90")} />
      </button>
      {open ? (
        <div className="pb-2 pl-5.5 pt-1">
          {name === "web_search" ? (
            <WebSearchCall query={arg} step={step} />
          ) : name === "web_fetch" ? (
            <WebFetchCall url={arg} step={step} />
          ) : (
            <div className="space-y-1.5">
              <Code lang="bash">{arg}</Code>
              {output ? <Code muted={ok} error={!ok}>{output}</Code> : <p className="text-[11px] text-muted-foreground">{t("traj.noOutput")}</p>}
            </div>
          )}
        </div>
      ) : null}
    </div>
  );
}

/** Markdown in the trajectory style (lazy renderer, collapsible fenced code). */
export { MD as TrajectoryMarkdown };
