import { ArrowDown, ArrowUp, Check, ChevronRight, Compass, Copy, Globe, Loader2, PanelLeftClose, PanelLeftOpen, SquarePen, Sigma, Square, TerminalSquare, Trash2 } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import { EmptyState, ErrorState, Hint, LoadingState } from "@/components/app/common";
import { ConfirmAction } from "@/components/app/confirm-action";
import { CollapsibleToolTrace, TrajectoryMarkdown } from "@/components/app/trajectory-dialog";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  createSession,
  deleteSession,
  streamSessionMessage,
  useCheckpoints,
  useSession,
  useSessions,
  type Session,
  type SessionMessage,
  type SessionTool,
} from "@/lib/api";
import { cn } from "@/lib/cn";
import { compact, duration } from "@/lib/format";
import { useI18n } from "@/lib/i18n";
import { useMainSidebar } from "@/lib/sidebar";

/** The turn being generated right now; `sid` is null until the first message of a new chat creates it. */
type Pending = {
  sid: string | null;
  user: string;
  think: string;
  text: string;
  tools: SessionTool[];
  running: { name: string; arg: string } | null;
  started: number;
};

const toolIcon = (name: string) => (name === "web_search" ? Compass : name === "web_fetch" ? Globe : TerminalSquare);

const locale = (lang: string) => (lang === "zh" ? "zh-CN" : "en-US");
const shortTime = (ms: number, lang: string) =>
  new Date(ms).toLocaleString(locale(lang), { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

function IconAction({ hint, children, className, ...props }: { hint: string; children: ReactNode } & React.ComponentProps<typeof Button>) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="ghost" size="icon" className={cn("size-8 text-muted-foreground hover:text-foreground", className)} aria-label={hint} {...props}>
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent className="max-w-72 break-all">{hint}</TooltipContent>
    </Tooltip>
  );
}

function CopyAction({ text }: { text: string }) {
  const { t } = useI18n();
  const [done, setDone] = useState(false);
  return (
    <IconAction
      hint={done ? t("common.copied") : t("common.copy")}
      className="size-7"
      onClick={() =>
        void navigator.clipboard?.writeText(text).then(() => {
          setDone(true);
          window.setTimeout(() => setDone(false), 1500);
        })
      }
    >
      {done ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
    </IconAction>
  );
}

/** Codex-style fold: one quiet line ("Worked for 8s") that opens onto the thinking and tool calls. */
function Fold({ label, live, children }: { label: ReactNode; live?: boolean; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const shown = live || open;
  return (
    <div>
      <button
        type="button"
        disabled={live}
        aria-expanded={shown}
        onClick={() => setOpen((v) => !v)}
        className="-mx-2 flex items-center gap-1 rounded-md px-2 py-1 text-[14px] text-muted-foreground transition-colors enabled:hover:text-foreground"
      >
        <span className={cn(live && "animate-pulse")}>{label}</span>
        {!live ? <ChevronRight className={cn("size-4 transition-transform", open && "rotate-90")} /> : null}
      </button>
      {shown ? <div className="mt-2 space-y-2">{children}</div> : null}
    </div>
  );
}

function Thought({ text, peek }: { text: string; peek?: boolean }) {
  const body = "whitespace-pre-wrap text-[13.5px] leading-relaxed text-muted-foreground";
  if (!peek) return <div className={body}>{text}</div>;
  // While streaming, show only the newest three lines: column-reverse pins the bottom, the fade says there's more above.
  return (
    <div className="flex max-h-[calc(3lh)] flex-col-reverse overflow-hidden text-[13.5px] leading-relaxed [mask-image:linear-gradient(to_bottom,transparent,black_1.5em)]">
      <div className={body}>{text.replace(/\n{2,}/g, "\n")}</div>
    </div>
  );
}

function RunningTool({ tool }: { tool: { name: string; arg: string } }) {
  const { t } = useI18n();
  const Icon = toolIcon(tool.name);
  const verb = tool.name === "web_search" ? t("ss.searched") : tool.name === "web_fetch" ? t("ss.read") : t("ss.ranShell");
  return (
    <div className="flex items-center gap-2 py-1.5 text-[12.5px]">
      <Icon className="size-3.5 shrink-0 text-muted-foreground" />
      <span className="shrink-0 text-muted-foreground">{verb}</span>
      <span className={cn("min-w-0 flex-1 truncate", tool.name === "bash" && "font-mono text-[11.5px]")}>{tool.arg.split("\n")[0]}</span>
      <Loader2 className="size-3.5 shrink-0 animate-spin text-muted-foreground" />
    </div>
  );
}

/** Thinking interleaved with tool calls. The server joins each step's non-empty thought with `---`,
 *  so when the counts line up, thought i is what led to tool call i. */
function Process({ think, tools, running, peek }: { think: string; tools: SessionTool[]; running?: { name: string; arg: string } | null; peek?: boolean }) {
  const segs = think.split(/\n+---\n+/).map((s) => s.trim()).filter(Boolean);
  const aligned = segs.length === tools.length || segs.length === tools.length + 1;
  const trace = (tr: SessionTool, i: number) => (
    <CollapsibleToolTrace key={`t${i}`} name={tr.name} arg={tr.arg} exitCode={tr.exit_code} output={tr.output} wallMs={tr.wall_ms} />
  );
  const items: ReactNode[] = [];
  if (aligned) {
    tools.forEach((tr, i) => {
      items.push(<Thought key={`s${i}`} text={segs[i]} peek={peek} />, trace(tr, i));
    });
    if (segs.length > tools.length) items.push(<Thought key="last" text={segs[segs.length - 1]} peek={peek} />);
  } else {
    if (segs.length) items.push(<Thought key="all" text={segs.join("\n\n")} peek={peek} />);
    tools.forEach((tr, i) => items.push(trace(tr, i)));
  }
  if (running) items.push(<RunningTool key="run" tool={running} />);
  return <>{items}</>;
}

// Codex's chat type: system font (SF on macOS), 14px / 1.6, soft near-black.
const replyText = "text-[14px] leading-[1.6] text-foreground/85";

function UserTurn({ text, ts }: { text: string; ts?: number }) {
  const { lang } = useI18n();
  return (
    <div className="group/turn flex flex-col items-end gap-1">
      <div className={cn("max-w-[85%] whitespace-pre-wrap break-words rounded-3xl bg-foreground/[0.06] px-4 py-2.5", replyText)}>{text}</div>
      <div className="flex items-center gap-1 text-[12px] text-muted-foreground opacity-0 transition-opacity focus-within:opacity-100 group-hover/turn:opacity-100">
        {ts ? <span className="px-1 tabular-nums">{shortTime(ts, lang)}</span> : null}
        <CopyAction text={text} />
      </div>
    </div>
  );
}

function AssistantTurn({ m, last }: { m: SessionMessage; last: boolean }) {
  const { t } = useI18n();
  const tools = m.tools ?? [];
  const think = m.thinking?.trim() ?? "";
  const label = tools.length
    ? t("ss.workedFor", { s: duration((m.wall_ms ?? 0) / 1000) })
    : think
      ? m.think_ms
        ? t("ss.thoughtFor", { s: duration(m.think_ms / 1000) })
        : t("ss.thought")
      : null;
  return (
    <div className="group/turn space-y-3">
      {label ? (
        <Fold label={label}>
          <Process think={think} tools={tools} />
        </Fold>
      ) : null}
      {m.content.trim() ? <TrajectoryMarkdown text={m.content} className={replyText} /> : null}
      <div
        className={cn(
          "-ml-1.5 flex items-center gap-1 text-[12px] tabular-nums text-muted-foreground transition-opacity",
          !last && "opacity-0 focus-within:opacity-100 group-hover/turn:opacity-100",
        )}
      >
        <CopyAction text={m.content} />
        {m.tokens || m.checkpoint_id ? (
          <Hint hint={m.checkpoint_id ? t("ss.modelHint", { ckpt: m.checkpoint_id }) : undefined} className="ml-1">
            {[m.tokens ? t("ss.tokens", { n: compact(m.tokens) }) : "", m.checkpoint_id ?? ""].filter(Boolean).join(" · ")}
          </Hint>
        ) : null}
      </div>
    </div>
  );
}

function LiveTurn({ p, now }: { p: Pending; now: number }) {
  const { t } = useI18n();
  const secs = Math.max(0, Math.floor((now - p.started) / 1000));
  return (
    <div className="space-y-3">
      {/* Open while the model works; once the answer starts streaming the process tucks itself away. */}
      <Fold live={!p.text.trim()} label={<Hint hint={t("ss.workingHint")}>{t("ss.workingFor", { s: `${secs}s` })}</Hint>}>
        <Process think={p.think.trim()} tools={p.tools} running={p.running} peek />
      </Fold>
      {p.text.trim() ? <TrajectoryMarkdown text={p.text} className={replyText} /> : null}
    </div>
  );
}

function Hero({ branch, disabled, onPick }: { branch: string; disabled: boolean; onPick: (s: string) => void }) {
  const { t } = useI18n();
  const starters = [
    { icon: Sigma, text: t("ss.starter1") },
    { icon: Compass, text: t("ss.starter2") },
    { icon: TerminalSquare, text: t("ss.starter3") },
  ];
  return (
    <div className="mx-auto flex min-h-full max-w-3xl flex-col justify-center py-10">
      <h2 className="text-xl font-medium">{t("ss.heroTitle")}</h2>
      <p className="mt-2 max-w-xl text-sm leading-relaxed text-muted-foreground">{t("ss.heroBody", { branch })}</p>
      <div className="mt-6 grid gap-2">
        {starters.map(({ icon: Icon, text }) => (
          <button
            key={text}
            type="button"
            disabled={disabled}
            onClick={() => onPick(text)}
            className="flex items-start gap-3 rounded-xl bg-foreground/[0.04] px-4 py-3 text-left text-[13px] leading-relaxed transition-colors hover:bg-foreground/[0.07] disabled:opacity-50"
          >
            <Icon className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
            <span>{text}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

/* The in-flight turn lives outside the component so it survives switching tabs:
 * the stream keeps running, and coming back shows it still "Working". */
let pendingTurn: Pending | null = null;
const pendingSubs = new Set<() => void>();
const pendingAbort: { current: AbortController | null } = { current: null };
function setPending(next: Pending | null | ((p: Pending | null) => Pending | null)) {
  pendingTurn = typeof next === "function" ? next(pendingTurn) : next;
  pendingSubs.forEach((f) => f());
}
const subscribePending = (f: () => void) => {
  pendingSubs.add(f);
  return () => void pendingSubs.delete(f);
};
const usePending = () => useSyncExternalStore(subscribePending, () => pendingTurn);

/** Last chat the user had open, restored when they come back to the tab. */
const LAST_KEY = "maxwell:session";

export function SessionsPage() {
  const { t } = useI18n();
  const qc = useQueryClient();
  const [params, setParams] = useSearchParams();
  const id = params.get("id");
  const list = useSessions();
  const session = useSession(id);
  const ckpts = useCheckpoints();
  const nav = useMainSidebar();

  const [draft, setDraft] = useState("");
  const [selectedCkpt, setSelectedCkpt] = useState<string>("");
  const pending = usePending();
  const [now, setNow] = useState(Date.now());
  const [atBottom, setAtBottom] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const effectiveCkpt = selectedCkpt || ckpts.data?.head || "";
  const ckptNode = ckpts.data?.nodes.find((n) => n.id === effectiveCkpt);
  const abortRef = pendingAbort;

  const open = (next: string | null) => {
    // Choosing "New chat" (or deleting the open chat) is remembered too: coming back shows a fresh chat.
    if (!next) localStorage.removeItem(LAST_KEY);
    setParams(next ? { id: next } : {}, { replace: false });
  };

  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  // Remember whichever chat is open, however it was opened (list, picker, link).
  useEffect(() => {
    if (id) localStorage.setItem(LAST_KEY, id);
  }, [id]);

  // Arriving from the nav (no ?id): reopen the last chat, once the list confirms it still exists.
  const restored = useRef(false);
  useEffect(() => {
    if (restored.current || id) {
      restored.current = true;
      return;
    }
    const last = localStorage.getItem(LAST_KEY);
    if (!last) {
      restored.current = true;
      return;
    }
    if (!list.data) return;
    restored.current = true;
    if (list.data.some((x) => x.id === last)) setParams({ id: last }, { replace: true });
    else localStorage.removeItem(LAST_KEY);
  }, [id, list.data, setParams]);

  // Tick the "Working · Ns" counter.
  useEffect(() => {
    if (!pending) return;
    setNow(Date.now());
    const h = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(h);
  }, [pending?.started]);

  // Opening a chat: land on the latest message and put the cursor in the composer.
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
    setAtBottom(true);
    inputRef.current?.focus();
  }, [id, session.data?.id]);

  // Follow new content only while the reader is already at the bottom.
  const data: Session | undefined = session.data;
  const live = pending && pending.sid === id ? pending : null;
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (el && atBottom) el.scrollTop = el.scrollHeight;
  }, [data?.messages.length, live?.think, live?.text, live?.tools.length, live?.running, atBottom]);

  // Auto-grow the composer up to ~8 lines.
  useLayoutEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [draft]);

  const send = async (text: string) => {
    const content = text.trim();
    if (!content || pending) return;
    setDraft("");
    setAtBottom(true);
    const started = Date.now();
    setNow(started);
    setPending({ sid: id, user: content, think: "", text: "", tools: [], running: null, started });
    const patch = (f: (p: Pending) => Partial<Pending>) => setPending((p) => (p ? { ...p, ...f(p) } : p));
    try {
      let sid = id;
      if (!sid) {
        const created = await createSession();
        sid = created.id;
        qc.setQueryData(["session", sid], created);
        patch(() => ({ sid }));
        // If the user already left the tab, don't rewrite another page's URL; just remember the chat.
        if (mounted.current) open(sid);
        else localStorage.setItem(LAST_KEY, sid);
      }
      const done = await streamSessionMessage(
        sid,
        content,
        {
          onThink: (d) => patch((p) => ({ think: p.think + d })),
          onText: (d) => patch((p) => ({ text: p.text + d })),
          onToolStart: (tool) => patch(() => ({ running: tool })),
          onToolDone: (tool) => patch((p) => ({ running: null, tools: [...p.tools, tool] })),
        },
        (abortRef.current = new AbortController()).signal,
        effectiveCkpt || undefined,
      );
      qc.setQueryData(["session", sid], done);
      void qc.invalidateQueries({ queryKey: ["checkpoints"] });
    } catch (e) {
      if (abortRef.current?.signal.aborted) {
        // Stopped on purpose: show whatever the server kept, no error.
        void qc.invalidateQueries({ queryKey: ["session"] });
      } else {
        toast.error(t("ss.sendFailed", { error: e instanceof Error ? e.message : String(e) }));
        setDraft((d) => d || content);
      }
    } finally {
      abortRef.current = null;
      setPending(null);
      void qc.invalidateQueries({ queryKey: ["sessions"] });
    }
  };

  const remove = async (sid: string) => {
    try {
      await deleteSession(sid);
      toast.success(t("ss.deleted"));
      qc.removeQueries({ queryKey: ["session", sid] });
      void qc.invalidateQueries({ queryKey: ["sessions"] });
      if (sid === id) open(null);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : String(e));
    }
  };

  const sessions = list.data ?? [];
  const liveBranch = ckpts.data ? `${ckpts.data.branch} · ${ckpts.data.head}` : "—";
  const messages = data?.messages ?? [];
  // If the server already recorded the user's message (e.g. a refetch mid-turn), don't show it twice.
  const lastUser = [...messages].reverse().find((m) => m.role === "user");
  const showOptimistic = live && !(lastUser && lastUser.content === live.user && lastUser.ts_ms >= live.started - 5000);
  const title = data?.title || t("ss.untitled");

  let body: ReactNode;
  if (id && session.isError) {
    body = <EmptyState message={t("ss.notFound")} action={<Button size="sm" variant="secondary" onClick={() => open(null)}>{t("ss.new")}</Button>} />;
  } else if (id && !data && !live) {
    body = <LoadingState />;
  } else if (!messages.length && !live) {
    body = <Hero branch={liveBranch} disabled={!!pending} onPick={(s) => void send(s)} />;
  } else {
    body = (
      <div className="mx-auto max-w-3xl space-y-8 py-6">
        {messages.map((m, i) =>
          m.role === "user" ? <UserTurn key={i} text={m.content} ts={m.ts_ms} /> : <AssistantTurn key={i} m={m} last={i === messages.length - 1 && !live} />,
        )}
        {showOptimistic ? <UserTurn text={live.user} ts={live.started} /> : null}
        {live ? <LiveTurn p={live} now={now} /> : null}
      </div>
    );
  }

  return (
    <div className="flex h-[calc(100dvh-3rem)] gap-4 [font-family:ui-sans-serif,-apple-system,BlinkMacSystemFont,system-ui,sans-serif] lg:h-dvh">
      {/* Chat list, sitting flush against the main navigation */}
      <aside className="hidden w-60 shrink-0 flex-col px-3 py-6 md:flex">
        <div className="flex items-center gap-1">
          <span className="hidden lg:inline-flex">
            <IconAction hint={nav.collapsed ? t("shell.showSidebar") : t("shell.hideSidebar")} onClick={nav.toggle} className="rounded-full">
              {nav.collapsed ? <PanelLeftOpen className="size-4" /> : <PanelLeftClose className="size-4" />}
            </IconAction>
          </span>
          <Button variant="secondary" size="sm" className="flex-1 justify-start gap-2" onClick={() => open(null)}>
            <SquarePen className="size-3.5" />
            {t("ss.new")}
          </Button>
        </div>
        <nav className="-mx-1 mt-4 min-h-0 flex-1 space-y-0.5 overflow-y-auto px-1 pb-2">
          {list.isError ? (
            <ErrorState message={String(list.error)} onRetry={() => void list.refetch()} />
          ) : !list.data ? (
            <LoadingState className="min-h-24" />
          ) : sessions.length === 0 ? (
            <p className="px-2.5 py-2 text-[13px] text-muted-foreground">{t("ss.empty")}</p>
          ) : (
            sessions.map((s) => {
              const busy = pending?.sid === s.id;
              const name = s.title || t("ss.untitled");
              return (
                <div
                  key={s.id}
                  className={cn(
                    "group relative rounded-md transition-colors",
                    s.id === id ? "bg-foreground/[0.07] text-foreground" : "text-foreground/80 hover:bg-foreground/[0.04] hover:text-foreground",
                  )}
                >
                  <button type="button" onClick={() => open(s.id)} className="flex w-full items-center gap-2 px-2.5 py-2 text-left group-hover:pr-8">
                    <span className="min-w-0 flex-1 truncate text-[13px]">{name}</span>
                    {busy ? <Loader2 className="size-3 shrink-0 animate-spin text-muted-foreground" /> : null}
                  </button>
                  {!busy ? (
                    <ConfirmAction
                      destructive
                      title={t("ss.deleteTitle", { title: name })}
                      description={t("ss.deleteBody")}
                      confirmLabel={t("ss.delete")}
                      onConfirm={() => void remove(s.id)}
                      trigger={
                        <button
                          type="button"
                          aria-label={t("ss.delete")}
                          className="absolute right-1.5 top-1/2 hidden -translate-y-1/2 rounded p-1 text-muted-foreground transition-colors hover:text-destructive focus-visible:block group-hover:block"
                        >
                          <Trash2 className="size-3.5" />
                        </button>
                      }
                    />
                  ) : null}
                </div>
              );
            })
          )}
        </nav>
      </aside>

      {/* Conversation */}
      <section className="flex min-w-0 flex-1 flex-col">
        {/* Narrow screens have no chat list, so a picker stands in for it (and names the chat). */}
        <header className="flex shrink-0 items-center gap-2 px-5 pt-4 sm:px-8 md:hidden">
          {sessions.length > 0 ? (
            <Select value={id ?? ""} onValueChange={(v) => open(v)}>
              <SelectTrigger className="h-8 min-w-0 flex-1 text-[13px]" aria-label={t("nav.sessions")}>
                <SelectValue placeholder={t("ss.untitled")} />
              </SelectTrigger>
              <SelectContent>
                {sessions.map((s) => (
                  <SelectItem key={s.id} value={s.id} className="text-[13px]">{s.title || t("ss.untitled")}</SelectItem>
                ))}
              </SelectContent>
            </Select>
          ) : (
            <h1 className="flex-1 truncate text-base font-medium">{title}</h1>
          )}
          <IconAction hint={t("ss.new")} onClick={() => open(null)}>
            <SquarePen className="size-4" />
          </IconAction>
          {data ? (
            <ConfirmAction
              destructive
              title={t("ss.deleteTitle", { title })}
              description={t("ss.deleteBody")}
              confirmLabel={t("ss.delete")}
              onConfirm={() => void remove(data.id)}
              trigger={
                <span>
                  <IconAction hint={t("ss.delete")} disabled={pending?.sid === data.id}>
                    <Trash2 className="size-4" />
                  </IconAction>
                </span>
              }
            />
          ) : null}
        </header>

        <div className="relative min-h-0 flex-1">
          <div
            ref={scrollRef}
            onScroll={(e) => {
              const el = e.currentTarget;
              setAtBottom(el.scrollHeight - el.scrollTop - el.clientHeight < 80);
            }}
            className="h-full overflow-y-auto px-5 [scrollbar-gutter:stable_both-edges] sm:px-8"
          >
            {body}
          </div>
          {!atBottom ? (
            <Button
              variant="secondary"
              size="icon"
              className="absolute bottom-3 left-1/2 size-8 -translate-x-1/2 rounded-full"
              aria-label={t("ss.toBottom")}
              onClick={() => scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" })}
            >
              <ArrowDown className="size-4" />
            </Button>
          ) : null}
        </div>

        <div className="shrink-0 px-5 pb-6 pt-2 sm:px-8">
          {/* Codex-style composer: text on top, the model picker and send button bottom-right. */}
          <form
            className="mx-auto max-w-3xl rounded-[22px] border border-foreground/10 bg-popover px-5 pb-3 pt-4 shadow-[0_4px_16px_-8px_rgb(0_0_0/0.12)]"
            onSubmit={(e) => {
              e.preventDefault();
              void send(draft);
            }}
          >
            <textarea
              ref={inputRef}
              rows={2}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  void send(draft);
                }
              }}
              placeholder={t("ss.placeholder")}
              aria-label={t("ss.placeholder")}
              className="block max-h-[200px] w-full resize-none bg-transparent text-[14px] leading-[1.6] outline-none placeholder:text-muted-foreground/70"
            />
            <div className="mt-2 flex items-center justify-end gap-2">
              {ckptNode ? (
                <Select value={ckptNode.id} onValueChange={setSelectedCkpt} disabled={!!pending}>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <SelectTrigger
                        aria-label={t("ss.ckptHint")}
                        className="h-8 w-auto gap-1.5 bg-transparent px-2 text-[14px] text-foreground hover:bg-foreground/[0.05] focus:ring-0 [&>svg]:hidden"
                      >
                        <SelectValue>
                          {ckptNode.branch} <span className="text-muted-foreground">{ckptNode.is_head ? t("ss.live") : ckptNode.id}</span>
                        </SelectValue>
                      </SelectTrigger>
                    </TooltipTrigger>
                    <TooltipContent className="max-w-64">{t("ss.ckptHint")}</TooltipContent>
                  </Tooltip>
                  <SelectContent align="end" className="max-h-80">
                    {[...(ckpts.data?.nodes ?? [])].reverse().map((nd) => (
                      <SelectItem key={nd.id} value={nd.id} className="text-[13px]">
                        <span>{nd.branch}</span>
                        <span className="ml-2 font-mono text-[11.5px] text-muted-foreground">{nd.id}</span>
                        {nd.is_head ? <span className="ml-2 text-muted-foreground">· {t("ss.live")}</span> : null}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              ) : null}
              {pending ? (
                <Button type="button" size="icon" className="size-9 rounded-full" onClick={() => abortRef.current?.abort()} aria-label={t("ss.stop")}>
                  <Square className="size-3.5 fill-current" />
                </Button>
              ) : (
                <Button type="submit" size="icon" className="size-9 rounded-full" disabled={!draft.trim()} aria-label={t("ss.send")}>
                  <ArrowUp className="size-4" />
                </Button>
              )}
            </div>
          </form>
        </div>
      </section>
    </div>
  );
}
