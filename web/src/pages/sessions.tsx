import { ArrowDown, ArrowUp, ChevronDown, Compass, FolderOpen, GitBranch, Globe, Loader2, PanelLeftClose, PanelLeftOpen, SquarePen, Sigma, TerminalSquare, Trash2 } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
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
import { duration, num, relativeTime } from "@/lib/format";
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

function IconAction({ hint, children, ...props }: { hint: string; children: ReactNode } & React.ComponentProps<typeof Button>) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="ghost" size="icon" className="size-8 text-muted-foreground hover:text-foreground" aria-label={hint} {...props}>
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent className="max-w-72 break-all">{hint}</TooltipContent>
    </Tooltip>
  );
}

function Thinking({ text, live }: { text: string; live?: boolean }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const shown = live || open;
  return (
    <div>
      <button
        type="button"
        disabled={live}
        onClick={() => setOpen((v) => !v)}
        className="-mx-2 flex items-center gap-1.5 rounded-md px-2 py-1 text-[12.5px] text-muted-foreground transition-colors enabled:hover:bg-foreground/[0.05] enabled:hover:text-foreground"
      >
        {live ? <span className="animate-pulse">{t("ss.thinkingLive")}</span> : <span>{open ? t("ss.hideThinking") : t("ss.showThinking")}</span>}
        {!live ? <ChevronDown className={cn("size-3.5 transition-transform", !open && "-rotate-90")} /> : null}
      </button>
      {shown ? <div className="mt-1 whitespace-pre-wrap text-[13px] leading-relaxed text-muted-foreground">{text.trim()}</div> : null}
    </div>
  );
}

function Tools({ tools }: { tools: SessionTool[] }) {
  if (!tools.length) return null;
  return (
    <div>
      {tools.map((tr, i) => (
        <CollapsibleToolTrace key={i} name={tr.name} arg={tr.arg} exitCode={tr.exit_code} output={tr.output} wallMs={tr.wall_ms} />
      ))}
    </div>
  );
}

function UserBubble({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] whitespace-pre-wrap break-words rounded-2xl bg-foreground/[0.06] px-4 py-2.5 text-sm leading-relaxed">{text}</div>
    </div>
  );
}

function AssistantReply({ m }: { m: SessionMessage }) {
  const { t } = useI18n();
  return (
    <div className="space-y-2">
      {m.thinking?.trim() ? <Thinking text={m.thinking} /> : null}
      <Tools tools={m.tools ?? []} />
      {m.content.trim() ? <TrajectoryMarkdown text={m.content} className="text-sm leading-relaxed" /> : null}
      {m.wall_ms || m.tokens ? (
        <div className="text-[11px] tabular-nums text-muted-foreground">
          <Hint hint={m.checkpoint_id ? t("ss.modelHint", { ckpt: m.checkpoint_id }) : undefined}>
            {t("ss.meta", { s: duration((m.wall_ms ?? 0) / 1000), tok: num(m.tokens ?? 0) })}
          </Hint>
        </div>
      ) : null}
    </div>
  );
}

function LiveReply({ p, now }: { p: Pending; now: number }) {
  const { t } = useI18n();
  const verb = (name: string) => (name === "web_search" ? t("ss.searched") : name === "web_fetch" ? t("ss.read") : t("ss.ranShell"));
  const RunIcon = p.running ? toolIcon(p.running.name) : null;
  return (
    <div className="space-y-2">
      {p.think.trim() ? <Thinking text={p.think} live={!p.text && !p.tools.length && !p.running} /> : null}
      <Tools tools={p.tools} />
      {p.running && RunIcon ? (
        <div className="flex items-center gap-2 py-1.5 text-[12.5px]">
          <RunIcon className="size-3.5 shrink-0 text-muted-foreground" />
          <span className="shrink-0 text-muted-foreground">{verb(p.running.name)}</span>
          <span className={cn("min-w-0 flex-1 truncate", p.running.name === "bash" && "font-mono text-[11.5px]")}>{p.running.arg.split("\n")[0]}</span>
          <Loader2 className="size-3.5 shrink-0 animate-spin text-muted-foreground" />
        </div>
      ) : null}
      {p.text.trim() ? <TrajectoryMarkdown text={p.text} className="text-sm leading-relaxed" /> : null}
      <div className="flex items-center gap-1.5 text-[11px] tabular-nums text-muted-foreground">
        <Loader2 className="size-3 animate-spin" />
        <Hint hint={t("ss.workingHint")}>{t("ss.working", { s: Math.max(0, Math.floor((now - p.started) / 1000)) })}</Hint>
      </div>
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

function copyText(value: string) {
  if (navigator.clipboard) return navigator.clipboard.writeText(value);
  const el = document.createElement("textarea");
  el.value = value;
  document.body.appendChild(el);
  el.select();
  document.execCommand("copy");
  el.remove();
  return Promise.resolve();
}

export function SessionsPage() {
  const { t, lang } = useI18n();
  const qc = useQueryClient();
  const [params, setParams] = useSearchParams();
  const id = params.get("id");
  const list = useSessions();
  const session = useSession(id);
  const ckpts = useCheckpoints();
  const nav = useMainSidebar();

  const [draft, setDraft] = useState("");
  const [selectedCkpt, setSelectedCkpt] = useState<string>("");
  const [pending, setPending] = useState<Pending | null>(null);
  const [now, setNow] = useState(Date.now());
  const [atBottom, setAtBottom] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const effectiveCkpt = selectedCkpt || ckpts.data?.head || "";

  const open = (next: string | null) => setParams(next ? { id: next } : {}, { replace: false });

  // Tick the "Working · Ns" counter.
  useEffect(() => {
    if (!pending) return;
    const h = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(h);
  }, [pending]);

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
        open(sid);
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
        undefined,
        effectiveCkpt || undefined,
      );
      qc.setQueryData(["session", sid], done);
      void qc.invalidateQueries({ queryKey: ["checkpoints"] });
    } catch (e) {
      toast.error(t("ss.sendFailed", { error: e instanceof Error ? e.message : String(e) }));
      setDraft((d) => d || content);
    } finally {
      setPending(null);
      void qc.invalidateQueries({ queryKey: ["sessions"] });
    }
  };

  const remove = async (target: Session) => {
    try {
      await deleteSession(target.id);
      toast.success(t("ss.deleted"));
      qc.removeQueries({ queryKey: ["session", target.id] });
      void qc.invalidateQueries({ queryKey: ["sessions"] });
      open(null);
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
        {messages.map((m, i) => (m.role === "user" ? <UserBubble key={i} text={m.content} /> : <AssistantReply key={i} m={m} />))}
        {showOptimistic ? <UserBubble text={live.user} /> : null}
        {live ? <LiveReply p={live} now={now} /> : null}
      </div>
    );
  }

  return (
    <div className="flex h-[calc(100dvh-3rem)] gap-4 lg:h-dvh">
      {/* Chat list, sitting flush against the main navigation */}
      <aside className="hidden w-60 shrink-0 flex-col px-3 py-6 md:flex">
        <div className="flex items-center gap-1">
          <span className="hidden lg:inline-flex">
            <IconAction hint={nav.collapsed ? t("shell.showSidebar") : t("shell.hideSidebar")} onClick={nav.toggle}>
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
            sessions.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => open(s.id)}
                className={cn(
                  "flex w-full items-baseline gap-2 rounded-md px-2.5 py-2 text-left transition-colors",
                  s.id === id ? "bg-foreground/[0.07] text-foreground" : "text-foreground/80 hover:bg-foreground/[0.04] hover:text-foreground",
                )}
              >
                <span className="min-w-0 flex-1 truncate text-[13px]">{s.title || t("ss.untitled")}</span>
                <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground">
                  {pending?.sid === s.id ? <Loader2 className="size-3 animate-spin" /> : relativeTime(s.updated_ms, lang)}
                </span>
              </button>
            ))
          )}
        </nav>
      </aside>

      {/* Conversation */}
      <section className="flex min-w-0 flex-1 flex-col">
        <header className="flex min-h-8 shrink-0 items-center gap-3 pb-2 pt-6">
          <div className="min-w-0 flex-1">
            {/* On wide screens the highlighted row in the chat list already names the chat. */}
            <h1 className="truncate text-xl font-medium leading-7 md:sr-only">{title}</h1>
          </div>
          {sessions.length > 0 ? (
            <Select value={id ?? ""} onValueChange={(v) => open(v)}>
              <SelectTrigger className="h-8 w-36 text-xs md:hidden" aria-label={t("nav.sessions")}>
                <SelectValue placeholder={t("nav.sessions")} />
              </SelectTrigger>
              <SelectContent>
                {sessions.map((s) => (
                  <SelectItem key={s.id} value={s.id} className="text-xs">{s.title || t("ss.untitled")}</SelectItem>
                ))}
              </SelectContent>
            </Select>
          ) : null}
          <div className="flex shrink-0 items-center gap-1">
            {data && (messages.length || live) ? (
              <Hint hint={t("ss.modelHint", { ckpt: data.checkpoint_id })} className="mr-2 hidden text-xs text-muted-foreground sm:inline">
                {t("ss.modelLabel", { branch: data.branch, ckpt: data.checkpoint_id })}
              </Hint>
            ) : null}
            <span className="md:hidden">
              <IconAction hint={t("ss.new")} onClick={() => open(null)}>
                <SquarePen className="size-4" />
              </IconAction>
            </span>
            {data ? (
              <>
                <IconAction
                  hint={t("ss.folderHint", { path: data.work_dir })}
                  onClick={() => void copyText(data.work_dir).then(() => toast.success(t("ss.copiedPath")))}
                >
                  <FolderOpen className="size-4" />
                </IconAction>
                <ConfirmAction
                  destructive
                  title={t("ss.deleteTitle", { title })}
                  description={t("ss.deleteBody")}
                  confirmLabel={t("ss.delete")}
                  onConfirm={() => void remove(data)}
                  trigger={
                    <span>
                      <IconAction hint={t("ss.delete")} disabled={pending?.sid === data.id}>
                        <Trash2 className="size-4" />
                      </IconAction>
                    </span>
                  }
                />
              </>
            ) : null}
          </div>
        </header>

        <div className="relative min-h-0 flex-1">
          <div
            ref={scrollRef}
            onScroll={(e) => {
              const el = e.currentTarget;
              setAtBottom(el.scrollHeight - el.scrollTop - el.clientHeight < 80);
            }}
            className="h-full overflow-y-auto"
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

        <div className="shrink-0 pb-6 pt-2">
          <form
            className="mx-auto max-w-3xl rounded-2xl bg-foreground/[0.05] px-4 pb-2.5 pt-3 transition-colors focus-within:bg-foreground/[0.07]"
            onSubmit={(e) => {
              e.preventDefault();
              void send(draft);
            }}
          >
            <textarea
              ref={inputRef}
              rows={1}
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
              className="block max-h-[200px] w-full resize-none bg-transparent text-sm leading-relaxed outline-none placeholder:text-muted-foreground"
            />
            <div className="mt-2 flex items-center justify-between gap-3">
              <div className="flex min-w-0 items-center gap-2.5">
                {ckpts.data && ckpts.data.nodes.length > 0 ? (
                  <Select value={effectiveCkpt} onValueChange={setSelectedCkpt} disabled={!!pending}>
                    <SelectTrigger
                      className="h-7 w-auto max-w-[240px] gap-1.5 border-0 bg-foreground/[0.06] px-2.5 font-mono text-[11px] text-foreground/90 shadow-none hover:bg-foreground/[0.1]"
                      aria-label="Checkpoint"
                    >
                      <GitBranch className="size-3 shrink-0 text-muted-foreground" />
                      <SelectValue placeholder="Checkpoint" />
                    </SelectTrigger>
                    <SelectContent align="start">
                      {[...ckpts.data.nodes].reverse().map((nd) => (
                        <SelectItem key={nd.id} value={nd.id} className="font-mono text-[11px]">
                          <span>{nd.id}</span>
                          <span className="ml-1.5 text-muted-foreground">({nd.branch})</span>
                          {nd.is_head ? <span className="ml-1.5 text-emerald-600 dark:text-emerald-400">HEAD</span> : null}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                ) : null}
                <span className="hidden text-[11px] text-muted-foreground sm:inline">{t("ss.keys")}</span>
              </div>
              <Button type="submit" size="icon" className="ml-auto size-8 rounded-full" disabled={!!pending || !draft.trim()} aria-label={t("ss.placeholder")}>
                {pending ? <Loader2 className="size-4 animate-spin" /> : <ArrowUp className="size-4" />}
              </Button>
            </div>
          </form>
        </div>
      </section>
    </div>
  );
}
