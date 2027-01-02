import {
  ArrowUp,
  Brain,
  ChevronDown,
  ChevronRight,
  FolderOpen,
  GitBranch,
  Loader2,
  MessageSquarePlus,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import Markdown from "@/components/app/markdown";
import { CollapsibleToolTrace } from "@/components/app/trajectory-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cn";

interface SessionToolTrace {
  name: string;
  arg: string;
  exit_code: number;
  output: string;
  wall_ms: number;
}

interface SessionMessage {
  role: "user" | "assistant";
  thinking?: string;
  content: string;
  tools?: SessionToolTrace[];
  checkpoint_id?: string;
  tokens?: number;
  wall_ms?: number;
  ts_ms: number;
}

interface SessionSummary {
  id: string;
  title: string;
  work_dir: string;
  checkpoint_id: string;
  branch: string;
  turns: number;
  created_ms: number;
  updated_ms: number;
}

interface ChatSession extends SessionSummary {
  messages: SessionMessage[];
}

const STARTERS = [
  "Use python3 in bash to compute the first 15 Fibonacci numbers and check A000045 on oeis.org.",
  "Search local arXiv for 'Looped Transformer' papers and summarize the top hit.",
  "Inspect the workspace with bash, write a small C++20 hello test, compile and run it.",
];

function ThinkingBlock({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-border/60 bg-muted/20 text-xs">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left text-[11px] text-muted-foreground transition-colors hover:text-foreground"
      >
        {open ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
        <Brain className="size-3" />
        <span>Thought process</span>
      </button>
      {open ? (
        <div className="max-h-64 overflow-auto border-t border-border/50 px-3 py-2 text-[11px] leading-relaxed text-muted-foreground whitespace-pre-wrap">
          {text}
        </div>
      ) : null}
    </div>
  );
}

export function SessionsPage() {
  const [list, setList] = useState<SessionSummary[]>([]);
  const [active, setActive] = useState<ChatSession | null>(null);
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [liveThink, setLiveThink] = useState("");
  const [liveText, setLiveText] = useState("");
  const [liveTools, setLiveTools] = useState<SessionToolTrace[]>([]);
  const [runningTool, setRunningTool] = useState<{ name: string; arg: string } | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const fetchList = useCallback(async () => {
    try {
      const r = await fetch("/api/sessions");
      if (!r.ok) return;
      const d = (await r.json()) as { sessions?: SessionSummary[] };
      setList(d.sessions ?? []);
    } catch {
      /* ignore */
    }
  }, []);

  const openSession = useCallback(async (id: string) => {
    try {
      const r = await fetch(`/api/sessions/${encodeURIComponent(id)}`);
      if (!r.ok) return;
      const d = (await r.json()) as ChatSession & { error?: string };
      if (!d.error) setActive(d);
    } catch {
      /* ignore */
    }
  }, []);

  const createSession = useCallback(async (): Promise<ChatSession | null> => {
    try {
      const r = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "New session" }),
      });
      if (!r.ok) return null;
      const s = (await r.json()) as ChatSession;
      setActive(s);
      await fetchList();
      return s;
    } catch {
      toast.error("Failed to create session");
      return null;
    }
  }, [fetchList]);

  const deleteSession = async (id: string) => {
    await fetch(`/api/sessions/${encodeURIComponent(id)}/delete`, { method: "POST" });
    if (active?.id === id) setActive(null);
    await fetchList();
  };

  useEffect(() => {
    void fetchList();
  }, [fetchList]);

  useEffect(() => {
    if (!active && list.length > 0) {
      void openSession(list[0].id);
    }
  }, [active, list, openSession]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [active?.messages.length, sending, liveThink, liveText, liveTools.length, runningTool]);

  const handleSend = async (overrideText?: string) => {
    const content = (overrideText ?? draft).trim();
    if (!content || sending) return;
    setSending(true);
    setDraft("");
    setLiveThink("");
    setLiveText("");
    setLiveTools([]);
    setRunningTool(null);
    try {
      let target = active;
      if (!target) {
        target = await createSession();
        if (!target) return;
      }
      setActive((prev) =>
        prev
          ? {
              ...prev,
              messages: [...prev.messages, { role: "user", content, ts_ms: Date.now() }],
            }
          : prev,
      );
      const r = await fetch(`/api/sessions/${encodeURIComponent(target.id)}/messages/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content }),
      });
      if (!r.ok || !r.body) {
        toast.error("Stream request failed");
        return;
      }
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let curEv = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let idx: number;
        while ((idx = buf.indexOf("\n\n")) !== -1) {
          const frame = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          let dataLine = "";
          curEv = "";
          for (const line of frame.split("\n")) {
            if (line.startsWith("event: ")) curEv = line.slice(7).trim();
            else if (line.startsWith("data: ")) dataLine = line.slice(6);
          }
          if (!dataLine) continue;
          try {
            const payload = JSON.parse(dataLine);
            if (curEv === "think_delta" && payload.delta) {
              setLiveThink((prev) => prev + payload.delta);
            } else if (curEv === "text_delta" && payload.delta) {
              setLiveText((prev) => prev + payload.delta);
            } else if (curEv === "tool_start") {
              setRunningTool({ name: payload.name, arg: payload.arg });
            } else if (curEv === "tool_done") {
              setRunningTool(null);
              setLiveTools((prev) => [...prev, payload as SessionToolTrace]);
            } else if (curEv === "done") {
              setActive(payload as ChatSession);
              setLiveThink("");
              setLiveText("");
              setLiveTools([]);
              setRunningTool(null);
              await fetchList();
            } else if (curEv === "error") {
              toast.error(payload.error || "Session error");
            }
          } catch {
            /* ignore malformed partial frame */
          }
        }
      }
    } catch {
      toast.error("Failed to reach Maxwell inference server");
    } finally {
      setSending(false);
      setRunningTool(null);
    }
  };

  return (
    <div className="flex h-[calc(100vh-3rem)] min-h-[560px] overflow-hidden rounded-xl border border-border bg-card">
      {/* Left Rail: Codex-style Session List */}
      <aside className="flex w-[240px] shrink-0 flex-col border-r border-border bg-muted/20">
        <div className="p-2.5">
          <Button size="sm" className="w-full justify-start gap-2" onClick={() => void createSession()} disabled={sending}>
            <MessageSquarePlus className="size-3.5" />
            New session
          </Button>
        </div>
        <div className="min-h-0 flex-1 space-y-0.5 overflow-y-auto px-2 pb-2">
          {list.length === 0 ? (
            <div className="px-2 py-6 text-center text-xs text-muted-foreground">No sessions yet</div>
          ) : (
            list.map((s) => {
              const isAct = active?.id === s.id;
              return (
                <div
                  key={s.id}
                  onClick={() => void openSession(s.id)}
                  className={cn(
                    "group flex cursor-pointer items-center justify-between gap-1.5 rounded-md px-2.5 py-2 text-xs transition-colors hover:bg-muted",
                    isAct && "bg-muted font-medium text-foreground",
                  )}
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[12px]">{s.title}</div>
                    <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] text-muted-foreground">
                      <span>{s.checkpoint_id || "ckpt_00000000"}</span>
                      <span>·</span>
                      <span>{s.turns} msg</span>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void deleteSession(s.id);
                    }}
                    className="hidden rounded p-1 text-muted-foreground hover:bg-background hover:text-destructive group-hover:block"
                    title="Delete session"
                  >
                    <Trash2 className="size-3" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Right Canvas: Codex Conversation Stream + Composer */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Context Strip */}
        <div className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-border px-4 text-xs">
          <div className="flex min-w-0 items-center gap-2">
            <span className="truncate font-medium text-foreground">{active?.title ?? "Maxwell Codex Session"}</span>
            {active ? (
              <Badge variant="outline" className="hidden font-mono text-[10px] sm:inline-flex">
                <GitBranch className="mr-1 size-3" />
                {active.branch} · {active.checkpoint_id}
              </Badge>
            ) : null}
          </div>
          <div className="flex shrink-0 items-center gap-2 font-mono text-[10px] text-muted-foreground">
            {active ? (
              <span className="hidden items-center gap-1 md:inline-flex">
                <FolderOpen className="size-3" />
                {active.work_dir}
              </span>
            ) : null}
            <Badge variant="secondary" className="font-mono text-[10px]">
              bash · search · fetch
            </Badge>
          </div>
        </div>

        {/* Message Stream */}
        <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto px-4 py-5 sm:px-8">
          {!active || active.messages.length === 0 ? (
            <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center text-center">
              <h2 className="text-lg font-semibold tracking-tight">What should we build or investigate?</h2>
              <p className="mt-1 text-xs text-muted-foreground">
                Live MiniCPM5-2B agent with Seatbelt bash sandbox, 3.22M local arXiv FTS5, 26+ Kiwix ZIMs, OEIS &amp; TinyFish web fallback.
              </p>
              <div className="mt-5 grid w-full gap-2">
                {STARTERS.map((st) => (
                  <button
                    key={st}
                    type="button"
                    disabled={sending}
                    onClick={() => void handleSend(st)}
                    className="rounded-lg border border-border/80 bg-muted/20 px-3.5 py-2.5 text-left text-xs text-foreground/90 transition-colors hover:bg-muted/60"
                  >
                    {st}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-6">
              {active.messages.map((m, idx) =>
                m.role === "user" ? (
                  <div key={idx} className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl bg-muted px-4 py-2.5 text-[13px] leading-relaxed text-foreground whitespace-pre-wrap">
                      {m.content}
                    </div>
                  </div>
                ) : (
                  <div key={idx} className="space-y-2.5">
                    {m.thinking ? <ThinkingBlock text={m.thinking} /> : null}
                    {m.tools && m.tools.length > 0 ? (
                      <div className="space-y-1.5">
                        {m.tools.map((tr, ti) => (
                          <CollapsibleToolTrace
                            key={ti}
                            name={tr.name}
                            arg={tr.arg}
                            exitCode={tr.exit_code}
                            output={tr.output}
                            wallMs={tr.wall_ms}
                          />
                        ))}
                      </div>
                    ) : null}
                    <div className="prose prose-sm dark:prose-invert max-w-none text-[13px] leading-relaxed">
                      <Markdown text={m.content} />
                    </div>
                    <div className="flex items-center gap-2 font-mono text-[10px] text-muted-foreground">
                      <span>{m.checkpoint_id || "ckpt_00000000"}</span>
                      {m.wall_ms ? <span>· {(m.wall_ms / 1000).toFixed(2)}s</span> : null}
                      {m.tokens ? <span>· {m.tokens} tok</span> : null}
                      {m.tools && m.tools.length > 0 ? <span>· {m.tools.length} tool{m.tools.length > 1 ? "s" : ""}</span> : null}
                    </div>
                  </div>
                ),
              )}
              {sending ? (
                <div className="space-y-2.5">
                  {liveThink ? <ThinkingBlock text={liveThink} /> : null}
                  {liveTools.length > 0 ? (
                    <div className="space-y-1.5">
                      {liveTools.map((tr, ti) => (
                        <CollapsibleToolTrace
                          key={ti}
                          name={tr.name}
                          arg={tr.arg}
                          exitCode={tr.exit_code}
                          output={tr.output}
                          wallMs={tr.wall_ms}
                        />
                      ))}
                    </div>
                  ) : null}
                  {runningTool ? (
                    <div className="flex items-center gap-2 rounded-lg border border-border/80 bg-muted/30 px-3 py-2 font-mono text-[11px] text-muted-foreground">
                      <Loader2 className="size-3.5 animate-spin shrink-0" />
                      <span className="font-medium text-foreground">{runningTool.name}</span>
                      <span className="truncate">{runningTool.arg}</span>
                    </div>
                  ) : null}
                  {liveText ? (
                    <div className="prose prose-sm dark:prose-invert max-w-none text-[13px] leading-relaxed">
                      <Markdown text={liveText} />
                    </div>
                  ) : null}
                  {!runningTool ? (
                    <div className="flex items-center gap-2 text-xs text-muted-foreground">
                      <Loader2 className="size-3.5 animate-spin" />
                      <span>Streaming from MiniCPM5-2B...</span>
                    </div>
                  ) : null}
                </div>
              ) : null}
            </div>
          )}
        </div>

        {/* Bottom Codex-style Composer */}
        <div className="shrink-0 border-t border-border bg-background/60 p-3 sm:px-8">
          <div className="mx-auto flex max-w-3xl items-end gap-2 rounded-xl border border-border bg-background px-3 py-2 shadow-xs focus-within:ring-1 focus-within:ring-ring">
            <textarea
              rows={2}
              value={draft}
              disabled={sending}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
              placeholder="Ask Maxwell to run experiments, search arXiv/Kiwix, or write code... (Enter to send, Shift+Enter for newline)"
              className="max-h-40 min-h-[40px] flex-1 resize-none bg-transparent text-[13px] leading-relaxed outline-none placeholder:text-muted-foreground"
            />
            <Button size="icon" className="size-8 shrink-0 rounded-lg" disabled={sending || !draft.trim()} onClick={() => void handleSend()}>
              {sending ? <Loader2 className="size-4 animate-spin" /> : <ArrowUp className="size-4" />}
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
