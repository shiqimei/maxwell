// Chat state shared by the Sessions page and the sidebar's "Chats" mode.
import { useQueryClient } from "@tanstack/react-query";
import { Loader2, SquarePen, Trash2 } from "lucide-react";
import { useSyncExternalStore } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { toast } from "sonner";

import { ConfirmAction } from "@/components/app/confirm-action";
import { deleteSession, useSessions, type SessionTool } from "@/lib/api";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";

/** The turn being generated right now; `sid` is null until the first message of a new chat creates it. */
export type Pending = {
  sid: string | null;
  user: string;
  think: string;
  text: string;
  tools: SessionTool[];
  running: { name: string; arg: string } | null;
  started: number;
};

/* The in-flight turn lives outside React so it survives switching tabs:
 * the stream keeps running, and coming back shows it still "Working". */
let pendingTurn: Pending | null = null;
const pendingSubs = new Set<() => void>();
export const pendingAbort: { current: AbortController | null } = { current: null };
export function setPending(next: Pending | null | ((p: Pending | null) => Pending | null)) {
  pendingTurn = typeof next === "function" ? next(pendingTurn) : next;
  pendingSubs.forEach((f) => f());
}
const subscribePending = (f: () => void) => {
  pendingSubs.add(f);
  return () => void pendingSubs.delete(f);
};
export const usePending = () => useSyncExternalStore(subscribePending, () => pendingTurn);

/** Last chat the user had open, restored when they come back to Chats. */
export const LAST_CHAT_KEY = "maxwell:session";

/** The open chat (from `?id=`) and a way to switch chats from anywhere in the app. */
export function useChatNav() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const id = params.get("id");
  const open = (next: string | null) => {
    // Choosing "New chat" (or deleting the open chat) is remembered too: coming back shows a fresh chat.
    if (!next) localStorage.removeItem(LAST_CHAT_KEY);
    navigate(next ? `/sessions?id=${encodeURIComponent(next)}` : "/sessions");
  };
  return { id, open };
}

export function useRemoveChat() {
  const { t } = useI18n();
  const qc = useQueryClient();
  const { id, open } = useChatNav();
  return async (sid: string) => {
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
}

const row =
  "group relative flex h-8 w-full items-center gap-2.5 rounded-md px-2.5 text-left text-[13px] text-sidebar-foreground/80 transition-colors hover:bg-sidebar-accent hover:text-sidebar-foreground";

/** Sidebar "Chats" mode: New chat + every chat, styled like the RL nav links. */
export function ChatList({ onNavigate }: { onNavigate?: () => void }) {
  const { t } = useI18n();
  const list = useSessions();
  const pending = usePending();
  const { id, open } = useChatNav();
  const remove = useRemoveChat();
  const go = (next: string | null) => {
    open(next);
    onNavigate?.();
  };
  const sessions = list.data ?? [];
  return (
    <div className="space-y-1">
      <button type="button" className={cn(row, !id && "bg-sidebar-accent font-medium text-sidebar-foreground")} onClick={() => go(null)}>
        <span className="flex size-5 shrink-0 items-center justify-center">
          <SquarePen className="size-4 text-sidebar-foreground/70" strokeWidth={1.8} />
        </span>
        {t("ss.new")}
      </button>
      {list.data && sessions.length === 0 ? <p className="px-2.5 py-2 text-[13px] text-sidebar-foreground/60">{t("ss.empty")}</p> : null}
      {sessions.map((s) => {
        const busy = pending?.sid === s.id;
        const name = s.title || t("ss.untitled");
        return (
          <div key={s.id} className={cn(row, "p-0", s.id === id && "bg-sidebar-accent font-medium text-sidebar-foreground")}>
            <button type="button" onClick={() => go(s.id)} className="flex h-full min-w-0 flex-1 items-center gap-2 px-2.5 text-left group-hover:pr-8">
              <span className="min-w-0 flex-1 truncate">{name}</span>
              {busy ? <Loader2 className="size-3 shrink-0 animate-spin text-sidebar-foreground/60" /> : null}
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
                    className="absolute right-1.5 top-1/2 hidden -translate-y-1/2 rounded p-1 text-sidebar-foreground/60 transition-colors hover:text-destructive focus-visible:block group-hover:block"
                  >
                    <Trash2 className="size-3.5" />
                  </button>
                }
              />
            ) : null}
          </div>
        );
      })}
    </div>
  );
}
