// App shell — mirrors grok2api's app-shell (224px sidebar, 1280px content column, mobile sheet).
import { Boxes, Database, FlaskConical, GitBranch, Languages, LayoutDashboard, ListChecks, Menu, PanelLeftClose, Play, type LucideIcon } from "lucide-react";
import { Suspense, useEffect, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";

import { LoadingState } from "@/components/app/common";
import { TrajectoryDialog } from "@/components/app/trajectory-dialog";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { usePipeline } from "@/lib/api";
import { cn } from "@/lib/cn";
import { ChatList } from "@/lib/chats";
import { SidebarProvider, useMainSidebar } from "@/lib/sidebar";
import { duration } from "@/lib/format";
import { useI18n, type Key } from "@/lib/i18n";

/** RL mode of the sidebar; Chats mode lists conversations instead (see ChatList). */
const navigation: { href: string; label: Key; icon: LucideIcon }[] = [
  { href: "/overview", label: "nav.overview", icon: LayoutDashboard },
  { href: "/trials", label: "nav.trials", icon: ListChecks },
  { href: "/jobs", label: "nav.jobs", icon: Play },
  { href: "/checkpoints", label: "nav.checkpoints", icon: GitBranch },
  { href: "/evals", label: "nav.evals", icon: FlaskConical },
  { href: "/tasks", label: "nav.tasks", icon: Boxes },
  { href: "/datasets", label: "nav.datasets", icon: Database },
];

function NavLinks({ onNavigate }: { onNavigate?: () => void }) {
  const { t } = useI18n();
  return (
    <div className="space-y-1">
      {navigation.map(({ href, label, icon: Icon }) => (
        <NavLink
          key={href}
          to={href}
          end={href === "/"}
          onClick={onNavigate}
          className={({ isActive }) =>
            cn(
              "group flex h-8 items-center gap-2.5 rounded-md px-2.5 text-[13px] font-normal text-sidebar-foreground/80 transition-colors hover:bg-sidebar-accent hover:text-sidebar-foreground",
              isActive && "bg-sidebar-accent font-medium text-sidebar-foreground",
            )
          }
        >
          {({ isActive }) => (
            <>
              <span className="flex size-5 shrink-0 items-center justify-center">
                <Icon className={cn("size-4 text-sidebar-foreground/70", isActive && "text-sidebar-foreground")} fill={isActive ? "currentColor" : "none"} fillOpacity={isActive ? 0.14 : 0} strokeWidth={1.8} />
              </span>
              {t(label)}
            </>
          )}
        </NavLink>
      ))}
    </div>
  );
}

const RL_PAGE_KEY = "maxwell:rl-page";

/** One sidebar, two modes: Chats (the default landing) and RL (training pages). The mode follows the URL. */
function SidebarBody({ onNavigate }: { onNavigate?: () => void }) {
  const { t } = useI18n();
  const navigate = useNavigate();
  const { pathname, search } = useLocation();
  const chats = pathname.startsWith("/sessions");
  const nav = useMainSidebar();

  // Switching back to RL returns to whichever RL page was open last.
  useEffect(() => {
    // Only real RL pages count ("/" is just a redirect to Chats).
    if (navigation.some((n) => pathname.startsWith(n.href))) localStorage.setItem(RL_PAGE_KEY, pathname + search);
  }, [pathname, search]);

  return (
    <>
      <div className="flex shrink-0 items-center gap-1">
        <Tabs
          value={chats ? "chats" : "rl"}
          onValueChange={(v) => {
            const last = localStorage.getItem(RL_PAGE_KEY);
            const rl = last && navigation.some((n) => last.startsWith(n.href)) ? last : "/overview";
            navigate(v === "chats" ? "/sessions" : rl);
            onNavigate?.();
          }}
          className="min-w-0 flex-1"
        >
          <TabsList className="w-full">
            <TabsTrigger value="chats" className="flex-1">{t("nav.chats")}</TabsTrigger>
            <TabsTrigger value="rl" className="flex-1">{t("nav.rl")}</TabsTrigger>
          </TabsList>
        </Tabs>
        {chats && !onNavigate ? (
          <Tooltip>
            <TooltipTrigger asChild>
              <Button variant="ghost" size="icon" className="size-8 shrink-0 rounded-full text-sidebar-foreground/70 hover:text-sidebar-foreground" onClick={nav.toggle} aria-label={t("shell.hideSidebar")}>
                <PanelLeftClose className="size-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent>{t("shell.hideSidebar")}</TooltipContent>
          </Tooltip>
        ) : null}
      </div>
      <nav className="mt-5 min-h-0 flex-1 overflow-y-auto overscroll-contain pb-2" aria-label={chats ? t("nav.chats") : t("nav.rl")}>
        {chats ? <ChatList onNavigate={onNavigate} /> : <NavLinks onNavigate={onNavigate} />}
      </nav>
    </>
  );
}

/** Connection + cluster health, in the slot grok2api uses for the account control. */
function SidebarFooter() {
  const { t, lang, setLang } = useI18n();
  const { data: p, isError } = usePipeline();
  const online = !isError && !!p;
  const s = p?.server;
  const healthy = s ? s.workers_healthy === s.workers_total && s.workers_total > 0 : false;
  const label = !online ? t("status.unreachable") : p?.status === "running" ? t("status.running") : t("status.idle");

  return (
    <div className="flex h-9 items-center gap-1 pl-2.5">
      <Tooltip>
        <TooltipTrigger asChild>
          <div className="flex min-w-0 flex-1 cursor-default items-center gap-2 text-xs text-sidebar-foreground/70">
            <span className={cn("size-1.5 shrink-0 rounded-full", !online ? "bg-destructive" : healthy ? "bg-emerald-500" : "bg-amber-500", online && p?.status === "running" && "animate-pulse")} />
            <span className="text-sidebar-foreground">{label}</span>
            {online && s ? <span className="truncate">· {t("status.workers", { h: s.workers_healthy, t: s.workers_total })}</span> : null}
          </div>
        </TooltipTrigger>
        <TooltipContent side="top" align="start" className="max-w-72">
          {online && s ? (
            <div className="space-y-0.5">
              <div>{s.model}</div>
              <div className="opacity-70">{s.host}:{s.http_port} · TCP :{s.tcp_port}</div>
              <div className="opacity-70">{t("status.up", { d: duration(s.uptime_s) })} · {s.sandbox}</div>
            </div>
          ) : (
            t("status.down")
          )}
        </TooltipContent>
      </Tooltip>
      <Tooltip>
        <TooltipTrigger asChild>
          <Button variant="ghost" size="icon" className="size-7 shrink-0 rounded-md text-sidebar-foreground/70 hover:text-sidebar-foreground" onClick={() => setLang(lang === "zh" ? "en" : "zh")} aria-label={t("lang.switch")}>
            <Languages />
          </Button>
        </TooltipTrigger>
        <TooltipContent side="top">{t("lang.switch")}</TooltipContent>
      </Tooltip>
    </div>
  );
}

export function AppShell() {
  return (
    <SidebarProvider>
      <Shell />
    </SidebarProvider>
  );
}

function Shell() {
  const { t } = useI18n();
  const [mobileOpen, setMobileOpen] = useState(false);
  // Chat fills the viewport; every other page keeps the roomy document padding.
  const fullHeight = useLocation().pathname.startsWith("/sessions");
  // Only the chat page offers the collapse toggle, so only it honours the preference.
  const collapsed = useMainSidebar().collapsed && fullHeight;
  return (
    <div className="min-h-screen bg-background">
      <aside className={cn("fixed inset-y-0 left-0 z-30 hidden h-screen w-[224px] flex-col overflow-hidden border-r border-sidebar-border bg-sidebar px-3 py-6", !collapsed && "lg:flex")}>
        <SidebarBody />
        <div className="relative z-10 mt-4 shrink-0 bg-sidebar pt-4">
          <SidebarFooter />
        </div>
      </aside>

      <div className={cn("flex min-h-screen flex-col", !collapsed && "lg:pl-[224px]")}>
        <header className="sticky top-0 z-40 flex h-12 items-center justify-between border-b bg-background px-4 lg:hidden">
          <Button variant="ghost" size="icon" className="size-8" aria-label={t("nav.open")} onClick={() => setMobileOpen(true)}>
            <Menu className="size-4" />
          </Button>
          <span className="text-sm font-semibold">Maxwell</span>
          <span className="size-8" />
        </header>
        <Dialog open={mobileOpen} onOpenChange={setMobileOpen}>
          <DialogContent className="left-0 top-0 flex h-dvh max-w-[224px] translate-x-0 translate-y-0 flex-col rounded-none bg-sidebar px-3 pb-4 pt-12">
            <DialogTitle className="sr-only">Maxwell</DialogTitle>
            <SidebarBody onNavigate={() => setMobileOpen(false)} />
            <SidebarFooter />
          </DialogContent>
        </Dialog>

        <main className={cn("mx-auto w-full max-w-[1280px] flex-1 px-5 sm:px-8", fullHeight ? "max-w-none px-0 py-0 sm:px-0" : "py-8 lg:py-20")}>
          <Suspense fallback={<LoadingState />}>
            <Outlet />
          </Suspense>
        </main>
      </div>
      <TrajectoryDialog />
    </div>
  );
}
