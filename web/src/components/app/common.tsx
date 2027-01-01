// Layout & data-display building blocks, mirroring grok2api's shared components
// (PageHeader, DashboardPanel, DashboardMetric, data-state, pagination, sortable-table-head).
import { AlertCircle, ArrowDown, ArrowUp, ChevronLeft, ChevronRight, ChevronsLeft, ChevronsRight, Inbox, Search, X, type LucideIcon } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { TableHead } from "@/components/ui/table";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/cn";
import { useI18n } from "@/lib/i18n";

export function PageHeader({ title, meta, actions }: { title: string; meta?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="flex min-h-8 shrink-0 flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
      <div className="flex min-w-0 items-center gap-3">
        <h1 className="text-xl font-medium leading-7 text-foreground">{title}</h1>
        {meta}
      </div>
      {actions ? <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div> : null}
    </header>
  );
}

export function Panel({
  title,
  actions,
  children,
  className,
  contentClassName,
}: {
  title: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  contentClassName?: string;
}) {
  return (
    <section className={cn("rounded-lg bg-card p-4 sm:p-5", className)}>
      <header className="flex min-h-8 items-center justify-between gap-3">
        <h2 className="text-sm font-medium">{title}</h2>
        {actions ? <div className="shrink-0">{actions}</div> : null}
      </header>
      <div className={cn("mt-4", contentClassName)}>{children}</div>
    </section>
  );
}

/** Label with a dotted underline that explains itself on hover. */
export function Hint({ hint, children, className }: { hint?: string; children: ReactNode; className?: string }) {
  if (!hint) return <span className={className}>{children}</span>;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span className={cn("cursor-help underline decoration-dotted decoration-muted-foreground/40 underline-offset-4", className)}>{children}</span>
      </TooltipTrigger>
      <TooltipContent className="max-w-64 font-normal">{hint}</TooltipContent>
    </Tooltip>
  );
}

export function Metric({
  icon: Icon,
  label,
  value,
  unit,
  detail,
  hint,
  loading,
}: {
  icon: LucideIcon;
  label: string;
  value: ReactNode;
  unit?: string;
  detail?: string;
  hint?: string;
  loading?: boolean;
}) {
  return (
    <article className="min-h-28 rounded-lg bg-card p-4" aria-busy={loading}>
      <header className="flex min-h-5 items-center justify-between gap-3">
        <Hint hint={hint} className="text-xs text-muted-foreground">{label}</Hint>
        <Icon className="size-4 shrink-0 text-muted-foreground" />
      </header>
      <div className="mt-3 flex min-h-8 items-baseline gap-1.5 text-2xl font-medium tracking-tight tabular-nums">
        {loading ? <Spinner /> : value}
        {!loading && unit ? <span className="text-xs font-normal tracking-normal text-muted-foreground">{unit}</span> : null}
      </div>
      <p className={cn("mt-1.5 min-h-4 truncate text-[11px] text-muted-foreground", loading && "invisible")} title={detail}>{detail}</p>
    </article>
  );
}

/** Table column header that explains domain jargon on hover. */
export function HintHead({ children, hint, className }: { children: ReactNode; hint?: string; className?: string }) {
  return (
    <TableHead className={className}>
      <Hint hint={hint}>{children}</Hint>
    </TableHead>
  );
}

/** Sortable header (grok2api sortable-table-head): click toggles desc → asc; arrow shows the active direction. */
export function SortHead<K extends string>({
  k,
  sort,
  dir,
  onSort,
  hint,
  className,
  children,
}: {
  k: K;
  sort: K;
  dir: "asc" | "desc";
  onSort: (k: K, dir: "asc" | "desc") => void;
  hint?: string;
  className?: string;
  children: ReactNode;
}) {
  const active = sort === k;
  const right = className?.includes("text-right");
  return (
    <TableHead className={className} aria-sort={active ? (dir === "asc" ? "ascending" : "descending") : "none"}>
      <button
        type="button"
        className={cn("group/sort inline-flex items-center gap-1 hover:text-foreground", active && "text-foreground", right && "flex-row-reverse")}
        onClick={() => onSort(k, active && dir === "desc" ? "asc" : "desc")}
      >
        <Hint hint={hint}>{children}</Hint>
        {active ? (
          dir === "asc" ? <ArrowUp className="size-3" /> : <ArrowDown className="size-3" />
        ) : (
          <ArrowDown className="size-3 opacity-0 transition-opacity group-hover/sort:opacity-40" />
        )}
      </button>
    </TableHead>
  );
}

export function Pagination({ page, pageSize, total, onPageChange }: { page: number; pageSize: number; total: number; onPageChange: (p: number) => void }) {
  const { t } = useI18n();
  const pages = Math.max(1, Math.ceil(total / pageSize));
  if (total === 0) return null;
  const from = (page - 1) * pageSize + 1;
  const to = Math.min(total, page * pageSize);
  return (
    <div className="flex w-full flex-wrap items-center justify-between gap-3">
      <span className="text-xs text-muted-foreground">{t("common.rowsOf", { from, to, total })}</span>
      {pages > 1 ? (
        <div className="flex items-center gap-1">
          <Button variant="ghost" size="icon" className="size-8" disabled={page <= 1} onClick={() => onPageChange(1)} aria-label={t("common.first")}><ChevronsLeft /></Button>
          <Button variant="ghost" size="icon" className="size-8" disabled={page <= 1} onClick={() => onPageChange(page - 1)} aria-label={t("common.prev")}><ChevronLeft /></Button>
          <span className="min-w-20 px-2 text-center text-xs text-muted-foreground">{t("common.page", { page, pages })}</span>
          <Button variant="ghost" size="icon" className="size-8" disabled={page >= pages} onClick={() => onPageChange(page + 1)} aria-label={t("common.next")}><ChevronRight /></Button>
          <Button variant="ghost" size="icon" className="size-8" disabled={page >= pages} onClick={() => onPageChange(pages)} aria-label={t("common.last")}><ChevronsRight /></Button>
        </div>
      ) : null}
    </div>
  );
}

export function Meter({ value, className, tone = "default" }: { value: number; className?: string; tone?: "default" | "success" }) {
  return (
    <div className={cn("h-1.5 w-full overflow-hidden rounded-full bg-secondary", className)}>
      <div
        className={cn("h-full rounded-full transition-[width] duration-500", tone === "success" ? "bg-emerald-500 dark:bg-emerald-400" : "bg-foreground/70")}
        style={{ width: `${Math.max(0, Math.min(100, value))}%` }}
      />
    </div>
  );
}

/** Search box; emits after the user pauses typing so server-side search isn't hit per keystroke. */
export function SearchInput({ value, onChange, placeholder, delay = 250 }: { value: string; onChange: (v: string) => void; placeholder: string; delay?: number }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  useEffect(() => {
    if (draft === value) return;
    const id = window.setTimeout(() => onChange(draft), delay);
    return () => window.clearTimeout(id);
  }, [draft, value, onChange, delay]);
  return (
    <div className="relative w-full sm:w-72">
      <Search className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
      <Input value={draft} onChange={(e) => setDraft(e.target.value)} placeholder={placeholder} aria-label={placeholder} className="h-8 px-8 text-xs" />
      {draft ? (
        <button type="button" className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground" onClick={() => { setDraft(""); onChange(""); }} aria-label="Clear">
          <X className="size-3.5" />
        </button>
      ) : null}
    </div>
  );
}

export function LoadingState({ className }: { className?: string }) {
  return (
    <div className={cn("flex min-h-44 items-center justify-center", className)}>
      <Spinner className="size-5" />
    </div>
  );
}

export function EmptyState({ message, action }: { message: string; action?: ReactNode }) {
  return (
    <div className="flex min-h-44 flex-col items-center justify-center gap-3 text-center text-muted-foreground">
      <Inbox className="size-7 stroke-1" />
      <p className="max-w-sm text-sm">{message}</p>
      {action}
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  const { t } = useI18n();
  return (
    <div className="flex min-h-44 flex-col items-center justify-center gap-3 text-center">
      <AlertCircle className="size-7 text-destructive" />
      <p className="max-w-md text-sm text-muted-foreground">{message}</p>
      <Button type="button" variant="secondary" size="sm" onClick={onRetry}>
        {t("common.retry")}
      </Button>
    </div>
  );
}

export const tone = {
  success: "border-transparent bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  warning: "border-transparent bg-amber-500/12 text-amber-700 dark:text-amber-400",
  info: "border-transparent bg-sky-500/10 text-sky-700 dark:text-sky-400",
} as const;
