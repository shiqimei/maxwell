// Layout & data-display building blocks, mirroring grok2api's shared components
// (PageHeader, DashboardPanel, DashboardMetric, data-state).
import { AlertCircle, Inbox, Search, type LucideIcon } from "lucide-react";
import type { ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { TableHead } from "@/components/ui/table";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/cn";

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
  detail?: ReactNode;
  hint?: string;
  loading?: boolean;
}) {
  const header = (
    <header className="flex min-h-5 items-center justify-between gap-3">
      <span className={cn("text-xs text-muted-foreground", hint && "cursor-help underline decoration-dotted decoration-muted-foreground/40 underline-offset-4")}>{label}</span>
      <Icon className="size-4 shrink-0 text-muted-foreground" />
    </header>
  );
  return (
    <article className="min-h-28 rounded-lg bg-card p-4" aria-busy={loading}>
      {hint ? (
        <Tooltip>
          <TooltipTrigger asChild>{header}</TooltipTrigger>
          <TooltipContent className="max-w-64">{hint}</TooltipContent>
        </Tooltip>
      ) : (
        header
      )}
      <div className="mt-3 flex min-h-8 items-baseline gap-1.5 text-2xl font-medium tracking-tight tabular-nums">
        {loading ? <Spinner /> : value}
        {!loading && unit ? <span className="text-xs font-normal tracking-normal text-muted-foreground">{unit}</span> : null}
      </div>
      <p className={cn("mt-1.5 min-h-4 truncate text-[11px] text-muted-foreground", loading && "invisible")}>{detail}</p>
    </article>
  );
}

/** Table column header that explains domain jargon on hover. */
export function HintHead({ children, hint, className }: { children: ReactNode; hint?: string; className?: string }) {
  if (!hint) return <TableHead className={className}>{children}</TableHead>;
  return (
    <TableHead className={className}>
      <Tooltip>
        <TooltipTrigger asChild>
          <span className="cursor-help underline decoration-dotted decoration-muted-foreground/40 underline-offset-4">{children}</span>
        </TooltipTrigger>
        <TooltipContent className="max-w-64 font-normal">{hint}</TooltipContent>
      </Tooltip>
    </TableHead>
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

export function SearchInput({ value, onChange, placeholder }: { value: string; onChange: (v: string) => void; placeholder: string }) {
  return (
    <div className="relative w-full sm:w-72">
      <Search className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
      <Input value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} className="h-8 pl-8 text-xs" />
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
  return (
    <div className="flex min-h-44 flex-col items-center justify-center gap-3 text-center">
      <AlertCircle className="size-7 text-destructive" />
      <p className="max-w-md text-sm text-muted-foreground">{message}</p>
      <Button type="button" variant="secondary" size="sm" onClick={onRetry}>
        Retry
      </Button>
    </div>
  );
}

export const tone = {
  success: "border-transparent bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  warning: "border-transparent bg-amber-500/12 text-amber-700 dark:text-amber-400",
  info: "border-transparent bg-sky-500/10 text-sky-700 dark:text-sky-400",
} as const;
