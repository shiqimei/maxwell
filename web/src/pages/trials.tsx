import { X } from "lucide-react";
import { useCallback } from "react";
import { useSearchParams } from "react-router-dom";

import { ErrorState, LoadingState, PageHeader, Pagination, SearchInput } from "@/components/app/common";
import { TrialsTable } from "@/components/app/trials-table";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useTrialPage, type Outcome, type SortKey } from "@/lib/api";
import { cn } from "@/lib/cn";
import { num } from "@/lib/format";
import { useI18n, type Key } from "@/lib/i18n";

const PAGE_SIZE = 50;
const OUTCOMES: { value: Outcome; label: Key }[] = [
  { value: "all", label: "tr.all" },
  { value: "passed", label: "tr.passed" },
  { value: "failed", label: "tr.failed" },
  { value: "overconf", label: "tr.overconf" },
  { value: "underconf", label: "tr.underconf" },
  { value: "stalled", label: "tr.stalled" },
  { value: "verified", label: "tr.verified" },
];

/** All list state lives in the URL, so Datasets/Tasks can deep-link here and views are shareable. */
export function TrialsPage() {
  const { t } = useI18n();
  const [params, setParams] = useSearchParams();
  const q = params.get("q") ?? "";
  const outcome = (params.get("outcome") as Outcome) || "all";
  const dataset = params.get("dataset") ?? "";
  const group = params.get("group") ?? "";
  const lane = (params.get("lane") as "train" | "eval" | null) ?? undefined;
  const transcript = params.get("transcript") !== "0";
  const sort = (params.get("sort") as SortKey) || "ts";
  const dir = (params.get("dir") as "asc" | "desc") || "desc";
  const page = Math.max(1, Number(params.get("page") ?? 1));

  const update = useCallback(
    (patch: Record<string, string | null>, resetPage = true) =>
      setParams((p) => {
        const n = new URLSearchParams(p);
        for (const [k, v] of Object.entries(patch)) (v === null || v === "" ? n.delete(k) : n.set(k, v));
        if (resetPage) n.delete("page");
        return n;
      }),
    [setParams],
  );
  const setSearch = useCallback((v: string) => update({ q: v }), [update]);

  const trials = useTrialPage({ q, outcome, dataset, group, lane, transcript, sort, dir, offset: (page - 1) * PAGE_SIZE, limit: PAGE_SIZE });
  const d = trials.data;
  const counts = d?.counts;

  return (
    <div className="space-y-5">
      <PageHeader title={t("nav.trials")} actions={<SearchInput value={q} onChange={setSearch} placeholder={t("tr.search")} />} />

      <div className="flex flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
        <Tabs value={outcome} onValueChange={(v) => update({ outcome: v === "all" ? null : v })}>
          <TabsList className="max-w-full overflow-x-auto">
            {OUTCOMES.map((o) => (
              <TabsTrigger key={o.value} value={o.value} className="gap-1.5">
                {t(o.label)}
                {counts?.[o.value] !== undefined ? <span className="text-[10px] tabular-nums text-muted-foreground">{num(counts[o.value])}</span> : null}
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>
        <div className="flex flex-wrap items-center gap-2">
          <Select value={lane ?? "all"} onValueChange={(v) => update({ lane: v === "all" ? null : v })}>
            <SelectTrigger className="h-8 w-[150px] text-xs" aria-label={t("tr.lane")}><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{t("tr.laneAll")}</SelectItem>
              <SelectItem value="train">{t("tr.laneTrain")}</SelectItem>
              <SelectItem value="eval">{t("tr.laneEval")}</SelectItem>
            </SelectContent>
          </Select>
          <button
            type="button"
            role="switch"
            aria-checked={transcript}
            onClick={() => update({ transcript: transcript ? "0" : null })}
            className="flex h-8 items-center gap-2 rounded-full bg-secondary px-3 text-xs text-secondary-foreground transition-colors hover:bg-secondary/80"
          >
            <span className={cn("relative h-3.5 w-6 rounded-full transition-colors", transcript ? "bg-foreground" : "bg-muted-foreground/40")}>
              <span className={cn("absolute left-0 top-0.5 size-2.5 rounded-full bg-background transition-transform", transcript ? "translate-x-3" : "translate-x-0.5")} />
            </span>
            {t("tr.withTranscript")}
          </button>
        </div>
      </div>

      {dataset || group ? (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-muted-foreground">{t("tr.filteredBy")}</span>
          {dataset ? <FilterChip label={`${t("col.dataset")}: ${dataset}`} onClear={() => update({ dataset: null })} /> : null}
          {group ? <FilterChip label={`${t("col.task")}: ${group}`} onClear={() => update({ group: null })} /> : null}
        </div>
      ) : null}

      {trials.isError && !d ? (
        <ErrorState message={trials.error.message} onRetry={() => void trials.refetch()} />
      ) : !d ? (
        <LoadingState />
      ) : (
        <>
          <div className={cn("transition-opacity", trials.isPlaceholderData && "pointer-events-none opacity-60")}>
          <TrialsTable
            trials={d.trials}
            empty={counts?.all === 0 && !q && !dataset && !group ? t("ov.noTrials") : t("common.noMatch")}
            sorting={{ sort, dir, onSort: (k, nd) => update({ sort: k === "ts" && nd === "desc" ? null : k, dir: nd === "desc" ? null : nd }) }}
          />
          </div>
          <Pagination page={page} pageSize={PAGE_SIZE} total={d.total} onPageChange={(p) => update({ page: p === 1 ? null : String(p) }, false)} />
          {d.retained ? <p className="text-[11px] text-muted-foreground">{t("tr.retained", { n: num(d.retained) })}</p> : null}
        </>
      )}
    </div>
  );
}

function FilterChip({ label, onClear }: { label: string; onClear: () => void }) {
  return (
    <span className="inline-flex h-6 items-center gap-1 rounded-full bg-secondary pl-2.5 pr-1 text-secondary-foreground">
      <span className="max-w-72 truncate">{label}</span>
      <Button variant="ghost" size="icon" className="size-5 rounded-full [&_svg]:size-3" onClick={onClear} aria-label="Clear">
        <X />
      </Button>
    </span>
  );
}
