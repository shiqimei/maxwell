import { useMemo, useState } from "react";

import { ErrorState, LoadingState, PageHeader, SearchInput } from "@/components/app/common";
import { TrialsTable } from "@/components/app/trials-table";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useTrials, type TrialRow } from "@/lib/api";

const FILTERS: { value: string; label: string; test: (t: TrialRow) => boolean }[] = [
  { value: "all", label: "All", test: () => true },
  { value: "passed", label: "Passed", test: (t) => t.passed },
  { value: "failed", label: "Failed", test: (t) => !t.passed },
  { value: "overconf", label: "Overconfident", test: (t) => t.overconf },
  { value: "underconf", label: "Gave up", test: (t) => t.underconf },
  { value: "verified", label: "Self-verified", test: (t) => t.verified },
];

export function TrialsPage() {
  const trials = useTrials();
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState("all");

  const rows = useMemo(() => {
    const f = FILTERS.find((x) => x.value === filter)!;
    const needle = q.trim().toLowerCase();
    return (trials.data ?? []).filter(
      (t) => f.test(t) && (!needle || `${t.trial_id} ${t.task_id ?? ""} ${t.dataset} ${t.node}`.toLowerCase().includes(needle)),
    );
  }, [trials.data, q, filter]);

  return (
    <div className="space-y-5">
      <PageHeader title="Trials" />
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <Tabs value={filter} onValueChange={setFilter}>
          <TabsList>
            {FILTERS.map((f) => (
              <TabsTrigger key={f.value} value={f.value}>{f.label}</TabsTrigger>
            ))}
          </TabsList>
        </Tabs>
        <SearchInput value={q} onChange={setQ} placeholder="Search trial, task, dataset, node" />
      </div>
      {trials.isError && !trials.data ? (
        <ErrorState message={trials.error.message} onRetry={() => void trials.refetch()} />
      ) : !trials.data ? (
        <LoadingState />
      ) : (
        <>
          <TrialsTable trials={rows} empty={trials.data.length ? "No trials match this filter." : "No rollouts yet. Start a job to generate trials."} />
          <p className="text-[11px] text-muted-foreground">
            {rows.length === trials.data.length ? `${rows.length} most recent trials` : `${rows.length} of ${trials.data.length} most recent trials`} · click a row to read its trajectory
          </p>
        </>
      )}
    </div>
  );
}
