// Checkpoints: git-style history of the LoRA adapter that training learns on top of the frozen base model.
// Save = snapshot the live adapter; Load = make a checkpoint the live model (trainer + all workers);
// New branch = load a checkpoint and continue on a separate line of history.
import { Box, GitBranch, GitBranchPlus, History, Save, Upload } from "lucide-react";
import { useMemo, useState, type FormEvent, type ReactNode } from "react";
import { toast } from "sonner";

import { EmptyState, ErrorState, Hint, LoadingState, Metric, PageHeader, Panel, tone } from "@/components/app/common";
import { ConfirmAction } from "@/components/app/confirm-action";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  useBranchCheckpoint,
  useCheckpoints,
  useLoadCheckpoint,
  useSaveCheckpoint,
  type Checkpoint,
  type CheckpointTree,
} from "@/lib/api";
import { cn } from "@/lib/cn";
import { absoluteTime, num, relativeTime } from "@/lib/format";
import { useI18n } from "@/lib/i18n";

/** Branch lane colours (drawn with currentColor so they follow the theme). */
const LANES = ["text-foreground", "text-sky-600 dark:text-sky-400", "text-violet-600 dark:text-violet-400", "text-amber-600 dark:text-amber-400", "text-emerald-600 dark:text-emerald-400", "text-pink-600 dark:text-pink-400"];
const ROW = 60;
const LANE_W = 18;
const BRANCH_RE = /^[A-Za-z0-9._/-]+$/;

const mb = (kb: number) => kb / 1024;
const fmtMB = (kb: number) => (mb(kb) >= 100 ? num(mb(kb), 0) : num(mb(kb), 1));
const isBase = (c: Checkpoint) => c.status === "base" || (!c.parent_id && c.size_kb === 0);
const titleOf = (c: Checkpoint, baseLabel: string) => (isBase(c) ? baseLabel : c.note || c.id);

export function CheckpointsPage() {
  const { t } = useI18n();
  const q = useCheckpoints();
  const tree = q.data;
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const nodes = useMemo(() => [...(tree?.nodes ?? [])].reverse(), [tree]); // newest first
  const selected = nodes.find((n) => n.id === selectedId) ?? nodes.find((n) => n.is_head) ?? nodes[0] ?? null;
  const live = nodes.find((n) => n.is_head) ?? null;
  const adapterKb = nodes.find((n) => n.size_kb > 0)?.size_kb ?? 0;
  const branchCount = tree?.branches?.length ?? new Set(nodes.map((n) => n.branch)).size;

  return (
    <div className="space-y-5">
      <PageHeader title={t("nav.checkpoints")} actions={tree ? <SaveDialog tree={tree} onSaved={setSelectedId} /> : null} />

      {q.isError && !tree ? (
        <ErrorState message={q.error.message} onRetry={() => void q.refetch()} />
      ) : (
        <>
          <div className="grid gap-2 sm:grid-cols-3">
            <Metric
              icon={GitBranch}
              label={t("ck.live")}
              hint={t("ck.liveHint")}
              value={<span className="truncate">{tree?.branch ?? "—"}</span>}
              detail={live ? t("ck.liveDetail", { id: live.id, note: titleOf(live, t("ck.baseBadge")) }) : undefined}
              loading={!tree}
            />
            <Metric
              icon={Box}
              label={t("ck.base")}
              hint={t("ck.baseHint")}
              value={tree?.base_model ?? "—"}
              detail={tree ? t("ck.baseDetail", { size: `${num(tree.base_size_mb / 1024, 1)} GB` }) : undefined}
              loading={!tree}
            />
            <Metric
              icon={History}
              label={t("ck.count")}
              value={num(nodes.length)}
              unit={t("ck.savedUnit")}
              detail={t("ck.savedDetail", { b: branchCount, size: adapterKb ? `${fmtMB(adapterKb)} MB` : "—" })}
              loading={!tree}
            />
          </div>

          <div className="grid items-start gap-3 xl:grid-cols-[minmax(0,1fr)_380px]">
            <Panel title={t("ck.history")} actions={tree ? <BranchLegend tree={tree} nodes={nodes} onPick={setSelectedId} /> : null}>
              {!tree ? (
                <LoadingState />
              ) : !nodes.length ? (
                <EmptyState message={t("ck.empty")} />
              ) : (
                <HistoryList tree={tree} nodes={nodes} selectedId={selected?.id ?? null} onSelect={setSelectedId} />
              )}
            </Panel>

            <Panel title={t("ck.detail")}>
              {!tree ? <LoadingState /> : selected ? <Detail tree={tree} node={selected} onBranched={setSelectedId} /> : <EmptyState message={t("ck.select")} />}
            </Panel>
          </div>
        </>
      )}
    </div>
  );
}

function laneMap(tree: CheckpointTree, nodes: Checkpoint[]) {
  const lanes = new Map<string, number>([["main", 0]]);
  for (const b of tree.branches ?? []) if (!lanes.has(b.name)) lanes.set(b.name, lanes.size);
  for (const n of [...nodes].reverse()) if (!lanes.has(n.branch)) lanes.set(n.branch, lanes.size);
  return lanes;
}

function BranchLegend({ tree, nodes, onPick }: { tree: CheckpointTree; nodes: Checkpoint[]; onPick: (id: string) => void }) {
  const { t } = useI18n();
  const lanes = laneMap(tree, nodes);
  const branches = tree.branches ?? [...lanes.keys()].map((name) => ({ name, head: "", active: name === tree.branch }));
  return (
    <div className="flex flex-wrap items-center justify-end gap-x-3 gap-y-1 text-xs">
      <Hint hint={t("ck.historyHint")} className="text-[11px] text-muted-foreground">{t("ck.nBranches", { n: branches.length })}</Hint>
      {branches.map((b) => (
        <button
          key={b.name}
          type="button"
          onClick={() => b.head && onPick(b.head)}
          className={cn("inline-flex items-center gap-1.5 rounded-md px-1.5 py-0.5 transition-colors hover:bg-muted", b.active ? "font-medium text-foreground" : "text-muted-foreground")}
        >
          <span className={cn("size-2 rounded-full bg-current", LANES[(lanes.get(b.name) ?? 0) % LANES.length])} />
          {b.name}
        </button>
      ))}
    </div>
  );
}

function HistoryList({ tree, nodes, selectedId, onSelect }: { tree: CheckpointTree; nodes: Checkpoint[]; selectedId: string | null; onSelect: (id: string) => void }) {
  const { t, lang } = useI18n();
  const lanes = laneMap(tree, nodes);
  const used = Math.max(1, ...nodes.map((n) => (lanes.get(n.branch) ?? 0) + 1));
  const graphW = 12 + used * LANE_W;
  const row = new Map(nodes.map((n, i) => [n.id, i]));
  const x = (n: Checkpoint) => 12 + (lanes.get(n.branch) ?? 0) * LANE_W;
  const y = (i: number) => i * ROW + ROW / 2;
  const now = Date.now();
  // Git-style refs: each branch is labelled on the checkpoint it currently points at.
  const refs = new Map<string, { name: string; active: boolean }[]>();
  for (const b of tree.branches ?? []) refs.set(b.head, [...(refs.get(b.head) ?? []), { name: b.name, active: b.active }]);

  return (
    <div className="relative">
      <svg width={graphW} height={nodes.length * ROW} className="pointer-events-none absolute left-0 top-0" aria-hidden>
        {nodes.map((n, i) => {
          const pi = row.get(n.parent_id);
          if (pi === undefined) return null;
          const p = nodes[pi];
          const x1 = x(n), y1 = y(i), x2 = x(p), y2 = y(pi);
          const d = x1 === x2 ? `M ${x1} ${y1} V ${y2}` : `M ${x1} ${y1} V ${y2 - ROW / 2} Q ${x1} ${y2} ${x2} ${y2}`;
          const rolled = n.status === "rolled_back";
          return (
            <path
              key={n.id}
              d={d}
              className={rolled ? "text-destructive" : LANES[(lanes.get(n.branch) ?? 0) % LANES.length]}
              stroke="currentColor"
              strokeOpacity={rolled ? 0.5 : 0.45}
              strokeWidth={1.75}
              strokeDasharray={rolled ? "3 3" : undefined}
              fill="none"
            />
          );
        })}
        {nodes.map((n, i) => {
          const cls = n.status === "rolled_back" ? "text-destructive" : LANES[(lanes.get(n.branch) ?? 0) % LANES.length];
          return (
            <g key={n.id} className={cls}>
              {n.is_head ? <circle cx={x(n)} cy={y(i)} r={8.5} fill="currentColor" fillOpacity={0.15} /> : null}
              <circle cx={x(n)} cy={y(i)} r={4.5} fill={n.is_head ? "currentColor" : "var(--card)"} stroke="currentColor" strokeWidth={2} />
            </g>
          );
        })}
      </svg>

      <ol>
        {nodes.map((n) => {
          const sel = n.id === selectedId;
          return (
            <li key={n.id}>
              <button
                type="button"
                onClick={() => onSelect(n.id)}
                style={{ height: ROW, paddingLeft: graphW + 4 }}
                className={cn("flex w-full items-center gap-3 rounded-md pr-3 text-left transition-colors hover:bg-muted/60", sel && "bg-muted")}
              >
                <div className="min-w-0 flex-1">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <span className="truncate text-[13px] font-medium">{titleOf(n, t("ck.baseBadge"))}</span>
                    {n.is_head ? <Badge variant="secondary" className={cn("h-5 shrink-0 px-1.5 text-[10px]", tone.success)}>{t("ck.liveBadge")}</Badge> : null}
                    {(refs.get(n.id) ?? []).map((r) => (
                      <Badge key={r.name} variant="outline" className={cn("h-5 shrink-0 gap-1 px-1.5 text-[10px] font-normal", r.active && "font-medium")}>
                        <GitBranch className={cn("size-3", LANES[(lanes.get(r.name) ?? 0) % LANES.length])} />
                        {r.name}
                      </Badge>
                    ))}
                    {n.status === "rolled_back" ? <Badge variant="destructive" className="h-5 shrink-0 px-1.5 text-[10px]">{t("ck.rolledBack")}</Badge> : null}
                  </div>
                  <div className="mt-0.5 flex min-w-0 items-center gap-1.5 truncate text-[11px] text-muted-foreground">
                    <span className="font-mono">{n.id}</span>
                    <span>·</span>
                    <span title={absoluteTime(n.ts_ms)}>{relativeTime(n.ts_ms, lang, now)}</span>
                  </div>
                </div>
                <div className="hidden shrink-0 text-right text-[11px] tabular-nums text-muted-foreground sm:block">
                  <div>{isBase(n) ? t("ck.baseBadge") : `${fmtMB(n.size_kb)} MB`}</div>
                  <div className="mt-0.5">{t("ck.auditShort", { p: n.audit_passed, t: n.audit_total })}</div>
                </div>
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

function Fact({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-2">
      <Hint hint={hint} className="shrink-0 text-xs text-muted-foreground">{label}</Hint>
      <span className="min-w-0 truncate text-right text-[13px] tabular-nums">{children}</span>
    </div>
  );
}

function Detail({ tree, node: n, onBranched }: { tree: CheckpointTree; node: Checkpoint; onBranched: (id: string) => void }) {
  const { t, lang } = useI18n();
  const load = useLoadCheckpoint();
  const base = isBase(n);
  const title = titleOf(n, t("ck.baseBadge"));
  const parent = tree.nodes.find((p) => p.id === n.parent_id);
  const recorded = n.loss !== 0 || n.kl_base !== 0 || n.entropy !== 0;
  const metric = (v: number, d: number) => (recorded ? num(v, d) : <span className="text-muted-foreground">{t("ck.noMetrics")}</span>);

  const doLoad = () =>
    load.mutate(
      { id: n.id, branch: n.branch },
      {
        onSuccess: (r) =>
          r.ok ? toast.success(t("ck.loaded", { id: r.head ?? n.id, branch: r.branch ?? n.branch, ms: num(r.sync_ms ?? 0, 0) })) : toast.error(t("ck.failed", { error: r.error ?? "" })),
        onError: (e) => toast.error(t("ck.failed", { error: e.message })),
      },
    );

  return (
    <div className="space-y-4">
      <div>
        <div className="flex items-start justify-between gap-3">
          <h3 className="text-[15px] font-medium leading-6">{title}</h3>
          {n.is_head ? <Badge variant="secondary" className={cn("shrink-0", tone.success)}>{t("ck.liveBadge")}</Badge> : null}
        </div>
        <p className="mt-0.5 font-mono text-[11px] text-muted-foreground">{n.id}</p>
        {n.status === "rolled_back" ? <p className="mt-2 rounded-md bg-destructive/8 px-3 py-2 text-xs text-destructive">{t("ck.rolledBackHint")}</p> : null}
        {base ? <p className="mt-2 text-xs leading-5 text-muted-foreground">{t("ck.baseNote")}</p> : null}
      </div>

      <div className="divide-y divide-border/70">
        <Fact label={t("ck.savedOn")} hint={t("ck.savedOnHint")}>{n.branch}</Fact>
        <Fact label={t("ck.parent")}>{parent ? titleOf(parent, t("ck.baseBadge")) : t("ck.root")}</Fact>
        <Fact label={t("ck.when")}>
          <span title={absoluteTime(n.ts_ms)}>{relativeTime(n.ts_ms, lang)}</span>
        </Fact>
        <Fact label={t("ck.size")} hint={t("ck.sizeHint")}>
          {base ? "—" : t("ck.sizeValue", { mb: fmtMB(n.size_kb), pct: `${num((100 * mb(n.size_kb)) / Math.max(1, tree.base_size_mb), 1)}%` })}
        </Fact>
        <Fact label={t("ck.audit")} hint={t("ov.auditHint")}>{n.audit_passed} / {n.audit_total}</Fact>
        <Fact label={t("ck.loss")} hint={t("ck.lossHint")}>{metric(n.loss, 4)}</Fact>
        <Fact label={t("ck.kl")} hint={t("ck.klHint")}>{metric(n.kl_base, 4)}</Fact>
        <Fact label={t("ck.entropy")} hint={t("ck.entropyHint")}>{metric(n.entropy, 3)}</Fact>
      </div>

      {n.is_head ? (
        <div className="space-y-2">
          <p className="text-xs text-muted-foreground">{t("ck.isLive")}</p>
          <BranchDialog tree={tree} node={n} title={title} onBranched={onBranched} />
        </div>
      ) : (
        <div className="flex flex-wrap gap-2">
          <ConfirmAction
            trigger={
              <Button size="sm" disabled={load.isPending}>
                <Upload />
                {t("ck.load")}
              </Button>
            }
            title={t("ck.loadTitle", { name: title })}
            description={
              <div className="space-y-2">
                <p>{t("ck.loadBody", { branch: tree.branch })}</p>
                {n.branch !== tree.branch ? <p>{t("ck.loadSwitch", { from: tree.branch, to: n.branch })}</p> : null}
              </div>
            }
            confirmLabel={t("ck.load")}
            onConfirm={doLoad}
          />
          <BranchDialog tree={tree} node={n} title={title} onBranched={onBranched} />
        </div>
      )}
    </div>
  );
}

function SaveDialog({ tree, onSaved }: { tree: CheckpointTree; onSaved: (id: string) => void }) {
  const { t } = useI18n();
  const save = useSaveCheckpoint();
  const [open, setOpen] = useState(false);
  const [msg, setMsg] = useState("");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const message = msg.trim();
    if (!message) return;
    save.mutate(
      { branch: tree.branch, message },
      {
        onSuccess: (r) => {
          if (!r.ok) return void toast.error(t("ck.failed", { error: r.error ?? "" }));
          toast.success(t("ck.saved", { id: r.id ?? "", branch: r.branch ?? tree.branch }));
          if (r.id) onSaved(r.id);
          setMsg("");
          setOpen(false);
        },
        onError: (err) => toast.error(t("ck.failed", { error: err.message })),
      },
    );
  };
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button size="sm">
          <Save />
          {t("ck.save")}
        </Button>
      </DialogTrigger>
      <DialogContent className="sm:max-w-md">
        <form onSubmit={submit} className="space-y-4">
          <DialogHeader>
            <DialogTitle>{t("ck.saveTitle", { branch: tree.branch })}</DialogTitle>
            <DialogDescription>{t("ck.saveBody")}</DialogDescription>
          </DialogHeader>
          <label className="block space-y-1.5">
            <span className="text-xs text-muted-foreground">{t("ck.message")}</span>
            <Input autoFocus value={msg} onChange={(e) => setMsg(e.target.value)} placeholder={t("ck.messagePh")} maxLength={200} />
          </label>
          <DialogFooter>
            <Button type="button" variant="secondary" size="sm" onClick={() => setOpen(false)}>{t("common.cancel")}</Button>
            <Button type="submit" size="sm" disabled={!msg.trim() || save.isPending}>{t("ck.save")}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function BranchDialog({ tree, node, title, onBranched }: { tree: CheckpointTree; node: Checkpoint; title: string; onBranched: (id: string) => void }) {
  const { t } = useI18n();
  const branch = useBranchCheckpoint();
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const clean = name.trim();
  const exists = (tree.branches ?? []).some((b) => b.name === clean) || tree.nodes.some((n) => n.branch === clean);
  const error = clean && !BRANCH_RE.test(clean) ? t("ck.branchInvalid") : exists ? t("ck.branchExists") : "";
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!clean || error) return;
    branch.mutate(
      { name: clean, from: node.id },
      {
        onSuccess: (r) => {
          if (!r.ok) return void toast.error(t("ck.failed", { error: r.error ?? "" }));
          toast.success(t("ck.branched", { branch: r.branch ?? clean, id: r.head ?? node.id }));
          onBranched(node.id);
          setName("");
          setOpen(false);
        },
        onError: (err) => toast.error(t("ck.failed", { error: err.message })),
      },
    );
  };
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button size="sm" variant="secondary">
          <GitBranchPlus />
          {t("ck.newBranch")}
        </Button>
      </DialogTrigger>
      <DialogContent className="sm:max-w-md">
        <form onSubmit={submit} className="space-y-4">
          <DialogHeader>
            <DialogTitle>{t("ck.branchTitle", { name: title })}</DialogTitle>
            <DialogDescription>{t("ck.branchBody", { branch: tree.branch })}</DialogDescription>
          </DialogHeader>
          <label className="block space-y-1.5">
            <span className="text-xs text-muted-foreground">{t("ck.branchName")}</span>
            <Input autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder={t("ck.branchPh")} maxLength={80} aria-invalid={!!error} />
            {error ? <span className="block text-[11px] text-destructive">{error}</span> : null}
          </label>
          <DialogFooter>
            <Button type="button" variant="secondary" size="sm" onClick={() => setOpen(false)}>{t("common.cancel")}</Button>
            <Button type="submit" size="sm" disabled={!clean || !!error || branch.isPending}>{t("ck.branchCreate")}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
