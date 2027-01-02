import { Check, GitBranch, GitBranchPlus, GitCommitHorizontal, HardDrive, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import { EmptyState, PageHeader, Panel, tone } from "@/components/app/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/cn";
import { num } from "@/lib/format";

interface CheckpointNode {
  id: string;
  parent_id: string;
  branch: string;
  sha: string;
  size_kb: number;
  loss: number;
  kl_base: number;
  entropy: number;
  audit_passed: number;
  audit_total: number;
  status: string; // "base" | "active" | "rolled_back" | "snapshot"
  note: string;
  is_head: boolean;
  ts_ms: number;
}

interface BranchRef {
  name: string;
  head: string;
  active: boolean;
}

interface CheckpointDagResponse {
  head: string;
  branch: string;
  base_model: string;
  base_size_mb: number;
  branches?: BranchRef[];
  nodes: CheckpointNode[];
}

const LANE_COLORS = [
  "#10b981", // emerald (main)
  "#3b82f6", // blue (exp branch 1)
  "#f59e0b", // amber (rollback / branch 2)
  "#8b5cf6", // violet (branch 3)
  "#ec4899", // pink (branch 4)
  "#06b6d4", // cyan (branch 5)
];

export function CheckpointsPage() {
  const [dag, setDag] = useState<CheckpointDagResponse | null>(null);
  const [selectedId, setSelectedId] = useState<string>("");
  const [branchName, setBranchName] = useState<string>("");
  const [note, setNote] = useState<string>("");
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const r = await fetch("/api/checkpoints");
      if (!r.ok) return;
      const d = (await r.json()) as CheckpointDagResponse;
      setDag(d);
      setSelectedId((prev) => prev || d.head || d.nodes[d.nodes.length - 1]?.id || "");
    } catch {
      /* ignore transient */
    }
  }, []);

  useEffect(() => {
    void load();
    const id = setInterval(() => void load(), 4000);
    return () => clearInterval(id);
  }, [load]);

  const layout = useMemo(() => {
    const nodes = dag?.nodes ?? [];
    const branchLane = new Map<string, number>();
    branchLane.set("main", 0);
    for (const n of nodes) {
      if (!branchLane.has(n.branch)) branchLane.set(n.branch, branchLane.size);
    }
    const rowGap = 54;
    const laneGap = 36;
    const padX = 28;
    const padY = 28;
    const pos = new Map<string, { x: number; y: number; lane: number; color: string; node: CheckpointNode }>();
    // Display newest at top (Git log style) so HEAD is immediately visible!
    const rev = [...nodes].reverse();
    rev.forEach((n, idx) => {
      const lane = branchLane.get(n.branch) ?? 0;
      const color = n.status === "rolled_back" ? "#f43f5e" : LANE_COLORS[lane % LANE_COLORS.length];
      pos.set(n.id, { x: padX + lane * laneGap, y: padY + idx * rowGap, lane, color, node: n });
    });
    const width = Math.max(120, padX * 2 + Math.max(1, branchLane.size) * laneGap);
    const height = Math.max(120, padY * 2 + Math.max(0, rev.length - 1) * rowGap);
    return { rev, pos, width, height, branches: Array.from(branchLane.entries()) };
  }, [dag]);

  const selected = useMemo(
    () => dag?.nodes.find((n) => n.id === selectedId) ?? dag?.nodes.find((n) => n.is_head) ?? dag?.nodes[0] ?? null,
    [dag, selectedId],
  );

  const handleCheckout = async (id: string, branch?: string) => {
    setBusy(true);
    try {
      const r = await fetch("/api/checkpoints/checkout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, branch: branch || "" }),
      });
      const res = (await r.json()) as { ok?: boolean; head?: string; branch?: string; sync_ms?: number; error?: string };
      if (res.ok) {
        toast.success(`Checkout ${res.branch ? `${res.branch} @ ` : ""}${res.head} (${res.sync_ms ?? 0}ms LoRA sync)`);
        await load();
      } else {
        toast.error(res.error || "Checkout failed");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleCreateBranch = async (fromId?: string) => {
    const name = branchName.trim();
    if (!name) {
      toast.error("Branch name is required");
      return;
    }
    setBusy(true);
    try {
      const r = await fetch("/api/checkpoints/branch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, from: fromId || selected?.id || dag?.head || "" }),
      });
      const res = (await r.json()) as { ok?: boolean; branch?: string; head?: string; sync_ms?: number; error?: string };
      if (res.ok) {
        toast.success(`Switched to new branch '${res.branch}' at ${res.head} (${res.sync_ms ?? 0}ms)`);
        setBranchName("");
        await load();
      } else {
        toast.error(res.error || "Create branch failed");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleCommit = async () => {
    const msg = note.trim();
    if (!msg) {
      toast.error("Commit message is required");
      return;
    }
    setBusy(true);
    try {
      const r = await fetch("/api/checkpoints/commit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ branch: dag?.branch || "main", message: msg }),
      });
      const res = (await r.json()) as { ok?: boolean; id?: string; branch?: string; error?: string };
      if (res.ok) {
        toast.success(`Committed ${res.id} on branch ${res.branch}`);
        setNote("");
        setSelectedId(res.id || "");
        await load();
      } else {
        toast.error(res.error || "Commit failed");
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      <PageHeader
        title="Checkpoints"
        meta={
          dag ? (
            <div className="flex items-center gap-2">
              <Badge variant="secondary" className={tone.success}>
                HEAD: {dag.head}
              </Badge>
              <Badge variant="outline" className="font-mono text-[11px]">
                <GitBranch className="mr-1 size-3" />
                {dag.branch}
              </Badge>
              <span className="hidden text-xs text-muted-foreground sm:inline">
                Base: {dag.base_model} ({dag.base_size_mb} MB frozen) · LoRA = Diff Patch
              </span>
            </div>
          ) : null
        }
      />

      <div className="grid items-start gap-3 xl:grid-cols-[minmax(0,3fr)_minmax(340px,2fr)]">
        {/* Left: Multi-Branch Git-Style LoRA Commit Tree */}
        <Panel
          title={`LoRA Checkpoint DAG (${dag?.nodes.length ?? 0} patches)`}
          actions={
            <div className="flex flex-wrap items-center gap-1.5">
              {(dag?.branches ?? layout.branches.map(([name]) => ({ name, head: "", active: name === dag?.branch }))).map((b, idx) => (
                <button
                  key={b.name}
                  type="button"
                  disabled={busy || b.active}
                  onClick={() => void handleCheckout(b.head, b.name)}
                  className={cn(
                    "inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-[10px] transition-colors",
                    b.active
                      ? "border-emerald-500/50 bg-emerald-500/10 font-semibold text-foreground"
                      : "cursor-pointer text-muted-foreground hover:bg-muted",
                  )}
                  title={b.active ? `Active branch (${b.head})` : `Checkout branch ${b.name}`}
                >
                  <span className="size-2 rounded-full" style={{ backgroundColor: LANE_COLORS[idx % LANE_COLORS.length] }} />
                  {b.name}
                </button>
              ))}
            </div>
          }
        >
          {!dag || dag.nodes.length === 0 ? (
            <EmptyState message="Loading checkpoint DAG..." />
          ) : (
            <div className="relative overflow-x-auto">
              <div className="flex items-start">
                {/* SVG Branch Graph */}
                <svg width={layout.width} height={layout.height} className="shrink-0 select-none">
                  {/* Edges: parent -> child smooth cubic Bezier curves */}
                  {layout.rev.map((n) => {
                    if (!n.parent_id) return null;
                    const c = layout.pos.get(n.id);
                    const p = layout.pos.get(n.parent_id);
                    if (!c || !p) return null;
                    const midY = (c.y + p.y) / 2;
                    const d = `M ${c.x} ${c.y} C ${c.x} ${midY}, ${p.x} ${midY}, ${p.x} ${p.y}`;
                    return (
                      <path
                        key={`${n.parent_id}->${n.id}`}
                        d={d}
                        fill="none"
                        stroke={c.color}
                        strokeWidth={2}
                        strokeOpacity={n.status === "rolled_back" ? 0.45 : 0.8}
                        strokeDasharray={n.status === "rolled_back" ? "4 3" : undefined}
                      />
                    );
                  })}
                  {/* Commit Nodes */}
                  {layout.rev.map((n) => {
                    const c = layout.pos.get(n.id)!;
                    const isSel = selected?.id === n.id;
                    return (
                      <g key={n.id} className="cursor-pointer" onClick={() => setSelectedId(n.id)}>
                        {n.is_head ? (
                          <circle cx={c.x} cy={c.y} r={11} fill={c.color} fillOpacity={0.2} />
                        ) : null}
                        <circle
                          cx={c.x}
                          cy={c.y}
                          r={isSel ? 7 : 5.5}
                          fill={n.is_head ? c.color : "var(--background)"}
                          stroke={c.color}
                          strokeWidth={2.5}
                        />
                      </g>
                    );
                  })}
                </svg>

                {/* Commit Rows aligned 1:1 with SVG Y coordinates */}
                <div className="min-w-0 flex-1" style={{ paddingTop: 10 }}>
                  {layout.rev.map((n) => {
                    const isSel = selected?.id === n.id;
                    return (
                      <div
                        key={n.id}
                        onClick={() => setSelectedId(n.id)}
                        className={cn(
                          "flex h-[54px] cursor-pointer items-center justify-between gap-2 rounded-md px-2.5 transition-colors hover:bg-muted/60",
                          isSel && "bg-muted/80",
                        )}
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5">
                            <span className="font-mono text-xs font-semibold">{n.id}</span>
                            <span className="font-mono text-[10px] text-muted-foreground">{n.sha}</span>
                            {n.is_head ? (
                              <Badge variant="secondary" className={cn(tone.success, "h-4 px-1.5 text-[10px]")}>
                                HEAD
                              </Badge>
                            ) : null}
                            <Badge variant="outline" className="h-4 px-1.5 font-mono text-[10px]">
                              {n.branch}
                            </Badge>
                            {n.status === "rolled_back" ? (
                              <Badge variant="secondary" className="h-4 bg-rose-500/15 px-1.5 text-[10px] text-rose-600 dark:text-rose-400">
                                rolled back
                              </Badge>
                            ) : null}
                          </div>
                          <div className="truncate text-[11px] text-muted-foreground">{n.note || "LoRA diff patch"}</div>
                        </div>
                        <div className="flex shrink-0 items-center gap-3 font-mono text-[11px] text-muted-foreground">
                          <span>{n.size_kb === 0 ? "BASE" : `+${(n.size_kb / 1024).toFixed(1)} MB`}</span>
                          <span>Audit {n.audit_passed}/{n.audit_total}</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </Panel>

        {/* Right: Selected Patch Inspector + Snapshot / Fork Controls */}
        <div className="space-y-3">
          <Panel title="LoRA Diff Patch Inspector">
            {!selected ? (
              <EmptyState message="Select a checkpoint node from the tree." />
            ) : (
              <div className="space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <GitCommitHorizontal className="size-4 text-muted-foreground" />
                    <span className="font-mono text-sm font-semibold">{selected.id}</span>
                    <span className="font-mono text-[11px] text-muted-foreground">({selected.sha})</span>
                  </div>
                  {selected.is_head ? (
                    <Badge variant="secondary" className={tone.success}>
                      <Check className="mr-1 size-3" /> Active HEAD
                    </Badge>
                  ) : (
                    <Button size="sm" variant="default" disabled={busy} onClick={() => void handleCheckout(selected.id, selected.branch)}>
                      <RotateCcw className="mr-1.5 size-3.5" />
                      Checkout HEAD
                    </Button>
                  )}
                </div>

                <div className="grid grid-cols-2 gap-2 rounded-md border p-2.5 font-mono text-[11px]">
                  <div>
                    <div className="text-muted-foreground">Parent</div>
                    <div>{selected.parent_id || "(root base)"}</div>
                  </div>
                  <div>
                    <div className="text-muted-foreground">Branch</div>
                    <div>{selected.branch}</div>
                  </div>
                  <div>
                    <div className="text-muted-foreground">Diff Patch Size</div>
                    <div className="flex items-center gap-1">
                      <HardDrive className="size-3" />
                      {selected.size_kb === 0 ? "0 KB (Frozen Base)" : `${(selected.size_kb / 1024).toFixed(2)} MB (${((selected.size_kb / 1024 / (dag?.base_size_mb || 5030)) * 100).toFixed(2)}%)`}
                    </div>
                  </div>
                  <div>
                    <div className="text-muted-foreground">AuditGate</div>
                    <div>{selected.audit_passed} / {selected.audit_total}</div>
                  </div>
                  <div>
                    <div className="text-muted-foreground">Loss / KL</div>
                    <div>{num(selected.loss, 4)} / {num(selected.kl_base, 4)}</div>
                  </div>
                  <div>
                    <div className="text-muted-foreground">Entropy</div>
                    <div>{num(selected.entropy, 3)} nats</div>
                  </div>
                </div>

                <div className="text-muted-foreground">{selected.note}</div>
              </div>
            )}
          </Panel>

          <Panel title={`New Branch (from ${selected?.id ?? dag?.head ?? "HEAD"})`}>
            <div className="flex items-center gap-2">
              <Input
                placeholder="e.g. exp/gpqa-web-rl"
                value={branchName}
                onChange={(e) => setBranchName(e.target.value)}
                className="h-8 flex-1 font-mono text-xs"
              />
              <Button size="sm" variant="secondary" disabled={busy || !branchName.trim()} onClick={() => void handleCreateBranch(selected?.id)}>
                <GitBranchPlus className="mr-1.5 size-3.5" />
                Branch &amp; Switch
              </Button>
            </div>
          </Panel>

          <Panel title={`Commit on ${dag?.branch ?? "main"}`}>
            <div className="space-y-2.5">
              <Input
                placeholder="Commit message (required, e.g. Before GPQA web-search RL)"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                className="h-8 text-xs"
              />
              <Button size="sm" className="w-full" disabled={busy || !note.trim()} onClick={() => void handleCommit()}>
                <GitCommitHorizontal className="mr-1.5 size-3.5" />
                Commit
              </Button>
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
