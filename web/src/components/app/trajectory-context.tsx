import { createContext, useCallback, useContext, useMemo, useRef, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";

type Ctx = {
  trialId: string | null;
  /** Open a trial; `sequence` is the list it was opened from, enabling previous/next navigation. */
  open: (id: string, sequence?: string[]) => void;
  close: () => void;
  neighbours: () => { prev?: string; next?: string };
};
const TrajectoryContext = createContext<Ctx | null>(null);

/** The inspected trial lives in the URL (?trial=<id>) so trajectories are linkable. */
export function TrajectoryProvider({ children }: { children: ReactNode }) {
  const [params, setParams] = useSearchParams();
  const trialId = params.get("trial");
  const sequence = useRef<string[]>([]);

  const open = useCallback(
    (id: string, seq?: string[]) => {
      if (seq) sequence.current = seq;
      setParams(
        (p) => {
          const n = new URLSearchParams(p);
          n.set("trial", id);
          return n;
        },
        { replace: !!params.get("trial") },
      );
    },
    [setParams, params],
  );
  const close = useCallback(
    () =>
      setParams((p) => {
        const n = new URLSearchParams(p);
        n.delete("trial");
        return n;
      }),
    [setParams],
  );
  const neighbours = useCallback(() => {
    const i = trialId ? sequence.current.indexOf(trialId) : -1;
    if (i < 0) return {};
    return { prev: sequence.current[i - 1], next: sequence.current[i + 1] };
  }, [trialId]);

  const value = useMemo(() => ({ trialId, open, close, neighbours }), [trialId, open, close, neighbours]);
  return <TrajectoryContext.Provider value={value}>{children}</TrajectoryContext.Provider>;
}

export function useTrajectory() {
  const ctx = useContext(TrajectoryContext);
  if (!ctx) throw new Error("useTrajectory must be used inside TrajectoryProvider");
  return ctx;
}
